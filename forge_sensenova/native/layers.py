# SenseNova-U1.6 support for Forge Neo
# The blocks both towers are made of, ported from upstream's neo_unify (modeling_qwen3.py, modeling_neo_vit.py,
# modeling_fm_modules.py) by way of ComfyUI's comfy/ldm/sensenova/model.py (see native/__init__.py).
#
# A decoder layer is Qwen3's (pre-norm GQA attention, 32 query and 8 key/value heads of 128, SwiGLU MLP 4096 -> 12288)
# with a 3D RoPE: each head's first half is normalized by q_norm/k_norm and rotated by the time index (theta 5e6), its
# second half normalized by q_norm_hw/k_norm_hw and split into a height and a width quarter (theta 1e4).
#
# Layers are plain torch modules, looked up at construction: inside Forge's using_forge_operations they become Forge
# operations (dtype, INT8 ConvRot/FP8/GGUF weights, offload, LoRA), outside it they stay torch modules for the CPU
# tests. Norms, RoPE and the attention softmax run as upstream's do; Forge's attention function (SDPA, Sage, flash)
# serves the unmasked attention of the generation tower.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN = 4096
INTERMEDIATE = 12288
LAYERS = 42
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
VOCAB = 151936
VISION_DIM = 1024
TIME_DIM = 256
EPS = 1e-6
ROPE_THETA = 5000000.0
ROPE_THETA_HW = 10000.0


def _forge_attention():
    try:
        from backend import attention
    except ImportError:
        return None
    return attention


def attention(q, k, v, mask=None, transformer_options=None):
    """q (B, 32, Lq, D), k/v (B, 8, Lk, D) -> (B, Lq, 32 * D). A mask goes to torch's SDPA (the prefix); without one
    Forge's attention function runs it, with the key/value heads repeated to the query's."""
    heads = q.shape[1]
    forge = _forge_attention() if mask is None else None
    if forge is not None:
        groups = heads // k.shape[1]
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        return forge.attention_function(q, k, v, heads, skip_reshape=True, transformer_options=transformer_options or {})
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else mask.to(q.dtype),
                                         enable_gqa=k.shape[1] != heads)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def llm_rope(positions: torch.Tensor, dim: int, theta: float, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin (B, 1, L, dim) of split-half RoPE for positions (B, L) or (L,), computed in float32."""
    frequencies = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim)
    positions = positions.float()
    if positions.ndim == 1:
        positions = positions[None]
    angles = positions[..., None] * frequencies
    embedding = torch.cat((angles, angles), dim=-1)[:, None]
    return embedding.cos().to(dtype), embedding.sin().to(dtype)


def mrope(indexes: torch.Tensor, dtype):
    """The three RoPE tables of (3, L) or (3, B, L) (time, height, width) indexes."""
    return (llm_rope(indexes[0], HEAD_DIM // 2, ROPE_THETA, dtype),
            llm_rope(indexes[1], HEAD_DIM // 4, ROPE_THETA_HW, dtype),
            llm_rope(indexes[2], HEAD_DIM // 4, ROPE_THETA_HW, dtype))


def _rotate(q, k, rope):
    cos, sin = rope

    def rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def _interleaved_rope(value: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate consecutive pairs of value (B, N, C) by positions (N,), in float32 (the vision patches' 2D RoPE)."""
    dim = value.shape[-1]
    frequencies = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=value.device) / dim)
    angles = positions.float()[:, None] * frequencies
    cos, sin = angles.cos(), angles.sin()
    value = value.float()
    a, b = value[..., 0::2], value[..., 1::2]
    return torch.stack((cos * a - sin * b, sin * a + cos * b), dim=-1).flatten(-2)


class VisionEmbeddings(nn.Module):
    """Pixels -> tokens: a 16 px patch embedding (3 -> 1024, GELU), a 2D RoPE over the patch grid (x positions on the
    first half of the channels, y on the second), then 2x2 patches merged into one 4096-wide token."""

    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, VISION_DIM, kernel_size=16, stride=16)
        self.dense_embedding = nn.Conv2d(VISION_DIM, HIDDEN, kernel_size=2, stride=2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        patches = F.gelu(self.patch_embedding(image))
        batch, channels, height, width = patches.shape
        patches = patches.flatten(2).transpose(1, 2)
        index = torch.arange(height * width, device=patches.device)
        half = channels // 2
        patches = torch.cat((_interleaved_rope(patches[..., :half], index % width, ROPE_THETA_HW),
                             _interleaved_rope(patches[..., half:], index // width, ROPE_THETA_HW)), dim=-1)
        patches = patches.to(image.dtype).transpose(1, 2).reshape(batch, channels, height, width)
        return self.dense_embedding(patches).flatten(2).transpose(1, 2)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM // 2, eps=EPS)
        self.q_norm_hw = nn.RMSNorm(HEAD_DIM // 2, eps=EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM // 2, eps=EPS)
        self.k_norm_hw = nn.RMSNorm(HEAD_DIM // 2, eps=EPS)

    def project(self, x, rope):
        """x (B, L, 4096) -> q (B, 32, L, 128), k and v (B, 8, L, 128), RoPE applied to q and k."""
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, HEADS, HEAD_DIM)
        k = self.k_proj(x).view(batch, length, KV_HEADS, HEAD_DIM)
        v = self.v_proj(x).view(batch, length, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q_t, q_hw = q.chunk(2, dim=-1)
        k_t, k_hw = k.chunk(2, dim=-1)
        q_t, k_t = _rotate(self.q_norm(q_t).transpose(1, 2), self.k_norm(k_t).transpose(1, 2), rope[0])
        q_h, q_w = self.q_norm_hw(q_hw).transpose(1, 2).chunk(2, dim=-1)
        k_h, k_w = self.k_norm_hw(k_hw).transpose(1, 2).chunk(2, dim=-1)
        q_h, k_h = _rotate(q_h, k_h, rope[1])
        q_w, k_w = _rotate(q_w, k_w, rope[2])
        return torch.cat((q_t, q_h, q_w), dim=-1), torch.cat((k_t, k_h, k_w), dim=-1), v


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()
        self.input_layernorm = nn.RMSNorm(HIDDEN, eps=EPS)
        self.post_attention_layernorm = nn.RMSNorm(HIDDEN, eps=EPS)

    def forward(self, x, rope, mask=None, past_key=None, past_value=None, transformer_options=None):
        """One layer over x (B, L, 4096). With past keys/values (the prefix, or a decoding cache) x attends to them
        and to itself; returns (x, k, v), k and v of x alone."""
        q, k, v = self.self_attn.project(self.input_layernorm(x), rope)
        keys = k if past_key is None else torch.cat((past_key.to(k.dtype), k), dim=2)
        values = v if past_value is None else torch.cat((past_value.to(v.dtype), v), dim=2)
        x = x + self.self_attn.o_proj(attention(q, keys, values, mask, transformer_options))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, k, v


def timestep_embedding(t: torch.Tensor, dim: int = TIME_DIM, max_period: float = 10000.0) -> torch.Tensor:
    """Upstream's sinusoid (cos, then sin) of t in float32; t is the flow time in [0, 1] (1 = clean), not scaled."""
    half = dim // 2
    frequencies = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    angles = t.float()[:, None] * frequencies[None]
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(TIME_DIM, HIDDEN, bias=True), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN, bias=True))

    def forward(self, t, dtype):
        return self.mlp(timestep_embedding(t).to(dtype))


class ConvDecoder(nn.Module):
    """Tokens -> pixels: (B, 4096, h, w) -> pixel shuffle 2, conv 3x3 1024, GELU -> pixel shuffle 2, conv 3x3 to
    3 * 8 * 8 -> pixel shuffle 8: (B, 3, 32 h, 32 w)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(HIDDEN // 4, HIDDEN // 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(HIDDEN // 16, 3 * 8 * 8, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.gelu(self.conv1(F.pixel_shuffle(x, 2)))
        return F.pixel_shuffle(self.conv2(F.pixel_shuffle(x, 2)), 8)
