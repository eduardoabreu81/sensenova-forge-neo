# Reference for the tests: ComfyUI's SenseNova (Comfy-Org/ComfyUI 5f0d863, comfy/ldm/sensenova/model.py,
# conditioning.py, sampling.py), transcribed without ComfyUI: comfy.ops become torch.nn, optimized_attention becomes
# torch's SDPA (GQA by repeating the key/value heads), apply_rope1 its eager formula. Dimensions come from D, so the
# tests can run it small. GPL-3.0, as ComfyUI. Not used by the extension.

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

D = types.SimpleNamespace(HIDDEN=4096, INTERMEDIATE=12288, LAYERS=42, HEADS=32, KV_HEADS=8, HEAD_DIM=128,
                          VOCAB=151936, VISION=1024)

IMAGE_CONTEXT_ID = 151669
IMAGE_START_ID = 151670
IMAGE_END_ID = 151671
IM_START_ID = 151644
IM_END_ID = 151645
USER_ID = 872
ASSISTANT_ID = 77091
NEWLINE_ID = 198
IMAGE_LABEL_ID = 1906
HYPHEN_ID = 12
DIGIT_ZERO_ID = 15
COLON_ID = 25
MERGED_PATCH_SIZE = 32


# ---- conditioning.py (verbatim but for the dtype default) ----

def reference_grid(height, width, patch_size):
    return (
        max(1, (height + patch_size - 1) // patch_size),
        max(1, (width + patch_size - 1) // patch_size),
    )


def image_token_mask(input_ids):
    positions = torch.arange(input_ids.shape[-1], device=input_ids.device)
    starts = torch.where(input_ids == IMAGE_START_ID, positions, -1).cummax(dim=-1).values
    ends = torch.where(input_ids == IMAGE_END_ID, positions, -1).cummax(dim=-1).values
    return (input_ids == IMAGE_CONTEXT_ID) & (starts > ends)


def _image_tokens(token_height, token_width):
    return [IMAGE_START_ID] + [IMAGE_CONTEXT_ID] * (token_height * token_width) + [IMAGE_END_ID]


def _image_label_tokens(index):
    digits = (DIGIT_ZERO_ID + int(digit) for digit in str(index + 1))
    return (IMAGE_LABEL_ID, HYPHEN_ID, *digits, COLON_ID)


def condition_input_ids(input_ids, reference_grids, image_only=False, append_image_start=True, image_labels=True):
    image_blocks = [_image_tokens(height, width) for height, width in reference_grids]
    if image_only:
        values = (
            [IM_START_ID, USER_ID, NEWLINE_ID]
            + [token for block in image_blocks for token in block]
            + [IM_END_ID, NEWLINE_ID, IM_START_ID, ASSISTANT_ID, NEWLINE_ID]
            + ([IMAGE_START_ID] if append_image_start else [])
        )
        return torch.tensor([values], dtype=torch.long, device=input_ids.device)

    values = input_ids[0].tolist()
    starts = [index for index, value in enumerate(values) if value == IM_START_ID]
    insert_at = starts[1] + 3 if len(starts) > 1 else len(values)
    inserted = []
    for index, block in enumerate(image_blocks):
        if image_labels and len(image_blocks) > 1:
            inserted.extend(_image_label_tokens(index))
        inserted.extend(block)
        inserted.append(NEWLINE_ID)
    values[insert_at:insert_at] = inserted
    return torch.tensor([values], dtype=torch.long, device=input_ids.device)


def thw_indexes(input_ids, reference_grids):
    values = input_ids[0]
    image_start_shift = torch.cat(
        (torch.zeros(1, dtype=torch.long, device=values.device), (values == IMAGE_START_ID).long())
    )[:-1]
    selected = image_token_mask(input_ids)[0]
    not_image = (~selected).long()
    time_indexes = (image_start_shift + not_image).cumsum(0) - 1
    height_indexes = torch.zeros_like(time_indexes)
    width_indexes = torch.zeros_like(time_indexes)
    height_positions = []
    width_positions = []
    for token_height, token_width in reference_grids:
        positions = torch.arange(token_height * token_width, dtype=torch.long, device=values.device)
        height_positions.append(positions // token_width)
        width_positions.append(positions % token_width)
    if height_positions:
        height_indexes[selected] = torch.cat(height_positions)
        width_indexes[selected] = torch.cat(width_positions)
    return torch.stack((time_indexes, height_indexes, width_indexes)).unsqueeze(0)


def block_causal_mask(time_indexes, dtype=torch.float32):
    values = time_indexes[0, 0]
    length = values.shape[0]
    same_block = values[:, None] == values[None, :]
    positions = torch.arange(length, device=values.device)
    causal = positions[None, :] <= positions[:, None]
    allowed = same_block | causal
    mask = torch.zeros((1, 1, length, length), dtype=dtype, device=values.device)
    return mask.masked_fill_(~allowed[None, None], float("-inf"))


def preprocess_reference(image):
    """ComfyUI's preprocess_reference, from an IMAGE (B, H, W, C) in [0, 1]."""
    image = image[:, :, :, :3].movedim(-1, 1).float()
    mean = image.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = image.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (image - mean) / std


# ---- sampling.py ----

def time_snr_shift(shift, value):
    if shift == 1.0:
        return value
    return shift * value / (1.0 + (shift - 1.0) * value)


def upstream_timesteps(steps, shift):
    base = torch.linspace(0.0, 1.0, steps + 1)
    return 1.0 - time_snr_shift(shift, 1.0 - base)


def resolution_noise_scale(height, width, base_seq_len=64, noise_scale=1.0, maximum=16.0):
    token_height = math.ceil(height / 32)
    token_width = math.ceil(width / 32)
    scale = math.sqrt(token_height * token_width / base_seq_len) * noise_scale
    return min(scale, maximum)


# ---- model.py ----

def pad_to_patch_size(img, patch_size):
    pad = ()
    for i in range(img.ndim - 2):
        pad = (0, (patch_size[i] - img.shape[i + 2] % patch_size[i]) % patch_size[i]) + pad
    return F.pad(img, pad, mode="circular")


def _pad_to_merged_patch_size(value):
    height, width = value.shape[-2:]
    height_pad = max(16 - height, 0)
    width_pad = max(16 - width, 0)
    if height_pad or width_pad:
        value = F.pad(value, (0, width_pad, 0, height_pad), mode="replicate" if height > 0 and width > 0 else "constant")
    return pad_to_patch_size(value, (MERGED_PATCH_SIZE, MERGED_PATCH_SIZE))


def _prepare_llm_rope(positions, dim, theta, device, dtype):
    frequencies = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    positions = positions.to(device=device, dtype=torch.float32)
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    angles = positions.unsqueeze(-1) * frequencies
    embedding = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    return embedding.cos().to(dtype), embedding.sin().to(dtype)


def _prepare_mrope(indexes, device, dtype):
    return (
        _prepare_llm_rope(indexes[0], D.HEAD_DIM // 2, 5000000.0, device, dtype),
        _prepare_llm_rope(indexes[1], D.HEAD_DIM // 4, 10000.0, device, dtype),
        _prepare_llm_rope(indexes[2], D.HEAD_DIM // 4, 10000.0, device, dtype),
    )


def _apply_llm_rope(query, key, rope):
    cosine, sine = rope

    def rotate_half(value):
        first, second = value.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    return query * cosine + rotate_half(query) * sine, key * cosine + rotate_half(key) * sine


def apply_rope1(x, freqs_cis):
    # comfy/ldm/flux/math.py _apply_rope1
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    x_out = freqs_cis[..., 0] * x_[..., 0]
    x_out.addcmul_(freqs_cis[..., 1], x_[..., 1])
    return x_out.reshape(*x.shape).type_as(x)


def _apply_interleaved_rope(value, positions, theta):
    dim = value.shape[-1]
    frequencies = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=value.device) / dim)
    angles = positions.to(device=value.device, dtype=torch.float32).unsqueeze(-1) * frequencies
    cosine = angles.cos()
    sine = angles.sin()
    rotation = torch.stack((cosine, -sine, sine, cosine), dim=-1).reshape(1, 1, *angles.shape, 2, 2)
    return apply_rope1(value.float().unsqueeze(1), rotation).squeeze(1)


def sdpa(query, key, value, mask):
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    return out.transpose(1, 2).reshape(query.shape[0], query.shape[2], -1)


class VisionEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, D.VISION, kernel_size=16, stride=16)
        self.dense_embedding = nn.Conv2d(D.VISION, D.HIDDEN, kernel_size=2, stride=2)
        self.gelu = nn.GELU()

    def forward(self, image):
        patches = self.gelu(self.patch_embedding(image))
        batch, channels, height, width = patches.shape
        patches = patches.flatten(2).transpose(1, 2)
        indexes = torch.arange(height * width, device=patches.device)
        x_positions = indexes % width
        y_positions = indexes // width
        first = _apply_interleaved_rope(patches[..., : channels // 2], x_positions, 10000.0)
        second = _apply_interleaved_rope(patches[..., channels // 2:], y_positions, 10000.0)
        patches = torch.cat((first, second), dim=-1).to(image.dtype)
        patches = patches.transpose(1, 2).reshape(batch, channels, height, width)
        patches = self.dense_embedding(patches)
        return patches.flatten(2).transpose(1, 2)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(D.HIDDEN, D.INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(D.HIDDEN, D.INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(D.INTERMEDIATE, D.HIDDEN, bias=False)

    def forward(self, hidden_states):
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(D.HIDDEN, D.HEADS * D.HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(D.HIDDEN, D.KV_HEADS * D.HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(D.HIDDEN, D.KV_HEADS * D.HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(D.HEADS * D.HEAD_DIM, D.HIDDEN, bias=False)
        self.q_norm = nn.RMSNorm(D.HEAD_DIM // 2, eps=1e-6)
        self.q_norm_hw = nn.RMSNorm(D.HEAD_DIM // 2, eps=1e-6)
        self.k_norm = nn.RMSNorm(D.HEAD_DIM // 2, eps=1e-6)
        self.k_norm_hw = nn.RMSNorm(D.HEAD_DIM // 2, eps=1e-6)

    def _project(self, hidden_states, rope):
        batch, length, _ = hidden_states.shape
        query, key, value = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        query = query.view(batch, length, D.HEADS, D.HEAD_DIM)
        key = key.view(batch, length, D.KV_HEADS, D.HEAD_DIM)
        value = value.view(batch, length, D.KV_HEADS, D.HEAD_DIM).transpose(1, 2)
        query_t, query_hw = query.chunk(2, dim=-1)
        key_t, key_hw = key.chunk(2, dim=-1)
        query_t = self.q_norm(query_t).transpose(1, 2)
        query_hw = self.q_norm_hw(query_hw).transpose(1, 2)
        key_t = self.k_norm(key_t).transpose(1, 2)
        key_hw = self.k_norm_hw(key_hw).transpose(1, 2)
        query_t, key_t = _apply_llm_rope(query_t, key_t, rope[0])
        query_h, query_w = query_hw.chunk(2, dim=-1)
        key_h, key_w = key_hw.chunk(2, dim=-1)
        query_h, key_h = _apply_llm_rope(query_h, key_h, rope[1])
        query_w, key_w = _apply_llm_rope(query_w, key_w, rope[2])
        query = torch.cat((query_t, query_h, query_w), dim=-1)
        key = torch.cat((key_t, key_h, key_w), dim=-1)
        return query, key, value

    def forward_prefix(self, hidden_states, rope, attention_mask):
        query, key, value = self._project(hidden_states, rope)
        return self.o_proj(sdpa(query, key, value, attention_mask)), key, value

    def forward_generation(self, hidden_states, rope, prefix_key, prefix_value):
        query, key, value = self._project(hidden_states, rope)
        key = torch.cat((prefix_key, key), dim=2)
        value = torch.cat((prefix_value, value), dim=2)
        return self.o_proj(sdpa(query, key, value, None))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()
        self.input_layernorm = nn.RMSNorm(D.HIDDEN, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(D.HIDDEN, eps=1e-6)

    def forward_prefix(self, prefix, prefix_rope, prefix_mask):
        attention, key, value = self.self_attn.forward_prefix(self.input_layernorm(prefix), prefix_rope, prefix_mask)
        prefix = prefix + attention
        prefix = prefix + self.mlp(self.post_attention_layernorm(prefix))
        return prefix, key, value

    def forward_generation(self, image, image_rope, prefix_key, prefix_value):
        image = image + self.self_attn.forward_generation(self.input_layernorm(image), image_rope, prefix_key, prefix_value)
        image = image + self.mlp(self.post_attention_layernorm(image))
        return image


class ConvDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.ps1 = nn.PixelShuffle(2)
        self.conv1 = nn.Conv2d(D.HIDDEN // 4, D.HIDDEN // 4, kernel_size=3, padding=1)
        self.act1 = nn.GELU()
        self.ps2 = nn.PixelShuffle(2)
        self.conv2 = nn.Conv2d(D.HIDDEN // 16, 192, kernel_size=3, padding=1)
        self.ps3 = nn.PixelShuffle(8)

    def forward(self, hidden_states):
        hidden_states = self.act1(self.conv1(self.ps1(hidden_states)))
        return self.ps3(self.conv2(self.ps2(hidden_states)))


def timestep_embedding(t, dim, max_period=10000):
    # comfy.ldm.modules.diffusionmodules.mmdit.timestep_embedding
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(dtype=t.dtype)
    return embedding


class TimestepEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, D.HIDDEN, bias=True), nn.SiLU(), nn.Linear(D.HIDDEN, D.HIDDEN, bias=True))

    def forward(self, t, dtype):
        return self.mlp(timestep_embedding(t, 256).to(dtype))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(D.VOCAB, D.HIDDEN)
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(D.LAYERS))
        self.norm = nn.RMSNorm(D.HIDDEN, eps=1e-6)


class _LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Backbone()
        self.lm_head = nn.Linear(D.HIDDEN, D.VOCAB, bias=False)


class SenseNovaTextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = VisionEmbeddings()
        self.language_model = _LanguageModel()

    def preprocess_prefix(self, text_input_ids, reference_images=None, prefix_indexes=None, prefix_mask=None,
                          text_suffix=None):
        """_prepare_prefix + _preprocess_prefix_state; returns (keys, values, prefix_time)."""
        prefix_length = text_input_ids.shape[1]
        all_ids = torch.cat((text_input_ids, text_suffix), dim=1) if text_suffix is not None else text_input_ids
        prefix = self.language_model.model.embed_tokens(all_ids)
        if reference_images:
            reference_embeds = [self.vision_model(_pad_to_merged_patch_size(r)) for r in reference_images]
            selected = image_token_mask(text_input_ids)
            prefix = prefix.clone()
            prefix[:, :prefix_length][selected] = torch.cat(reference_embeds, dim=1).reshape(-1, D.HIDDEN)
        if prefix_indexes is None:
            prefix_positions = torch.arange(prefix_length, dtype=torch.long)
            zeros = torch.zeros_like(prefix_positions)
            prefix_indexes = torch.stack((prefix_positions, zeros, zeros))
            prefix_mask = torch.full((prefix_length, prefix_length), float("-inf"), dtype=prefix.dtype).triu(1)
            prefix_time = torch.full((prefix.shape[0],), prefix_length, dtype=torch.long)
        else:
            prefix_indexes = prefix_indexes.transpose(0, 1)
            prefix_time = prefix_indexes[0].amax(dim=-1) + 1
        if text_suffix is not None:
            suffix_length = text_suffix.shape[1]
            positions = prefix_time[:, None] + torch.arange(suffix_length)
            zeros = torch.zeros_like(positions)
            suffix_indexes = torch.stack((positions, zeros, zeros))
            if prefix_indexes.ndim == 2:
                suffix_indexes = suffix_indexes[:, 0]
            prefix_indexes = torch.cat((prefix_indexes, suffix_indexes), dim=-1)
            length = prefix_length + suffix_length
            mask = torch.full((*prefix_mask.shape[:-2], length, length), float("-inf"), dtype=prefix_mask.dtype).triu(1)
            mask[..., :prefix_length, :prefix_length] = prefix_mask
            prefix_mask = mask
            prefix_time = prefix_time + suffix_length
        keys, values = [], []
        rope = _prepare_mrope(prefix_indexes, prefix.device, prefix.dtype)
        for layer in self.language_model.model.layers:
            prefix, key, value = layer.forward_prefix(prefix, rope, prefix_mask)
            keys.append(key)
            values.append(value)
        return keys, values, prefix_time


class SenseNovaU15(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(D.LAYERS))
        self.norm = nn.RMSNorm(D.HIDDEN, eps=1e-6)
        self.patch_embed = VisionEmbeddings()
        self.timestep_embedder = TimestepEmbedder()
        self.head = ConvDecoder()
        self.noise_scale_embedder = TimestepEmbedder()

    def forward(self, x, timesteps, prefix_keys, prefix_values, prefix_time, t_eps=0.02):
        """timesteps: the model time 1 - sigma (ComfyUI's process_timestep), shape (B,)."""
        original_height, original_width = x.shape[-2:]
        x = _pad_to_merged_patch_size(x)
        batch, _, height, width = x.shape
        token_height = height // MERGED_PATCH_SIZE
        token_width = width // MERGED_PATCH_SIZE
        image_length = token_height * token_width
        image = self.patch_embed(x)
        time_embedding = self.timestep_embedder(timesteps, image.dtype)
        noise_scale = resolution_noise_scale(height, width) / 16.0
        time_embedding = time_embedding + self.noise_scale_embedder(torch.full_like(timesteps, noise_scale), image.dtype)
        image = image + time_embedding[:, None, :]
        image_time = prefix_time
        image_positions = torch.arange(image_length, dtype=torch.long)
        image_indexes = torch.stack((
            image_time[:, None].expand(batch, image_length),
            (image_positions // token_width)[None].expand(batch, image_length),
            (image_positions % token_width)[None].expand(batch, image_length),
        ))
        image_rope = _prepare_mrope(image_indexes, image.device, image.dtype)
        for index, layer in enumerate(self.layers):
            image = layer.forward_generation(image, image_rope, prefix_keys[index], prefix_values[index])
        image = self.norm(image)
        image = image.view(batch, token_height, token_width, D.HIDDEN).permute(0, 3, 1, 2)
        predicted = self.head(image)
        denominator = (1.0 - timesteps).clamp_min(t_eps).view(batch, 1, 1, 1)
        velocity = (x - predicted) / denominator
        return velocity[..., :original_height, :original_width]


# ---- checkpoint_convert.py ----

def convert_sensenova(state_dict, prefix):
    out = {}
    for key, value in state_dict.items():
        name = key.removeprefix(prefix)
        if name.startswith("vision_model.") or (name.startswith("language_model.") and "_mot_gen" not in name):
            target = "text_encoders."
            name = name.replace("vision_model.embeddings.", "vision_model.", 1)
        else:
            target = "model.diffusion_model."
            name = name.removeprefix("language_model.model.").removeprefix("fm_modules.")
            name = name.replace("vision_model_mot_gen.embeddings.", "patch_embed.").replace("fm_head.", "head.").replace("_mot_gen", "")
        out[target + name] = value
    out["vae.pixel_space_vae"] = torch.tensor(1.0)
    return out
