# SenseNova-U1.6 support for Forge Neo
# The conditioning Forge carries for SenseNova: the understanding tower's keys and values of every layer, for every
# prefix token, packed in one (1 + T, width) tensor per prompt, so Forge's own machinery (prompt cache, scheduling,
# batching of the positive and negative passes, device moves) handles it like any text conditioning.
#
# Row 0 is a header; rows 1..T hold, per token, layer 0's key heads, layer 0's value heads, layer 1's ... (each
# heads * head_dim wide). The header stores the time index the image takes (prefix_time, which is not T once
# references are in the prompt) as two base-128 digits, so it survives Forge casting the conditioning to bfloat16
# (bfloat16 holds every integer up to 256 exactly). No Forge imports.

import torch

MAGIC = 77.0
DIGIT = 128


def width(layers: int, kv_heads: int, head_dim: int) -> int:
    return layers * 2 * kv_heads * head_dim


def pack(keys: list[torch.Tensor], values: list[torch.Tensor], prefix_time: int) -> torch.Tensor:
    """keys/values: one (1, kv_heads, T, head_dim) per layer -> (1 + T, width)."""
    if prefix_time >= DIGIT * 256:
        raise ValueError(f"SenseNova prompt too long ({prefix_time} time steps)")
    _, heads, length, head_dim = keys[0].shape
    rows = torch.stack([torch.stack((k[0], v[0])) for k, v in zip(keys, values)])  # (L, 2, H, T, D)
    rows = rows.permute(3, 0, 1, 2, 4).reshape(length, -1)  # (T, L * 2 * H * D)
    header = rows.new_zeros((1, rows.shape[1]))
    header[0, 0] = MAGIC
    header[0, 1] = prefix_time // DIGIT
    header[0, 2] = prefix_time % DIGIT
    header[0, 3] = len(keys)
    header[0, 4] = heads
    header[0, 5] = head_dim // 2
    return torch.cat((header, rows))


def is_packed(context: torch.Tensor) -> bool:
    return context.ndim == 3 and context.shape[1] >= 2 and bool((context[:, 0, 0] == MAGIC).all())


def unpack(context: torch.Tensor, layers: int, kv_heads: int, head_dim: int):
    """(B, 1 + T, width) -> keys, values (one (B, kv_heads, T, head_dim) per layer), prefix_time (B,) long."""
    if not is_packed(context):
        raise ValueError("SenseNova needs its own text conditioning: the prompt was encoded by another model")
    batch, rows, columns = context.shape
    if columns != width(layers, kv_heads, head_dim):
        raise ValueError(f"SenseNova conditioning is {columns} wide, the model needs {width(layers, kv_heads, head_dim)}")
    header = context[:, 0].float()
    prefix_time = (header[:, 1].round() * DIGIT + header[:, 2].round()).long()
    body = context[:, 1:].view(batch, rows - 1, layers, 2, kv_heads, head_dim).permute(2, 3, 0, 4, 1, 5)
    # (L, 2, B, H, T, D): views, no copy
    return list(body[:, 0].unbind(0)), list(body[:, 1].unbind(0)), prefix_time
