# SenseNova-U1.6 support for Forge Neo
# The storage formats besides Comfy-Org's: upstream's official GGUF and "Native" W8A8 releases, made ready for the
# layers Forge Neo already has. No Forge imports (comfy_kitchen is optional): the CPU tests run it as is.
#
# - GGUF (sensenova/SenseNova-U1.6-8B-MoT-GGUF, Q4_0 / Q6_K / Q8_0): both towers in one file under upstream's names;
#   the attention and MLP linears and lm_head are quantized, everything else is F32 (upstream's convert_gguf.py).
#   Forge's GGUF reader wraps every tensor in its ParameterGGUF, unquantized ones with gguf_cls None: those become
#   bfloat16 (as in the bfloat16 checkpoint), still ParameterGGUF so Forge's GGUF layers move and cast them as usual.
# - Native W8A8 (sensenova/SenseNova-U1.6-8B-MoT-Native): the 588 attention and MLP linears as <layer>.weight
#   (int8 or float8_e4m3fn) and <layer>.weight_scale (float32, one per output channel, (out, 1)), with no Comfy
#   marker (upstream's convert_w8a8.py; the schema is in the file's metadata, which Forge does not hand over).
#   INT8-ConvRot is comfy_kitchen's own TensorWiseINT8Layout (per channel, ConvRot), the format of Comfy-Org's int8
#   file: it only needs the <layer>.comfy_quant markers Forge's mixed-precision layers read. FP8 is per channel,
#   which Forge's FP8 layout does not take (comfy_kitchen's FP8 kernels need one scale per tensor): it is converted at
#   load, layer by layer, to the same INT8-ConvRot.
# - Third-party FP8 (gpuworks/SenseNova-U1.6-8B-MoT-FP8, for vLLM-Omni; its shards merged into one file): the same
#   linears as float8_e4m3fn with one float32 scalar weight_scale each (shape ()), no marker: the same conversion.

import json
import logging

import torch

logger = logging.getLogger("forge_sensenova")

# upstream's ConvRot group sizes (int8_convrot_w8a8/quant.py): the largest that divides the input width; Hadamard
# matrices of a power of 4
CONVROT_GROUPS = (256, 64, 16)
QUANT_SUFFIX = ".comfy_quant"
PER_TENSOR = ((), (1,), (1, 1))
SCALE_SUFFIX = ".weight_scale"
WEIGHT_SUFFIX = ".weight"
FP8_LOG = "[SenseNova] FP8 Native: converted to INT8-ConvRot at load"

_HADAMARD_4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))


def is_unquantized_gguf(value) -> bool:
    """A tensor Forge's GGUF reader wrapped without quantization (F32 / F16: ParameterGGUF with gguf_cls None)."""
    return hasattr(value, "copy_with_data") and getattr(value, "gguf_cls", False) is None


def gguf_to_bfloat16(state_dict: dict, prefix: str = "") -> int:
    """Turn, in place, the unquantized floating-point GGUF tensors under prefix into bfloat16 ones of the same kind.
    Returns how many changed."""
    changed = 0
    for key, value in list(state_dict.items()):
        if not key.startswith(prefix) or not is_unquantized_gguf(value):
            continue
        data = value.data
        if not data.is_floating_point() or data.dtype == torch.bfloat16:
            continue
        state_dict[key] = value.copy_with_data(data.to(torch.bfloat16))
        changed += 1
    return changed


def convrot_group(in_features: int) -> int | None:
    return next((g for g in CONVROT_GROUPS if in_features % g == 0), None)


def comfy_marker(group: int) -> torch.Tensor:
    """The <layer>.comfy_quant of an INT8-ConvRot linear, byte for byte as Comfy's convert_int8_convrot.py writes it."""
    config = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}
    return torch.tensor(list(json.dumps(config).encode("utf-8")), dtype=torch.uint8)


def hadamard(size: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """comfy_kitchen's regular Hadamard matrix (int8_utils._build_hadamard): Kronecker powers of a 4x4 one,
    normalized."""
    if size < 4 or size & (size - 1) or (size.bit_length() - 1) % 2:
        raise ValueError(f"a ConvRot group must be a power of 4, not {size}")
    base = torch.tensor(_HADAMARD_4, dtype=dtype, device=device)
    matrix = base
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, base)
    return matrix / size ** 0.5


def _int8_convrot_torch(weight: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    # comfy_kitchen's eager quantize_int8_convrot_weight: W @ H^T per group, then per-row absmax / 127, rounded
    out_features, in_features = weight.shape
    h = hadamard(group, weight.device, weight.dtype)
    rotated = (weight.reshape(out_features, in_features // group, group) @ h.T).reshape(out_features, in_features)
    scale = (rotated.abs().amax(dim=-1, keepdim=True).float() / 127.0).clamp(min=1e-30)
    divisor = torch.where(scale == 0, torch.full_like(scale, torch.finfo(rotated.dtype).tiny), scale).to(rotated.dtype)
    q = (rotated / divisor).round_().clamp_(-128.0, 127.0).to(torch.int8)
    return q, scale


def int8_convrot(weight: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A floating-point (out, in) weight -> (int8 (out, in), float32 scale (out, 1)) in comfy_kitchen's INT8-ConvRot,
    with comfy_kitchen when it is there (its own TensorWiseINT8Layout.quantize, as upstream's quant.py calls it)."""
    try:
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
    except ImportError:
        return _int8_convrot_torch(weight, group)
    q, params = TensorWiseINT8Layout.quantize(weight.contiguous(), is_weight=True, per_channel=True, convrot=True,
                                              convrot_groupsize=group, stochastic_rounding=0)
    return q.contiguous(), params.scale.float().reshape(-1, 1)


def _conversion_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def native_layers(state_dict: dict, prefix: str = "") -> list[str]:
    """The Native W8A8 linears under prefix: an 8-bit weight with a per-channel float32 weight_scale (FP8 also a
    per-tensor one) and no Comfy marker."""
    found = []
    for key in state_dict:
        if not key.startswith(prefix) or not key.endswith(SCALE_SUFFIX):
            continue
        layer = key[: -len(SCALE_SUFFIX)]
        weight = state_dict.get(layer + WEIGHT_SUFFIX)
        # (the CPU tests also hand over safetensors headers, which are not tensors)
        if not isinstance(weight, torch.Tensor) or layer + QUANT_SUFFIX in state_dict:
            continue
        if weight.dtype not in (torch.int8, torch.float8_e4m3fn) or weight.ndim != 2:
            continue
        scale = tuple(state_dict[key].shape)
        # per channel (upstream's Native); FP8 also per tensor, a scalar (gpuworks' vLLM-Omni checkpoint)
        if scale != (weight.shape[0], 1) and not (weight.dtype == torch.float8_e4m3fn and scale in PER_TENSOR):
            continue
        found.append(layer)
    return found


def prepare_native(state_dict: dict, prefix: str = "") -> str | None:
    """Make, in place, a Native W8A8 file's linears Forge's INT8-ConvRot ones: markers for INT8, conversion for FP8
    (a per-tensor scale broadcasts as a per-channel one does).
    Returns "int8-convrot", "fp8" or None (not a Native W8A8 file)."""
    layers = native_layers(state_dict, prefix)
    if not layers:
        return None
    kind = None
    device = None
    for layer in layers:
        weight = state_dict[layer + WEIGHT_SUFFIX]
        group = convrot_group(weight.shape[1])
        if group is None:
            raise ValueError(f"SenseNova: {layer} is {weight.shape[1]} wide, no ConvRot group divides it")
        if weight.dtype == torch.float8_e4m3fn:
            kind = "fp8"
            if device is None:
                device = _conversion_device()
            scale = state_dict[layer + SCALE_SUFFIX]
            full = weight.to(device=device, dtype=torch.float32) * scale.to(device=device, dtype=torch.float32)
            q, new_scale = int8_convrot(full, group)
            state_dict[layer + WEIGHT_SUFFIX] = q.cpu()
            state_dict[layer + SCALE_SUFFIX] = new_scale.cpu()
            del full, q, new_scale
        else:
            kind = kind or "int8-convrot"
        state_dict[layer + QUANT_SUFFIX] = comfy_marker(group)
    if kind == "fp8":
        print(FP8_LOG, flush=True)
    return kind
