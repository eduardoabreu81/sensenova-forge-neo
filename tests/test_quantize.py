import json

import pytest
import torch

from forge_sensenova.native import checkpoints as ck
from forge_sensenova.native import quantize as q
from tests.conftest import headers

PREFIX = "model.diffusion_model."


def _kitchen():
    return pytest.importorskip("comfy_kitchen.tensor.int8")


def test_convrot_groups_are_upstreams():
    # upstream's int8_convrot_w8a8/quant.py: the first of 256, 64, 16 that divides the input width
    assert q.convrot_group(4096) == 256 and q.convrot_group(12288) == 256
    assert q.convrot_group(64 * 3) == 64 and q.convrot_group(48) == 16 and q.convrot_group(40) is None


def test_marker_is_comfys():
    marker = q.comfy_marker(256)
    assert marker.dtype == torch.uint8
    assert json.loads(marker.numpy().tobytes()) == {"format": "int8_tensorwise", "convrot": True,
                                                    "convrot_groupsize": 256}
    # byte for byte as convert_int8_convrot.py's json.dumps
    assert marker.numpy().tobytes() == json.dumps({"format": "int8_tensorwise", "convrot": True,
                                                   "convrot_groupsize": 256}).encode("utf-8")


@pytest.mark.parametrize("size", [16, 64, 256])
def test_hadamard_is_comfy_kitchens(size):
    _kitchen()
    from comfy_kitchen.tensor.int8_utils import _build_hadamard

    assert torch.equal(q.hadamard(size), _build_hadamard(size, "cpu", torch.float32))
    h = q.hadamard(size)
    assert torch.allclose(h @ h.T, torch.eye(size), atol=1e-6)


@pytest.mark.parametrize("shape,group", [((8, 64), 64), ((12, 256), 256), ((5, 48), 16)])
def test_torch_fallback_matches_comfy_kitchen(shape, group):
    int8 = _kitchen()
    torch.manual_seed(0)
    weight = torch.randn(shape) * 0.05
    weight[0] = 0.0  # a zero row
    ours_q, ours_scale = q._int8_convrot_torch(weight, group)
    their_q, params = int8.TensorWiseINT8Layout.quantize(weight, is_weight=True, per_channel=True, convrot=True,
                                                         convrot_groupsize=group, stochastic_rounding=0)
    assert torch.equal(ours_q, their_q)
    assert torch.equal(ours_scale, params.scale.float().reshape(-1, 1))
    assert torch.equal(q.int8_convrot(weight, group)[0], their_q)


def _native_layer(sd, name, out_features, in_features, kind):
    torch.manual_seed(len(sd))
    weight = torch.randn(out_features, in_features) * 0.02
    if kind == "fp8":
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-5) / 448.0  # upstream's fp8_w8a8/quant.py
        sd[name + ".weight"] = (weight / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    else:
        quantized, scale = q._int8_convrot_torch(weight, q.convrot_group(in_features))
        sd[name + ".weight"] = quantized
    sd[name + ".weight_scale"] = scale.float()
    return weight


def test_native_int8_gets_markers():
    sd = {}
    _native_layer(sd, "a.q_proj", 8, 64, "int8")
    weight, scale = sd["a.q_proj.weight"], sd["a.q_proj.weight_scale"]
    sd["a.norm.weight"] = torch.ones(64)
    assert q.prepare_native(sd) == "int8-convrot"
    assert json.loads(sd["a.q_proj.comfy_quant"].numpy().tobytes())["convrot_groupsize"] == 64
    assert sd["a.q_proj.weight"] is weight and sd["a.q_proj.weight_scale"] is scale
    assert "a.norm.comfy_quant" not in sd
    # a file with Comfy's markers already is left alone
    assert q.prepare_native(sd) is None


def test_native_fp8_becomes_int8_convrot(capsys):
    int8 = _kitchen()
    sd = {}
    original = _native_layer(sd, "a.down_proj", 16, 256, "fp8")
    fp8 = sd["a.down_proj.weight"].float() * sd["a.down_proj.weight_scale"]
    assert q.prepare_native(sd) == "fp8"
    assert q.FP8_LOG in capsys.readouterr().out
    weight, scale = sd["a.down_proj.weight"], sd["a.down_proj.weight_scale"]
    assert weight.dtype == torch.int8 and scale.shape == (16, 1) and scale.dtype == torch.float32
    assert json.loads(sd["a.down_proj.comfy_quant"].numpy().tobytes())["convrot_groupsize"] == 256
    # what Forge's INT8-ConvRot layer computes with: dequantized (and rotated back), it is the FP8 weight up to INT8
    params = int8.TensorWiseINT8Layout.Params(scale=scale, orig_dtype=torch.float32, orig_shape=(16, 256),
                                              is_weight=True, convrot=True, convrot_groupsize=256)
    restored = int8.TensorWiseINT8Layout.dequantize(weight, params).float()
    assert (restored - fp8).abs().max() <= scale.max() * 2
    assert (restored - original).abs().max() < 0.01


def _tensor(entry):
    dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8, "U8": torch.uint8,
             "F8_E4M3": torch.float8_e4m3fn}[entry["dtype"]]
    return torch.empty(entry["shape"], dtype=dtype, device="meta")


def test_native_split_keeps_companions_with_their_layer():
    # the bf16 file's names as meta tensors, two of its linears made Native FP8 (real, small enough)
    sd = {PREFIX + k: _tensor(v) for k, v in headers("sensenova_u1.6_8b_mot_bf16").items()}
    for name in ("language_model.model.layers.0.self_attn.k_proj", "language_model.model.layers.0.self_attn.k_proj_mot_gen"):
        _native_layer(sd, PREFIX + name, 1024, 4096, "fp8")
    ck.split(sd, PREFIX)
    for layer in (ck.TE_PREFIX + "language_model.model.layers.0.self_attn.k_proj",
                  PREFIX + "layers.0.self_attn.k_proj"):
        assert sd[layer + ".weight"].dtype == torch.int8
        assert sd[layer + ".weight_scale"].shape == (1024, 1)
        assert layer + ".comfy_quant" in sd
    assert not any("_mot_gen" in k for k in sd)


@pytest.mark.parametrize("scale_shape", [(), (1,)])
def test_per_tensor_fp8_becomes_int8_convrot(scale_shape, capsys):
    # gpuworks/SenseNova-U1.6-8B-MoT-FP8 (vLLM-Omni): float8_e4m3fn weights, one float32 scalar weight_scale each
    int8 = _kitchen()
    torch.manual_seed(1)
    original = torch.randn(32, 256) * 0.02
    scale = (original.abs().amax() / 448.0).reshape(scale_shape)
    sd = {"a.gate_proj.weight": (original / scale).to(torch.float8_e4m3fn), "a.gate_proj.weight_scale": scale}
    fp8 = sd["a.gate_proj.weight"].float() * scale
    assert q.native_layers(sd) == ["a.gate_proj"]
    assert q.prepare_native(sd) == "fp8"
    assert q.FP8_LOG in capsys.readouterr().out
    weight, new_scale = sd["a.gate_proj.weight"], sd["a.gate_proj.weight_scale"]
    assert weight.dtype == torch.int8 and new_scale.shape == (32, 1)
    params = int8.TensorWiseINT8Layout.Params(scale=new_scale, orig_dtype=torch.float32, orig_shape=(32, 256),
                                              is_weight=True, convrot=True, convrot_groupsize=256)
    restored = int8.TensorWiseINT8Layout.dequantize(weight, params).float()
    assert (restored - fp8).abs().max() <= new_scale.max() * 2


def test_per_tensor_int8_is_not_native():
    # an int8 weight with one scale is no format this file knows: left alone (Forge would refuse it as it would before)
    sd = {"a.q_proj.weight": torch.zeros(8, 64, dtype=torch.int8), "a.q_proj.weight_scale": torch.tensor(0.1)}
    assert q.prepare_native(sd) is None and "a.q_proj.comfy_quant" not in sd
