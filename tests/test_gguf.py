# Upstream's official GGUF release (convert_gguf.py): both towers in one file under upstream's names, attention / MLP
# linears and lm_head quantized (Q4_0, Q6_K or Q8_0; Forge's gguf package cannot write Q6_K), everything else F32.
# A tiny file of that kind, written with Forge Neo's own gguf package and read the way Forge's load_torch_file reads
# a .gguf, goes through detection and the split.

import os
import sys

import numpy as np
import pytest
import torch

from forge_sensenova.native import checkpoints as ck

FORGE = os.environ.get("SENSENOVA_FORGE_NEO", r"D:\pan2-forge-dev\forge-neo")
PREFIX = "model.diffusion_model."
# real names; the sizes the detection checks (a 1024-wide vision patch embedding, 4096 query rows) and small ones
TENSORS = {
    "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight": ((1024, 3, 16, 16), "F32"),
    "fm_modules.fm_head.conv1.weight": ((8, 4, 3, 3), "F32"),
    "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight": ((4096, 256), "Q8_0"),
    "language_model.model.layers.0.self_attn.q_norm_hw_mot_gen.weight": ((64,), "F32"),
    "language_model.model.layers.0.self_attn.q_proj.weight": ((64, 256), "Q8_0"),
    "language_model.model.layers.0.mlp.down_proj.weight": ((64, 256), "Q4_0"),
    "language_model.model.embed_tokens.weight": ((16, 64), "F32"),
    "language_model.model.norm.weight": ((64,), "F32"),
    "language_model.lm_head.weight": ((16, 256), "Q4_0"),
    "vision_model.embeddings.patch_embedding.weight": ((1024, 3, 16, 16), "F32"),
}


@pytest.fixture(scope="module")
def forge_gguf():
    """Forge Neo's gguf package and ParameterGGUF (imported, then Forge leaves sys.path again)."""
    if not os.path.isdir(os.path.join(FORGE, "modules_forge", "packages", "gguf")):
        pytest.skip(f"Forge Neo not found at {FORGE} (set SENSENOVA_FORGE_NEO)")
    # Forge Neo has modules_forge/packages on sys.path too (its gguf package imports itself as "gguf")
    paths = [FORGE, os.path.join(FORGE, "modules_forge", "packages")]
    before = set(sys.modules)
    sys.path[:0] = paths
    try:
        from backend.operations_gguf import ParameterGGUF, dequantize_tensor
        from modules_forge.packages import gguf
    except Exception as e:
        pytest.skip(f"Forge Neo's gguf modules do not import here: {e}")
    finally:
        for path in paths:
            sys.path.remove(path)
    yield gguf, ParameterGGUF, dequantize_tensor
    # the other tests run without Forge: layers.py would find this "backend" and use its attention
    for name in set(sys.modules) - before:
        if name.split(".")[0] in ("backend", "modules_forge", "gguf"):
            del sys.modules[name]


def _write(gguf, path):
    torch.manual_seed(0)
    writer = gguf.GGUFWriter(str(path), "sensenova_u1.6")
    writer.add_name("SenseNova-U1.6-8B-MoT-tiny")
    writer.add_quantization_version(2)
    originals = {}
    for name, (shape, kind) in TENSORS.items():
        array = (torch.randn(shape) * 0.05).numpy().astype(np.float32)
        originals[name] = torch.from_numpy(array.copy())
        qtype = getattr(gguf.GGMLQuantizationType, kind)
        data = array if kind == "F32" else gguf.quants.quantize(array, qtype)
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return originals


def _forge_read(gguf, parameter, path) -> dict:
    # backend/utils.py load_torch_file, the .gguf branch (Forge Neo a31a8ba0; upstream's files carry no orig-shape
    # metadata, so the reversed GGUF shape)
    reader = gguf.GGUFReader(str(path))
    sd = {}
    for tensor in reader.tensors:
        torch_tensor = torch.from_numpy(np.array(tensor.data))
        shape = torch.Size(tuple(int(v) for v in reversed(tensor.shape)))
        if tensor.tensor_type in {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}:
            torch_tensor = torch_tensor.view(*shape)
        sd[str(tensor.name)] = parameter(torch_tensor, tensor_type=tensor.tensor_type, tensor_shape=shape)
    return sd


def test_official_gguf_is_detected_and_split(forge_gguf, tmp_path):
    gguf, parameter, dequantize = forge_gguf
    originals = _write(gguf, tmp_path / "tiny.gguf")
    # Forge's loader puts a file without diffusion-model keys under model.diffusion_model.
    sd = {PREFIX + k: v for k, v in _forge_read(gguf, parameter, tmp_path / "tiny.gguf").items()}

    assert ck.detect(sd, PREFIX) == {"image_model": ck.IMAGE_MODEL}
    assert ck.split(sd, PREFIX)  # lm_head is there: think mode and self-correction work

    renamed = {
        "fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight": PREFIX + "patch_embed.patch_embedding.weight",
        "fm_modules.fm_head.conv1.weight": PREFIX + "head.conv1.weight",
        "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight": PREFIX + "layers.0.self_attn.q_proj.weight",
        "language_model.model.layers.0.self_attn.q_norm_hw_mot_gen.weight": PREFIX + "layers.0.self_attn.q_norm_hw.weight",
        "vision_model.embeddings.patch_embedding.weight": ck.TE_PREFIX + "vision_model.patch_embedding.weight",
    }
    for name in TENSORS:
        renamed.setdefault(name, ck.TE_PREFIX + name)
    assert set(sd) == set(renamed.values())

    for name, (shape, kind) in TENSORS.items():
        value = sd[renamed[name]]
        # still Forge's ParameterGGUF (its GGUF layers move and cast those), with the real shape
        assert isinstance(value, parameter), name
        assert tuple(value.shape) == shape, name
        if kind == "F32":
            # F32 in the file -> bfloat16, as the bfloat16 checkpoint has it
            assert value.gguf_cls is None and value.dtype == torch.bfloat16, name
            assert torch.allclose(value.data.float(), originals[name], atol=1e-3, rtol=1e-2), name
        else:
            assert value.gguf_cls is not None, name
            value.gguf_cls.bake(value)
            restored = dequantize(value).float()
            assert restored.shape == shape
            assert (restored - originals[name]).abs().max() < 0.03, name
