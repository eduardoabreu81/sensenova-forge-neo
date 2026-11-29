import pytest
import torch

from forge_sensenova.native import checkpoints as ck
from tests.conftest import headers
from tests.reference import comfy_sensenova as ref

PREFIX = "model.diffusion_model."
FILES = ("sensenova_u1.6_8b_mot_bf16", "sensenova_u1.6_8b_mot_int8_convrot")
# quantization companions Forge's mixed-precision layers take from the state dict
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale")


def _forge_view(name):
    # Forge's loader prefixes a file without diffusion-model keys with "model.diffusion_model."
    return {PREFIX + k: v for k, v in headers(name).items()}


@pytest.mark.parametrize("name", FILES)
def test_detected(name):
    assert ck.detect(_forge_view(name), PREFIX) == {"image_model": ck.IMAGE_MODEL}
    assert ck.layout(_forge_view(name), PREFIX) == "upstream"


def test_other_models_are_not():
    lora = {PREFIX + k: v for k, v in headers("sensenova_u1.6_8b_mot_8step_lora_bf16").items()}
    assert ck.detect(lora, PREFIX) is None
    assert ck.detect({PREFIX + "double_blocks.0.img_attn.qkv.weight": {"shape": [3072, 3072]}}, PREFIX) is None


@pytest.mark.parametrize("name", FILES)
def test_split_matches_comfyui_conversion(name):
    sd = _forge_view(name)
    has_lm_head = ck.split(sd, PREFIX)
    assert has_lm_head
    theirs = ref.convert_sensenova(headers(name), "")
    theirs.pop("vae.pixel_space_vae")
    expected = {k.replace("text_encoders.", ck.TE_PREFIX, 1): v for k, v in theirs.items()}
    assert set(sd) == set(expected)


@pytest.mark.parametrize("name", FILES)
def test_split_names_are_the_modules(name):
    from forge_sensenova.native.text_model import SenseNovaUnderstanding
    from forge_sensenova.native.transformer import SenseNovaGeneration

    sd = _forge_view(name)
    ck.split(sd, PREFIX)
    with torch.device("meta"):
        generation = SenseNovaGeneration().state_dict()
        understanding = SenseNovaUnderstanding().state_dict()

    def weights(prefix):
        return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix) and not k.endswith(QUANT_SUFFIXES)}

    for module, prefix in ((generation, PREFIX), (understanding, ck.TE_PREFIX)):
        found = weights(prefix)
        assert set(found) == set(module)
        for key, value in found.items():
            assert tuple(value["shape"]) == tuple(module[key].shape), key


def test_comfy_layout_is_also_split():
    theirs = ref.convert_sensenova(headers(FILES[1]), "")
    theirs.pop("vae.pixel_space_vae")
    sd = dict(theirs)
    assert ck.layout(sd, PREFIX) == "comfy"
    ck.split(sd, PREFIX)
    assert all(k.startswith((PREFIX, ck.TE_PREFIX)) for k in sd)
    assert f"{ck.TE_PREFIX}{ck.TE_IDENTITY}" in sd


def test_missing_understanding_tower():
    sd = {k: v for k, v in _forge_view(FILES[0]).items() if "_mot_gen" in k or "fm_modules" in k}
    with pytest.raises(ValueError, match="understanding tower"):
        ck.split(sd, PREFIX)


def test_official_lora_keys_are_generation_modules():
    # Comfy-Org's 8-step LoRA: diffusion_model.<module>.lora_up/down, Forge's generic LoRA format
    from forge_sensenova.native.transformer import SenseNovaGeneration

    with torch.device("meta"):
        names = set(SenseNovaGeneration().state_dict())
    modules = {k.removeprefix("diffusion_model.").rsplit(".", 2)[0] for k in headers(
        "sensenova_u1.6_8b_mot_8step_lora_bf16") if k.endswith(".lora_up.weight")}
    assert modules and all(f"{m}.weight" in names for m in modules)
