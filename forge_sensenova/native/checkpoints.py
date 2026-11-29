# SenseNova-U1.6 support for Forge Neo
# Recognizing a SenseNova checkpoint and splitting its keys between the two towers. No Forge imports: the CPU tests
# run it on the real checkpoints' headers.
#
# One file holds both towers. Comfy-Org's checkpoints (and upstream's sharded release) keep upstream's names: the
# understanding tower as language_model.* and vision_model.embeddings.*, the generation tower beside it with a
# "_mot_gen" suffix (q_proj_mot_gen, norm_mot_gen, ...) and fm_modules.* (its patch embedding, time embedders and pixel
# head). A file saved from ComfyUI after its conversion has the generation tower bare (layers.*, patch_embed.*, head.*)
# and the understanding tower under text_encoders.*. Both become the names of SenseNovaGeneration (under the
# diffusion-model prefix) and SenseNovaUnderstanding (under TE_PREFIX), as ComfyUI's convert_sensenova does.
# Upstream's own GGUF and Native W8A8 releases keep upstream's names too; quantize.py makes their storage Forge's.

from . import quantize

# not ComfyUI's "sensenova_u15": Forge Neo might gain a guess of its own under that name some day
IMAGE_MODEL = "sensenova_extension"
TE_NAME = "sensenova"
TE_PREFIX = f"text_encoders.{TE_NAME}."

UPSTREAM_KEYS = ("fm_modules.vision_model_mot_gen.embeddings.patch_embedding.weight", "fm_modules.fm_head.conv1.weight",
                 "language_model.model.layers.0.self_attn.q_proj_mot_gen.weight",
                 "language_model.model.layers.0.self_attn.q_norm_hw_mot_gen.weight")
COMFY_KEYS = ("patch_embed.patch_embedding.weight", "head.conv1.weight", "layers.0.self_attn.q_proj.weight",
              "layers.0.self_attn.q_norm_hw.weight")
# the 8B MoT: a 1024-wide vision patch embedding and 32 query heads of 128 (ComfyUI's detection checks the same)
VISION_WIDTH = 1024
QUERY_WIDTH = 4096
TE_IDENTITY = "language_model.model.embed_tokens.weight"
TE_NORM = "language_model.model.norm.weight"
LM_HEAD = "language_model.lm_head.weight"
# ComfyUI's marker that the file is pixel space (a scalar), not a weight
DROPPED_KEYS = ("vae.pixel_space_vae",)

MISSING_TE = ("this SenseNova checkpoint has no understanding tower (language_model.*): use a complete checkpoint, "
              "such as Comfy-Org's sensenova_u1.6_8b_mot_int8_convrot.safetensors")


def shape_of(value):
    # a torch tensor, or a safetensors header entry {"dtype", "shape", "data_offsets"}
    if isinstance(value, dict):
        return tuple(value["shape"])
    return tuple(value.shape)


def layout(state_dict, prefix: str = "") -> str | None:
    """"upstream", "comfy" or None (not SenseNova) for the keys under prefix."""
    if all(f"{prefix}{k}" in state_dict for k in UPSTREAM_KEYS):
        vision = f"{prefix}{UPSTREAM_KEYS[0]}"
        query = f"{prefix}{UPSTREAM_KEYS[2]}"
    elif all(f"{prefix}{k}" in state_dict for k in COMFY_KEYS):
        vision = f"{prefix}{COMFY_KEYS[0]}"
        query = f"{prefix}{COMFY_KEYS[2]}"
    else:
        return None
    if shape_of(state_dict[vision])[0] != VISION_WIDTH or shape_of(state_dict[query])[0] != QUERY_WIDTH:
        return None
    return "upstream" if vision.endswith(UPSTREAM_KEYS[0]) else "comfy"


def detect(state_dict, key_prefix: str = "") -> dict | None:
    """The unet config of a SenseNova checkpoint, or None when it is not one."""
    if layout(state_dict, key_prefix) is None:
        return None
    return {"image_model": IMAGE_MODEL}


def generation_name(name: str) -> str:
    """An upstream generation-tower key -> SenseNovaGeneration's."""
    name = name.removeprefix("language_model.model.").removeprefix("fm_modules.")
    name = name.replace("vision_model_mot_gen.embeddings.", "patch_embed.").replace("fm_head.", "head.")
    return name.replace("_mot_gen", "")


def is_understanding(name: str) -> bool:
    return name.startswith("vision_model.") or (name.startswith("language_model.") and "_mot_gen" not in name)


def understanding_name(name: str) -> str:
    return name.replace("vision_model.embeddings.", "vision_model.", 1)


def split(state_dict: dict, unet_prefix: str) -> bool:
    """Rename, in place, a SenseNova checkpoint's keys under unet_prefix (Forge's loader puts the whole file there)
    into the generation tower's (still under unet_prefix) and the understanding tower's (under TE_PREFIX). Returns
    whether the file has lm_head. Values move, they are not copied."""
    for key in DROPPED_KEYS:
        state_dict.pop(key, None)
    kind = layout(state_dict, unet_prefix)
    if kind is not None:
        # upstream's GGUF and Native W8A8 releases (quantize.py), before the keys move: a layer's companions
        # (weight_scale, comfy_quant) keep following its weight through the renames
        quantize.gguf_to_bfloat16(state_dict, unet_prefix)
        quantize.prepare_native(state_dict, unet_prefix)
    if kind == "upstream":
        for key in [k for k in state_dict if k.startswith(unet_prefix)]:
            name = key[len(unet_prefix):]
            if is_understanding(name):
                state_dict[TE_PREFIX + understanding_name(name)] = state_dict.pop(key)
            else:
                state_dict[unet_prefix + generation_name(name)] = state_dict.pop(key)
    elif kind == "comfy":
        root = next((k[: -len(TE_IDENTITY)] for k in state_dict
                     if k.startswith("text_encoders.") and k.endswith(TE_IDENTITY)), None)
        if root is not None and root != TE_PREFIX:
            for key in [k for k in state_dict if k.startswith(root)]:
                state_dict[TE_PREFIX + key[len(root):]] = state_dict.pop(key)
    if f"{TE_PREFIX}{TE_IDENTITY}" not in state_dict or f"{TE_PREFIX}{TE_NORM}" not in state_dict:
        raise ValueError(MISSING_TE)
    return f"{TE_PREFIX}{LM_HEAD}" in state_dict
