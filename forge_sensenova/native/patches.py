# SenseNova-U1.6 support for Forge Neo
# Runtime hooks into Forge Neo's loader, sampler and previews. Every hook hands anything that is not SenseNova to the
# original function untouched; Forge Neo itself stays unchanged. Follows the MOSS-Image extension's patches.py.

import functools
import logging
import sys

import torch
from backend import loader, memory_management
from backend.nn import krea
from huggingface_guess import detection, model_list

from . import model, settings
from .engine import SenseNovaEngine
from .pixel_vae import PixelAutoencoder
from .text_model import SenseNovaUnderstanding
from .transformer import SenseNovaGeneration

logger = logging.getLogger("forge_sensenova")

# the class names in the embedded model_index.json, each routed to a branch of Forge's loader
TRANSFORMER_CLASS = "SenseNovaTransformer2DModel"
TEXT_ENCODER_CLASS = "SenseNovaUnderstanding"
VAE_CLASS = "SenseNovaPixelAutoencoder"

_applied = False


def is_sensenova(sd_model=None) -> bool:
    if sd_model is None:
        from modules import shared

        sd_model = getattr(shared, "sd_model", None)
    return bool(getattr(sd_model, "is_sensenova", False))


def _hook_detection() -> None:
    original = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        dit_config = model.detect(state_dict, key_prefix)
        if dit_config is not None:
            return dit_config
        return original(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config


def _text_encoder_dtype() -> torch.dtype:
    # Forge's default text encoder dtype is float16 (unless set from the command line), which this model does not
    # run in: bfloat16 storage where the GPU has it. A quantized file keeps its own storage either way
    from backend import args

    for flag, dtype in (("fp16_text_enc", torch.float16), ("bf16_text_enc", torch.bfloat16),
                        ("fp32_text_enc", torch.float32)):
        if getattr(args.args, flag, False):
            return dtype
    device = memory_management.text_encoder_device()
    return torch.bfloat16 if memory_management.should_use_bf16(device) else torch.float32


def _hook_components() -> None:
    original = loader.load_huggingface_component

    # wraps leaves __wrapped__ behind, which inspect.getsource follows: the compat checks of the other extensions that
    # read Forge's loader source still reach it through this hook
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if not isinstance(guess, model.SenseNova):
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

        if cls_name == TRANSFORMER_CLASS:
            # the Krea 2 branch is Forge's generic DiT load: dtype, quantization (INT8 ConvRot, FP8, GGUF) and device
            # handling; it imports backend.nn.krea.SingleStreamDiT inside the function, so the swap routes the build
            original_krea = krea.SingleStreamDiT
            krea.SingleStreamDiT = SenseNovaGeneration
            try:
                return original(guess, component_name, lib_name, "Krea2Transformer2DModel", repo_path, state_dict)
            finally:
                krea.SingleStreamDiT = original_krea
        if cls_name == TEXT_ENCODER_CLASS:
            # the Qwen3 branch does the same for text encoders; the embedded config's hidden size (4096) makes it
            # import backend.nn.llm.llama.Qwen3_8B inside the call
            from backend.nn.llm import llama

            original_class = llama.Qwen3_8B
            original_dtype = memory_management.text_encoder_dtype
            llama.Qwen3_8B = SenseNovaUnderstanding
            memory_management.text_encoder_dtype = lambda *a, **k: _text_encoder_dtype()
            try:
                return original(guess, component_name, lib_name, "Qwen3Model", repo_path, state_dict)
            finally:
                llama.Qwen3_8B = original_class
                memory_management.text_encoder_dtype = original_dtype
        if cls_name == VAE_CLASS:
            return PixelAutoencoder()

        return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

    loader.load_huggingface_component = load_huggingface_component


def _hook_additional_files() -> None:
    # a SenseNova checkpoint holds everything it needs; files still selected under VAE / Text Encoder (from another
    # model) are left out instead of being sorted into it
    original = loader.replace_state_dict

    def replace_state_dict(sd, asd, *rest):
        # Forge Neo calls (sd, asd, guess, path), and (sd, asd, metadata, guess, path) since its GGUF update
        guess = rest[-2]
        if isinstance(guess, model.SenseNova):
            logger.warning("[SenseNova] the checkpoint has its own text encoder and works on pixels: the file "
                           f"selected under VAE / Text Encoder is not used ({rest[-1]})")
            return sd
        return original(sd, asd, *rest)

    loader.replace_state_dict = replace_state_dict


def _hook_cond_concat() -> None:
    # conditionings of different lengths never share a batch (older Forge Neo builds repeat the shorter one up to a
    # common length, which would make the prompt's keys and values another prompt's)
    from backend.sampling.condition import ConditionCrossAttn

    original = ConditionCrossAttn.can_concat

    def can_concat(self, other):
        if self.cond.shape != other.cond.shape and is_sensenova():
            return False
        return original(self, other)

    ConditionCrossAttn.can_concat = can_concat


def _hook_can_reference() -> None:
    # ImageStitch (Forge's built-in multi-image input) only hands its images to the models dynamic_args.can_reference
    # names; SenseNova takes references too
    from backend.args import dynamic_args

    original = getattr(dynamic_args, "can_reference", None)
    if original is None or getattr(original, "_sensenova", False):
        return

    def can_reference():
        return is_sensenova() or original()

    can_reference._sensenova = True
    dynamic_args.can_reference = can_reference


def _hook_previews() -> None:
    # live previews and Forge's "Approx NN" / "TAESD" decode and encode methods assume a latent space; SenseNova's
    # samples are the picture already. Modules that imported the functions by name get the wrapper too
    from modules import sd_samplers_common

    original_decode = sd_samplers_common.samples_to_images_tensor
    original_encode = sd_samplers_common.images_tensor_to_samples

    @functools.wraps(original_decode)
    def samples_to_images_tensor(sample, approximation=None, model=None):
        if is_sensenova(model):
            return sample.float()
        return original_decode(sample, approximation, model)

    @functools.wraps(original_encode)
    def images_tensor_to_samples(image, approximation=None, model=None):
        if is_sensenova(model) and approximation not in (None, 0):
            approximation = 0  # "Full": the engine takes the picture as is
        return original_encode(image, approximation, model)

    for module in list(sys.modules.values()):
        for name, wrapper, original in (("samples_to_images_tensor", samples_to_images_tensor, original_decode),
                                        ("images_tensor_to_samples", images_tensor_to_samples, original_encode)):
            if getattr(module, name, None) is original:
                try:
                    setattr(module, name, wrapper)
                except Exception:
                    pass


def _hook_self_correction() -> None:
    # txt2img's sample, once per batch: self_correction.wrap hands everything but SenseNova with the setting on back
    from modules.processing import StableDiffusionProcessingTxt2Img

    from . import self_correction

    original = StableDiffusionProcessingTxt2Img.sample
    if getattr(original, "_sensenova", False):
        return
    StableDiffusionProcessingTxt2Img.sample = self_correction.wrap(original)


def _register_scheduler() -> None:
    from modules import sd_schedulers, shared

    from . import sampling

    if sampling.LABEL in sd_schedulers.schedulers_map:
        return
    entry = sd_schedulers.Scheduler(sampling.NAME, sampling.LABEL, sampling.sigmas, aliases=list(sampling.ALIASES))
    sd_schedulers.all_schedulers.append(entry)
    if entry.label not in shared.opts.hide_schedulers:
        sd_schedulers.schedulers.append(entry)
    sd_schedulers.schedulers_map.update({entry.name: entry, entry.label: entry,
                                         **{alias: entry for alias in (entry.aliases or [])}})


def apply() -> None:
    global _applied
    if _applied:
        return

    _hook_detection()
    if model.SenseNova not in model_list.models:
        model_list.models.append(model.SenseNova)
    if SenseNovaEngine not in loader.possible_models:
        loader.possible_models = (*loader.possible_models, SenseNovaEngine)
    _hook_components()
    _hook_additional_files()
    _hook_cond_concat()
    _hook_can_reference()
    try:
        _hook_self_correction()
    except Exception as e:
        # everything else works; only the self-correction setting does nothing
        logger.warning(f"[SenseNova] could not hook self-correction: {e}")
    try:
        _hook_previews()
    except Exception as e:
        # sampling still works; only the previews of a non-Full decode method may look wrong
        logger.warning(f"[SenseNova] could not hook the previews: {e}")
    try:
        _register_scheduler()
    except Exception as e:
        # the model still works: Simple gives the same shifted curve on Forge's 1000-step grid
        logger.warning(f"[SenseNova] could not add the SenseNova scheduler: {e}")
    try:
        settings.register()
    except Exception as e:
        # the defaults apply: the img2img picture is a reference, automatic reference size, no think mode
        logger.warning(f"[SenseNova] could not add its settings: {e}")
    try:
        from . import presets

        presets.register()
    except Exception as e:
        # the model still works: Euler, SenseNova, 50 steps, CFG 4 by hand
        logger.warning(f"[SenseNova] could not add the sensenova UI preset: {e}")

    _applied = True
    print(f"[SenseNova] native backend enabled (torch {torch.__version__})")
