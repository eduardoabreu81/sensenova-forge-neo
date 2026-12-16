# SenseNova-U1.6 support for Forge Neo
# The SenseNova diffusion engine: text-to-image, image-to-image and editing from reference images (the img2img picture
# and ImageStitch's), in pixel space. Follows the MOSS-Image extension's engine.
#
# References are kept as pictures ((1, 3, H, W) in [-1, 1], on the CPU) when Forge "encodes" them, and go into the
# prompt when it is encoded: the negative prompt is encoded first (setup_conds), so the img2img picture is read by
# both and dropped after the positive one. Forge's prompt cache already notices a new img2img picture (its hash is
# part of the cache key) and new ImageStitch images (ImageStitch clears the cache).

import inspect
import logging

import torch
from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher

from . import cfg_norm, conditioning, settings
from .checkpoints import TE_NAME
from .model import SenseNova
from .pixel_vae import vae_class
from .sampling import SHIFT, pictures_key, predictor_class
from .text_engine import MAX_LENGTH, SenseNovaTextEngine

logger = logging.getLogger("forge_sensenova")

# Forge Neo's per-model flags, set by words in the checkpoint path or the embedded folder's: none applies here
FORGE_FLAGS = ("kontext", "edit", "qwen21", "klein", "wan", "pid", "anima", "krea2", "moss")
THINKING_PARAM = "SenseNova thinking"


def _base_takes_size() -> bool:
    # Forge's own set_shift: (shift, width, height) until 2026-12-13, (shift) since then
    kinds = inspect.signature(ForgeDiffusionEngine.set_shift).parameters
    return "width" in kinds or any(x.kind is x.VAR_POSITIONAL for x in kinds.values())


def _should_stop() -> bool:
    from modules import shared

    return bool(shared.state.interrupted or shared.state.skipped)


def _progress(step: int, total: int) -> None:
    if step == 1 or step % 64 == 0:
        print(f"[SenseNova] thinking: {step}/{total} tokens", end="\r", flush=True)


def _critique_progress(step: int, total: int) -> None:
    if step == 1 or step % 64 == 0:
        print(f"[SenseNova] self-correction: {step}/{total} tokens", end="\r", flush=True)


class SenseNovaEngine(ForgeDiffusionEngine):
    matched_guesses = [SenseNova]
    # the reference pictures of the last positive prompt (sampling.pictures_key), for the edit's starting noise
    edit_key = 0

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        text_encoder = huggingface_components["text_encoder"]
        text_encoder.has_lm_head = bool(getattr(estimated_config, "has_lm_head", True))
        clip = CLIP(model_dict={TE_NAME: text_encoder}, tokenizer_dict={TE_NAME: huggingface_components["tokenizer"]})

        vae = vae_class()(model=huggingface_components["vae"])

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None,
                                      k_predictor=predictor_class()(estimated_config), config=estimated_config)

        self.text_engine_sensenova = SenseNovaTextEngine(text_encoder=getattr(clip.cond_stage_model, TE_NAME),
                                                         tokenizer=getattr(clip.tokenizer, TE_NAME))

        # upstream's CFG normalization, off unless chosen in Settings (cfg_norm.py); read at each sampling step
        unet.model_options.setdefault("sampler_post_cfg_function", []).append(cfg_norm.post_cfg(settings.cfg_norm))
        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        # Forge's Shift slider (the "sensenova" preset shows it) sets the flow shift each generation
        self.use_shift = True
        self.is_sensenova = True
        for flag in FORGE_FLAGS:
            if hasattr(dynamic_args, flag):
                setattr(dynamic_args, flag, False)

    def set_shift(self, shift: float, width: int = 0, height: int = 0, *args, **kwargs):
        """Forge calls this before each sampling pass (Hires fix too); until 2026-12-13 with the pass's size, which this
        shift does not depend on but Forge's own set_shift asked for, since then without it. Returns the shift applied:
        a newer Forge Neo writes Shift / Hires Shift in the infotext from it; an older one writes the slider's value, the
        same one unless the slider is at 0 or below."""
        # a preset without the Shift slider still passes its Distilled CFG value: upstream's 3 then
        if not shift or shift <= 0:
            shift = SHIFT
        # Forge's own returns what it applied, None without use_shift; before its presets rewrite it returned nothing
        applied = super().set_shift(shift, width, height) if _base_takes_size() else super().set_shift(shift)
        if applied is None and self.use_shift:
            applied = shift
        return applied

    def _compute_dtype(self, device) -> torch.dtype:
        # upstream runs bfloat16; float16 overflows in this model, float32 is the fallback
        return torch.bfloat16 if memory_management.should_use_bf16(device) else torch.float32

    def _references(self, consume: bool) -> list[torch.Tensor]:
        """The pictures that go into the prompt, sized and normalized for the understanding tower."""
        pictures = list(self.ref_latents)
        if self.ini_latent is not None:
            if settings.reference_input():
                pictures.insert(0, self.ini_latent)
            if consume:
                self.ini_latent = None
        if consume:
            self.edit_key = pictures_key(pictures)
        if not pictures:
            return []
        pixels = conditioning.reference_pixels(len(pictures), settings.reference_megapixels())
        return [conditioning.normalize_reference(conditioning.fit_reference(p, pixels)) for p in pictures]

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        negative = bool(getattr(prompt, "is_negative_prompt", False))
        references = self._references(consume=not negative)
        think_tokens = 0 if negative else settings.think_tokens()
        device = self.forge_objects.clip.patcher.load_device
        dtype = self._compute_dtype(device)

        conds, cache, thoughts = [], {}, []
        if not negative:
            # what self-correction continues from (text_engine.Prefix), for this call's lines only
            self.text_engine_sensenova.last_positive = {}
        for line in prompt:
            if line not in cache:
                cond, thought = self.text_engine_sensenova.encode(line, references, negative, device, dtype,
                                                                  think_tokens=think_tokens,
                                                                  should_stop=_should_stop, progress=_progress)
                cache[line] = cond
                if thought is not None:
                    thoughts.append(thought)
                    print(f"\n[SenseNova] thinking:\n{thought}\n", flush=True)
            conds.append(cache[line])

        if references and not negative:
            dynamic_args.last_extra_generation_params["SenseNova references"] = len(references)
        if thoughts:
            dynamic_args.last_extra_generation_params[THINKING_PARAM] = thoughts[0]
        return conds

    def _text_device(self):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        device = self.forge_objects.clip.patcher.load_device
        return device, self._compute_dtype(device)

    @torch.inference_mode()
    def sensenova_critique(self, history, max_tokens: int) -> tuple[list[int], int | None]:
        """Self-correction: the model's text after the history's last image (text_engine.critique)."""
        device, dtype = self._text_device()
        tokens, stop = self.text_engine_sensenova.critique(history, device, dtype, max_tokens, should_stop=_should_stop,
                                                           progress=_critique_progress)
        print(flush=True)
        return tokens, stop

    @torch.inference_mode()
    def sensenova_encode_history(self, history) -> tuple[torch.Tensor, torch.Tensor]:
        """Self-correction: the positive and negative conditionings of the next image."""
        device, dtype = self._text_device()
        return self.text_engine_sensenova.encode_history(history, device, dtype)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor, *, multiple: int = -1):
        # pixel space: the "latent" is the picture itself; a picture is also a reference (ImageStitch's, or the
        # img2img one, which the prompt encoding reads when the setting allows)
        picture = x[:1].detach().float().cpu().clone()
        if dynamic_args.is_referencing:
            self.ref_latents.append(picture)
        else:
            self.ini_latent = picture
        return x.clone()

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor):
        return x.clone()

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        return self.text_engine_sensenova.count(prompt), MAX_LENGTH
