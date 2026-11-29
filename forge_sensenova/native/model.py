# SenseNova-U1.6 support for Forge Neo
# huggingface_guess registration, following the MOSS-Image extension's model.py.
#
# Forge's loader prefixes a file without "model.diffusion_model." keys with it, then calls process_vae_state_dict
# before it splits the file by prefix: that is where checkpoints.split moves the understanding tower out from under
# the diffusion model, to text_encoders.sensenova.* (the text encoder) and renames the generation tower's keys.

import os

import torch
from huggingface_guess.model_list import BASE, ModelType

from . import checkpoints
from .pixel_vae import PixelSpace
from .sampling import SHIFT

# absolute path: the loader joins it with its own huggingface folder, and os.path.join keeps an absolute second part.
# Forge Neo turns features on by words in this path ("klein", "Wan", "PiD", "Anima", "Krea-2", "MOSS-Image",
# "Qwen-Image-2.1"); the folder name holds none, and the engine switches them all off anyway
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "huggingface", "sensenova-u1")
UNET_PREFIX = "model.diffusion_model."


class SenseNova(BASE):
    huggingface_repo = CONFIG_DIR

    unet_config = {"image_model": checkpoints.IMAGE_MODEL}

    # rectified flow on pixels; the DiT reads sigma itself (multiplier 1). Upstream's timestep_shift is 3
    sampling_settings = {"shift": SHIFT, "multiplier": 1.0}

    # Forge's estimate (area * dtype size * 0.02 * factor MB, area in pixels here): ~2 GB of activations for one
    # 2048x2048 image in bfloat16, the 4096 tokens through a 4096-wide 42-layer tower with the prompt's keys
    memory_usage_factor = 0.012
    # no float16: upstream runs bfloat16 (or float32)
    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    unet_extra_config = {}
    latent_format = PixelSpace

    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    unet_target = "transformer"

    def clip_target(self, state_dict={}):
        return {checkpoints.TE_NAME: "text_encoder"}

    def model_type(self, state_dict):
        return ModelType.FLOW

    def process_vae_state_dict(self, state_dict):
        self.has_lm_head = checkpoints.split(state_dict, UNET_PREFIX)
        return state_dict


def detect(state_dict: dict, key_prefix: str) -> dict | None:
    return checkpoints.detect(state_dict, key_prefix)
