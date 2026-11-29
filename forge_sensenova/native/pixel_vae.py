# SenseNova-U1.6 support for Forge Neo
# SenseNova samples pixels directly; Forge's pipeline still goes through a VAE object. This one is the identity at
# 1x: "latents" are the RGB image in [-1, 1] (B, 3, H, W), as upstream's sampler holds it (normalized with mean and
# std 0.5). With an upscale ratio of 1 Forge's txt2img makes a full-size 3-channel noise, img2img and ImageStitch hand
# their pictures through unchanged, and hires fix's latent upscale resizes the picture itself.

import torch
from huggingface_guess.latent import LatentFormat


class PixelSpace(LatentFormat):
    """Pixel "latents": 3 channels, no scaling; the live preview's RGB factors are the identity."""

    latent_channels = 3

    def __init__(self):
        self.latent_channels = 3
        self.scale_factor = 1.0
        self.shift_factor = 0.0
        self.latent_rgb_factors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.latent_rgb_factors_bias = None
        self.taesd_decoder_name = None

    def process_in(self, latent):
        return latent

    def process_out(self, latent):
        return latent


class PixelAutoencoder(torch.nn.Module):
    """The VAE component: no weights. encode/decode take and give images as Forge's VAE classes do."""

    def __init__(self):
        super().__init__()
        self.latent_format = PixelSpace()
        # a buffer so the patcher has something to place; it holds nothing
        self.register_buffer("pixel_space", torch.zeros(1), persistent=False)

    def process_in(self, latent):
        return latent

    def process_out(self, latent):
        return latent

    def encode(self, image):
        return image * 2.0 - 1.0

    def decode(self, latent):
        return (latent * 0.5 + 0.5).clamp(0.0, 1.0)


def vae_class():
    """Forge's VAE wrapper around PixelAutoencoder (built when Forge is imported)."""
    from backend import memory_management
    from backend.patcher.base import ModelPatcher
    from backend.patcher.vae import VAE

    class PixelVAE(VAE):
        def __init__(self, model=None, no_init=False, **kwargs):
            super().__init__(no_init=True)
            if no_init:
                return
            self.first_stage_model = model.eval()
            self.output_channels = 3
            self.upscale_ratio = 1
            self.downscale_ratio = 1
            self.upscale_index_formula = None
            self.downscale_index_formula = None
            self.latent_dim = 2
            self.latent_channels = 3
            self.memory_used_encode = lambda shape, dtype: 0
            self.memory_used_decode = lambda shape, dtype: 0
            self.device = memory_management.vae_device()
            self.vae_dtype = torch.float32
            self.output_device = memory_management.intermediate_device()
            self.patcher = ModelPatcher(self.first_stage_model, load_device=self.device,
                                        offload_device=memory_management.vae_offload_device())
            self.is_wan = False

        def clone(self):
            n = PixelVAE(no_init=True)
            n.__dict__.update(self.__dict__)
            n.patcher = self.patcher.clone()
            return n

        # Forge's VAE takes (B, H, W, C) images in [0, 1] and gives (B, C, H, W) latents, and back
        def encode(self, pixel_samples):
            return self.first_stage_model.encode(pixel_samples.movedim(-1, 1).float()).to(self.output_device)

        def decode(self, samples_in):
            return self.first_stage_model.decode(samples_in.float()).movedim(1, -1).to(self.output_device)

        def encode_tiled(self, pixel_samples, *args, **kwargs):
            return self.encode(pixel_samples)

        def decode_tiled(self, samples, *args, **kwargs):
            return self.decode(samples)

    return PixelVAE
