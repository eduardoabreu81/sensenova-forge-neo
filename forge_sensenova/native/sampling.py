# SenseNova-U1.6 support for Forge Neo
# Sampling pieces that differ from Forge's flow defaults:
# - the starting noise is stronger the larger the image (upstream's "resolution" noise scale, sqrt(tokens / 64), at
#   most 16): Forge's k-diffusion samplers start from predictor.noise_scaling, for txt2img and img2img alike, so a
#   predictor subclass is enough;
# - the "SenseNova" scheduler: upstream's grid, sigma_i = shift(1 - i / n) for i = 0..n (the time-shifted linspace,
#   last sigma 0), with the shift Forge's Shift slider sets on the predictor (3 by default);
# - an edit's starting noise is shuffled (decorrelate), as the Qwen-Image 2.1 extension does.

import hashlib

import torch

from .conditioning import resolution_noise_scale

SHIFT = 3.0

NAME = "sensenova"
LABEL = "SenseNova"
ALIASES = ("SenseNova-U1", "sensenova_u1")


def time_snr_shift(shift: float, value: torch.Tensor) -> torch.Tensor:
    if shift == 1.0:
        return value
    return shift * value / (1.0 + (shift - 1.0) * value)


def schedule(n: int, shift: float = SHIFT) -> torch.Tensor:
    if n < 1:
        raise ValueError("SenseNova needs at least one step")
    return time_snr_shift(shift, torch.linspace(1.0, 0.0, n + 1, dtype=torch.float32))


def pictures_key(pictures) -> int:
    """A number that stands for an edit's reference pictures (tensors), 0 without any."""
    if not pictures:
        return 0
    digest = hashlib.sha256()
    for picture in pictures:
        digest.update(picture.detach().float().mul(255).round().to(torch.int16).cpu().contiguous().numpy().tobytes())
    return (int.from_bytes(digest.digest()[:8], "little") >> 1) or 1


def decorrelate(noise: torch.Tensor, key: int) -> torch.Tensor:
    """An edit's starting noise, its pixels shuffled in an order that follows from the reference pictures. With the seed
    and size that made a picture, its edit would start from the very noise the picture grew from: the model reads the
    match as detail and burns the edit (harsh contrast, black and white grain). The noise stays Gaussian, and the same
    seed and pictures still give the same edit."""
    if not key:
        return noise
    height, width = noise.shape[-2:]
    order = torch.randperm(height * width, generator=torch.Generator().manual_seed(key)).to(noise.device)
    return noise.flatten(-2)[..., order].reshape(noise.shape)


def current_shift() -> float:
    """The shift the loaded model's predictor has (Forge's Shift slider sets it each generation)."""
    try:
        from modules import shared

        shift = float(shared.sd_model.forge_objects.unet.model.predictor.shift)
    except Exception:
        return SHIFT
    return shift if shift > 0 else SHIFT


def sigmas(n, sigma_min=None, sigma_max=None, inner_model=None, device="cpu", **kwargs):
    return schedule(n, current_shift()).to(device)


def predictor_class():
    """Forge's PredictionDiscreteFlow with SenseNova's noise scaling (built when Forge is imported)."""
    from backend.modules.k_prediction import PredictionDiscreteFlow

    class SenseNovaPrediction(PredictionDiscreteFlow):
        def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
            sigma = sigma.view(sigma.shape[:1] + (1,) * (noise.ndim - 1))
            scale = resolution_noise_scale(latent_image.shape[-2], latent_image.shape[-1])
            return sigma * (scale * noise) + (1.0 - sigma) * latent_image

    return SenseNovaPrediction
