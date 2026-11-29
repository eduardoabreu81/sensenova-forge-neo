# SenseNova-U1.6 support for Forge Neo
# Upstream's CFG normalization (modeling_neo_chat.py, cfg_norm "global" / "channel"): after classifier-free guidance,
# the guided velocity is scaled down wherever it grew longer than the conditional one, which keeps CFG from
# overcooking contrast and detail (edits at a smaller output size than their references show it most).
#
# Forge hands its post-CFG hook the denoised pictures (x0); in flow matching the velocity is (x - x0) / sigma, so the
# ratio of two velocities' norms is the ratio of their (x - x0): sigma cancels. "global" takes one norm per picture
# (upstream's norm over tokens and channels), "channel" one per 32 x 32 token (upstream's norm over each token's
# channels; SenseNova's token is a 32 x 32 RGB patch). No Forge imports.

import torch

MODES = ("none", "global", "channel")
TOKEN = 32


def _token_norm(d: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> per-token norms broadcast back to (B, 1, H, W); H and W padded to the token grid."""
    b, c, h, w = d.shape
    ph, pw = (-h) % TOKEN, (-w) % TOKEN
    padded = torch.nn.functional.pad(d, (0, pw, 0, ph))
    tokens = padded.view(b, c, (h + ph) // TOKEN, TOKEN, (w + pw) // TOKEN, TOKEN)
    norm = tokens.float().pow(2).sum(dim=(1, 3, 5), keepdim=True).sqrt()
    norm = norm.expand(b, 1, (h + ph) // TOKEN, TOKEN, (w + pw) // TOKEN, TOKEN).reshape(b, 1, h + ph, w + pw)
    return norm[..., :h, :w]


def normalize(x: torch.Tensor, denoised: torch.Tensor, cond_denoised: torch.Tensor, mode: str) -> torch.Tensor:
    """The guided x0 with upstream's CFG normalization: its velocity scaled by min(1, |v_cond| / |v_cfg|)."""
    if mode not in ("global", "channel"):
        return denoised
    d_cfg = (x - denoised).float()
    d_cond = (x - cond_denoised).float()
    if mode == "global":
        dims = tuple(range(1, d_cfg.ndim))
        n_cfg = d_cfg.pow(2).sum(dim=dims, keepdim=True).sqrt()
        n_cond = d_cond.pow(2).sum(dim=dims, keepdim=True).sqrt()
    else:
        n_cfg, n_cond = _token_norm(d_cfg), _token_norm(d_cond)
    scale = (n_cond / (n_cfg + 1e-8)).clamp(min=0.0, max=1.0)
    return (x.float() - d_cfg * scale).to(denoised.dtype)


def post_cfg(mode_of):
    """A Forge sampler_post_cfg_function that reads the mode (mode_of()) at each call."""

    def function(args):
        mode = mode_of()
        if mode == "none" or args.get("cond_scale", 1.0) <= 1.0:
            return args["denoised"]
        return normalize(args["input"], args["denoised"], args["cond_denoised"], mode)

    function._sensenova_cfg_norm = True
    return function
