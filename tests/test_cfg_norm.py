# SenseNova-U1.6 support for Forge Neo
# Upstream's CFG normalization on Forge's x0 (post-CFG hook) equals upstream's on the velocity.

import unittest

import torch

from forge_sensenova.native import cfg_norm


def upstream(v_cond, v_pred, mode):
    # modeling_neo_chat.py, on (B, tokens, channels) velocities
    if mode == "global":
        n_c, n_p = torch.norm(v_cond, dim=(1, 2), keepdim=True), torch.norm(v_pred, dim=(1, 2), keepdim=True)
    else:
        n_c, n_p = torch.norm(v_cond, dim=-1, keepdim=True), torch.norm(v_pred, dim=-1, keepdim=True)
    return v_pred * (n_c / (n_p + 1e-8)).clamp(min=0, max=1.0)


def tokens(img):
    # (B, 3, H, W) -> (B, tokens, 3 * 32 * 32), token = a 32 x 32 patch
    b, c, h, w = img.shape
    t = img.view(b, c, h // 32, 32, w // 32, 32).permute(0, 2, 4, 1, 3, 5)
    return t.reshape(b, (h // 32) * (w // 32), c * 32 * 32)


class TestCfgNorm(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(2, 3, 64, 96, generator=g)
        self.cond = torch.randn(2, 3, 64, 96, generator=g)
        uncond = torch.randn(2, 3, 64, 96, generator=g)
        self.cfg = uncond + 4.0 * (self.cond - uncond)  # Forge's CFG on x0
        self.sigma = torch.tensor([0.7, 0.3]).view(2, 1, 1, 1)

    def test_matches_upstream_on_the_velocity(self):
        for mode in ("global", "channel"):
            ours = cfg_norm.normalize(self.x, self.cfg, self.cond, mode)
            v_cond, v_pred = (self.x - self.cond) / self.sigma, (self.x - self.cfg) / self.sigma
            v_new = upstream(tokens(v_cond), tokens(v_pred), mode)
            ours_v = tokens((self.x - ours) / self.sigma)
            torch.testing.assert_close(ours_v, v_new, rtol=1e-4, atol=1e-4)

    def test_none_and_cfg_1_are_untouched(self):
        self.assertIs(cfg_norm.normalize(self.x, self.cfg, self.cond, "none"), self.cfg)
        hook = cfg_norm.post_cfg(lambda: "global")
        args = {"input": self.x, "denoised": self.cfg, "cond_denoised": self.cond, "cond_scale": 1.0}
        self.assertIs(hook(args), self.cfg)
        args["cond_scale"] = 4.0
        self.assertFalse(torch.equal(hook(args), self.cfg))

    def test_only_shrinks(self):
        out = cfg_norm.normalize(self.x, self.cond, self.cond, "global")
        torch.testing.assert_close(out, self.cond)


if __name__ == "__main__":
    unittest.main()
