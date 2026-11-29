# SenseNova-U1.6 support for Forge Neo
# The generation tower: Forge's diffusion model for SenseNova. It works on pixels (no autoencoder): the noisy image
# (B, 3, H, W) goes through its own patch embedding (32 px tokens), gets the time and noise-scale embeddings added,
# runs the 42 generation layers attending to the prompt's keys and values (the conditioning, kvpack) and to itself,
# and a pixel-shuffle head predicts the clean image. Ported from ComfyUI's SenseNovaU15 (comfy/ldm/sensenova/model.py)
# and upstream's _t2i_predict_v (see native/__init__.py).
#
# Forge's flow sampling hands the sigma as the timestep (multiplier 1) and takes a velocity v with
# denoised = x - sigma * v. Upstream's time is t = 1 - sigma and its prediction is x0, so v = (x - x0) / sigma, the
# sigma floored at upstream's t_eps (0.02) as its (x0 - z) / (1 - t).clamp_min(t_eps) does.

import torch
import torch.nn as nn

from . import conditioning, kvpack, layers

# not config.json's t_eps (0.05): upstream's generation methods set config.t_eps = t_eps with a default of 0.02
# (modeling_neo_chat.py: t2i_generate, it2i_generate, interleave_gen), and ComfyUI clamps at 0.02
# (comfy/ldm/sensenova/model.py)
T_EPS = 0.02


class SenseNovaGeneration(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList(layers.DecoderLayer() for _ in range(layers.LAYERS))
        self.norm = nn.RMSNorm(layers.HIDDEN, eps=layers.EPS)
        self.patch_embed = layers.VisionEmbeddings()
        self.timestep_embedder = layers.TimestepEmbedder()
        self.noise_scale_embedder = layers.TimestepEmbedder()
        self.head = layers.ConvDecoder()

    def forward(self, x, timestep, context=None, transformer_options={}, **kwargs):
        if context is None:
            raise ValueError("SenseNova needs its text conditioning")
        if context.shape[0] != x.shape[0]:
            # Forge repeats the conditioning to the batch; anything else is one prompt for several images
            if x.shape[0] % context.shape[0]:
                raise ValueError(f"SenseNova got {context.shape[0]} prompts for {x.shape[0]} images")
            context = context.repeat_interleave(x.shape[0] // context.shape[0], dim=0)
        keys, values, prefix_time = kvpack.unpack(context, len(self.layers), layers.KV_HEADS, layers.HEAD_DIM)

        height, width = x.shape[-2:]
        x = conditioning.pad_to_grid(x)
        batch, _, padded_h, padded_w = x.shape
        rows, columns = padded_h // conditioning.MERGED_PATCH_SIZE, padded_w // conditioning.MERGED_PATCH_SIZE
        dtype = x.dtype
        sigma = timestep.float().view(-1)
        if sigma.shape[0] != batch:
            sigma = sigma.expand(batch)

        image = self.patch_embed(x)
        noise_scale = conditioning.resolution_noise_scale(padded_h, padded_w) / conditioning.NOISE_MAX
        embedding = self.timestep_embedder(1.0 - sigma, dtype)
        embedding = embedding + self.noise_scale_embedder(torch.full_like(sigma, noise_scale), dtype)
        image = image + embedding[:, None, :]

        positions = torch.arange(rows * columns, device=x.device)
        indexes = torch.stack((prefix_time.to(x.device)[:, None].expand(batch, rows * columns),
                               (positions // columns)[None].expand(batch, -1),
                               (positions % columns)[None].expand(batch, -1)))
        rope = layers.mrope(indexes, dtype)

        for index, layer in enumerate(self.layers):
            transformer_options["block_index"] = index
            image, _, _ = layer(image, rope, past_key=keys[index], past_value=values[index],
                                transformer_options=transformer_options)

        image = self.norm(image).view(batch, rows, columns, layers.HIDDEN).permute(0, 3, 1, 2)
        predicted = self.head(image)
        # in float32: Forge turns it back into denoised = x - sigma * v
        velocity = (x.float() - predicted.float()) / sigma.clamp_min(T_EPS).view(batch, 1, 1, 1)
        return velocity[..., :height, :width]
