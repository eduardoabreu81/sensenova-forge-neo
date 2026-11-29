# SenseNova-U1.6 support for Forge Neo
# The understanding tower, Forge's "text encoder" for SenseNova: the language model's own weights (embed_tokens, the
# 42 layers, the final norm, lm_head) and its vision patch embedding for reference images.
#
# Encoding a prompt runs the prefix once and keeps every layer's keys and values (what the generation tower attends
# to); nothing else of its output is used. Upstream's think mode also decodes text greedily with lm_head before the
# image ("<think> ... </think>"), and its tokens join the prefix; self-correction decodes the same way between images
# (the critique, up to the next <img>). Module names follow ComfyUI's SenseNovaTextModel, so
# a checkpoint's keys load after checkpoints.split_upstream renames them.

import torch
import torch.nn as nn

from . import conditioning, layers


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(layers.VOCAB, layers.HIDDEN)
        self.layers = nn.ModuleList(layers.DecoderLayer() for _ in range(layers.LAYERS))
        self.norm = nn.RMSNorm(layers.HIDDEN, eps=layers.EPS)


class _LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Backbone()
        self.lm_head = nn.Linear(layers.HIDDEN, layers.VOCAB, bias=False)


class SenseNovaUnderstanding(nn.Module):
    def __init__(self, config=None, **kwargs):
        super().__init__()
        self.vision_model = layers.VisionEmbeddings()
        self.language_model = _LanguageModel()
        # set by the loader: whether the file had lm_head (think mode needs it)
        self.has_lm_head = True

    def _embed(self, ids: torch.Tensor, device, dtype) -> torch.Tensor:
        return self.language_model.model.embed_tokens(ids.to(device)).to(dtype)

    def prefix(self, ids, indexes, mask, references, device, dtype, selected=None):
        """Run a prefix: ids (L,), indexes (3, L), mask (1, 1, L, L), references normalized (1, 3, h, w) in prompt
        order, filling the tokens `selected` marks (by default the image tokens of ids). Returns (keys, values, last
        hidden state): keys and values one (1, 8, L, 128) per layer."""
        x = self._embed(ids[None], device, dtype)
        if references:
            features = torch.cat([self.vision_model(r.to(device=device, dtype=dtype)) for r in references], dim=1)
            if selected is None:
                selected = conditioning.image_token_mask(ids)
            x[0, selected.to(device)] = features.reshape(-1, layers.HIDDEN).to(dtype)
        rope = layers.mrope(indexes.to(device), dtype)
        mask = mask.to(device=device, dtype=dtype)
        keys, values = [], []
        for layer in self.language_model.model.layers:
            x, k, v = layer(x, rope, mask=mask)
            keys.append(k)
            values.append(v)
        return keys, values, x

    def _next_token(self, hidden: torch.Tensor) -> int:
        logits = self.language_model.lm_head(self.language_model.model.norm(hidden[:, -1:]))
        return int(logits[0, -1].float().argmax())

    def think(self, keys, values, hidden, prefix_time, device, dtype, max_tokens, should_stop=None, progress=None):
        """Greedy decoding after a prefix that ends with "<think>\\n", as upstream's _generate_think: stops at
        </think> (kept) or <|im_end|> (dropped), at most max_tokens, or early when should_stop() says so (Interrupt
        or Skip: the image still follows, with the reasoning so far). Returns the token ids."""
        tokens, stop = self.decode(keys, values, hidden, prefix_time, device, dtype, max_tokens,
                                   stops=(conditioning.THINK_END_ID, conditioning.IM_END_ID), should_stop=should_stop,
                                   progress=progress)
        if stop == conditioning.THINK_END_ID:
            tokens.append(stop)
        return tokens

    def decode(self, keys, values, hidden, prefix_time, device, dtype, max_tokens, stops, should_stop=None,
               progress=None):
        """Greedy decoding after a prefix (its keys, values and last hidden state; its next time index): at most
        max_tokens, up to the first token in stops, or early when should_stop() says so. Returns (the tokens, without
        the stop token; the stop token, or None when the budget or should_stop ended it). Upstream's interleave_gen
        decodes this way between images, stopping at <img> or <|im_end|>."""
        if not self.has_lm_head:
            raise RuntimeError("SenseNova text generation needs language_model.lm_head, which this checkpoint lacks")
        keys, values = list(keys), list(values)
        tokens: list[int] = []
        token = self._next_token(hidden)
        for step in range(max_tokens):
            if should_stop is not None and should_stop():
                break
            if progress is not None:
                progress(step + 1, max_tokens)
            if token in stops:
                return tokens, token
            tokens.append(token)
            if step + 1 == max_tokens:
                break
            x = self._embed(torch.tensor([[token]]), device, dtype)
            position = torch.tensor([prefix_time + step], device=device)
            zero = torch.zeros_like(position)
            rope = layers.mrope(torch.stack((position, zero, zero)), dtype)
            for index, layer in enumerate(self.language_model.model.layers):
                x, k, v = layer(x, rope, past_key=keys[index], past_value=values[index])
                keys[index] = torch.cat((keys[index], k), dim=2)
                values[index] = torch.cat((values[index], v), dim=2)
            token = self._next_token(x)
        return tokens, None
