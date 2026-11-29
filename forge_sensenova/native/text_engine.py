# SenseNova-U1.6 support for Forge Neo
# Prompts -> SenseNova conditionings: each prompt in upstream's chat template, the reference images in its user turn,
# run through the understanding tower once; the keys and values of every layer come back packed (kvpack), one
# (1 + T, width) tensor per prompt.
#
# - positive prompt: the system message, the user's text (after the references, when there are some), and the
#   assistant turn opened with an empty think block and <img>;
# - negative prompt without references: an empty prompt is upstream's text-unconditional query (no system message);
#   a typed negative prompt goes in the same template as a positive one, as ComfyUI encodes it;
# - negative prompt with references: upstream's image-unconditional query, the references alone (the text unused);
# - think mode (positive only): the assistant turn opens "<think>\n", the model writes its reasoning greedily up to
#   </think>, and "\n\n<img>" follows, as upstream's think_mode does.
#
# The tokenizer is upstream's (Qwen2Tokenizer with SenseNova's added tokens, embedded). Only the template may yield
# protocol tokens: the user's text is tokenized with special tokens split.
#
# Self-correction (interleave.py) continues from the prefix a positive prompt was last encoded with: encode keeps it
# (ids, grids, references) per prompt line in last_positive, which outlives Forge's prompt cache hits.

import logging

import torch

from . import conditioning, interleave, kvpack

logger = logging.getLogger("forge_sensenova")

MAX_LENGTH = 8192


class Prefix:
    """What a positive prompt line was encoded with: the final ids (template, references, thinking), the reference
    grids and the references (normalized, on the CPU)."""

    def __init__(self, ids: list[int], grids: list[tuple[int, int]], references: list[torch.Tensor]):
        self.ids = ids
        self.grids = grids
        self.references = references


class SenseNovaTextEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        # prompt line -> Prefix, of the last call that encoded positive prompts
        self.last_positive: dict[str, Prefix] = {}

    def _tokens(self, text: str, split_special: bool = False) -> list[int]:
        if not text:
            return []
        try:
            return list(self.tokenizer.encode(text, add_special_tokens=False, split_special_tokens=split_special))
        except TypeError:
            # a tokenizer without split_special_tokens: drop the protocol markers from typed text instead
            if split_special:
                for marker in ("<img>", "</img>", "<IMG_CONTEXT>", "<think>", "</think>", "<|im_start|>",
                               "<|im_end|>"):
                    text = text.replace(marker, marker.replace("<", "< "))
            return list(self.tokenizer.encode(text, add_special_tokens=False))

    def prompt_ids(self, text: str, thinking: bool = False) -> list[int]:
        # surrounding whitespace is dropped, so the spaces a removed LoRA tag leaves behind do not change the prompt,
        # and "", " " or only LoRA tags are upstream's empty prompt
        text = text.strip()
        if not text and not thinking:
            return self._tokens(conditioning.UNCONDITIONAL_PROMPT)
        head, body, tail = conditioning.prompt_parts(text, thinking)
        return self._tokens(head) + self._tokens(body, split_special=True) + self._tokens(tail)

    def ids(self, text: str, grids, negative: bool, thinking: bool) -> list[int]:
        if grids and negative:
            return conditioning.condition_input_ids([], grids, image_only=True)
        ids = self.prompt_ids(text, thinking)
        return conditioning.condition_input_ids(ids, grids) if grids else ids

    def count(self, text: str, thinking: bool = False) -> int:
        return len(self.prompt_ids(text, thinking))

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode([t for t in tokens if t != conditioning.THINK_END_ID], skip_special_tokens=True)

    @torch.inference_mode()
    def encode(self, text, references, negative, device, dtype, think_tokens=0, should_stop=None, progress=None):
        """One prompt -> (conditioning (1 + T, width) on the CPU, the thinking text or None). references: the
        understanding tower's inputs, (1, 3, h, w) normalized, on the 32 px grid."""
        grids = [conditioning.reference_grid(*r.shape[-2:]) for r in references]
        thinking = think_tokens > 0 and not negative
        ids = self.ids(text, grids, negative, thinking)
        if len(ids) > MAX_LENGTH:
            logger.warning(f"[SenseNova] the prompt has {len(ids)} tokens, more than {MAX_LENGTH}")
        ids, indexes, mask, prefix_time = conditioning.prefix_layout(ids, grids, dtype=torch.float32)
        selected = conditioning.image_token_mask(ids)
        keys, values, hidden = self.text_encoder.prefix(ids, indexes, mask, references, device, dtype,
                                                        selected=selected)
        thought = None
        if thinking:
            tokens = self.text_encoder.think(keys, values, hidden, prefix_time, device, dtype, think_tokens,
                                             should_stop=should_stop, progress=progress)
            thought = self.decode(tokens).strip()
            suffix = tokens + list(conditioning.THINK_SUFFIX_IDS)
            indexes, mask, prefix_time = conditioning.extend_prefix(indexes, mask, prefix_time, len(suffix))
            ids = torch.cat((ids, torch.tensor(suffix, dtype=torch.long)))
            selected = torch.cat((selected, torch.zeros(len(suffix), dtype=torch.bool)))
            del keys, values, hidden
            keys, values, _ = self.text_encoder.prefix(ids, indexes, mask, references, device, dtype,
                                                       selected=selected)
        packed = kvpack.pack(keys, values, prefix_time).cpu()
        del keys, values
        if not negative:
            self.last_positive[text] = Prefix(ids.tolist(), grids, [r.detach().cpu() for r in references])
        return packed, thought

    def _prefix(self, ids: list[int], grids, references, device, dtype):
        ids, indexes, mask, prefix_time = conditioning.prefix_layout(ids, grids, dtype=torch.float32)
        keys, values, hidden = self.text_encoder.prefix(ids, indexes, mask, references, device, dtype,
                                                        selected=conditioning.image_token_mask(ids))
        return keys, values, hidden, prefix_time

    @torch.inference_mode()
    def encode_ids(self, ids: list[int], grids, references, device, dtype) -> torch.Tensor:
        """A prefix given as ids (its image blocks filled by references, in order) -> conditioning (1 + T, width) on
        the CPU, the whole prefix recomputed as ComfyUI does between interleave rounds."""
        keys, values, _, prefix_time = self._prefix(ids, grids, references, device, dtype)
        packed = kvpack.pack(keys, values, prefix_time).cpu()
        del keys, values
        return packed

    @torch.inference_mode()
    def encode_history(self, history: interleave.History, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The positive and negative conditionings of a self-correction history waiting for its next image."""
        positive = self.encode_ids(history.ids, history.grids, history.pictures, device, dtype)
        negative = self.encode_ids(history.negative_ids(), history.grids, history.pictures, device, dtype)
        return positive, negative

    @torch.inference_mode()
    def critique(self, history: interleave.History, device, dtype, max_tokens=interleave.CRITIQUE_TOKENS,
                 should_stop=None, progress=None) -> tuple[list[int], int | None]:
        """Greedy text after the history's last image, up to <img> (another image) or <|im_end|>: (tokens, stop)."""
        keys, values, hidden, prefix_time = self._prefix(history.ids, history.grids, history.pictures, device, dtype)
        return self.text_encoder.decode(keys, values, hidden, prefix_time, device, dtype, max_tokens,
                                        stops=interleave.STOPS, should_stop=should_stop, progress=progress)
