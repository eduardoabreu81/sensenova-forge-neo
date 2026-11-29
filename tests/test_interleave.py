import os

import pytest
import torch

from forge_sensenova.native import conditioning as c
from forge_sensenova.native import interleave, kvpack
from forge_sensenova.native.text_engine import SenseNovaTextEngine
from tests.reference import comfy_interleave as ref
from tests.test_conditioning import PROMPT

CONFIG_DIR = os.path.join(os.path.dirname(c.__file__), "huggingface", "sensenova-u1")


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    return transformers.Qwen2Tokenizer.from_pretrained(os.path.join(CONFIG_DIR, "tokenizer"))


def _ids(values):
    return torch.tensor([list(values)], dtype=torch.long)


def test_system_message_is_comfyuis():
    assert c.SYSTEM_MESSAGE == ref.SYSTEM_MESSAGE
    assert "".join(c.prompt_parts("test")) == ref.build_generation_prompt("test")
    assert c.UNCONDITIONAL_PROMPT == ref.build_unconditional_prompt()


def test_self_correction_prompt_matches_comfyui(tokenizer):
    # ComfyUI's test_sensenova_self_correction_prompt_matches_checkpoint_protocol (test_sensenova_generation.py:323):
    # the image prompt loses its <img>, which the model then asks for; the extension starts from the prompt the first
    # image was drawn with, which is that same prompt with the request already made
    engine = SenseNovaTextEngine(text_encoder=None, tokenizer=tokenizer)
    original = engine.prompt_ids("test")
    assert tokenizer.decode(original) == ref.build_generation_prompt("test")
    expanded = ref.expand_interleave_metadata({"text_input_ids": _ids(original)}, image_only=False)
    assert tokenizer.decode(expanded["text_input_ids"][0].tolist()) == ref.build_generation_prompt("test")[:-5]

    negative = engine.prompt_ids("")
    expanded_negative = ref.expand_interleave_metadata({"text_input_ids": _ids(negative)}, image_only=True)
    assert tokenizer.decode(expanded_negative["text_input_ids"][0].tolist()) == \
        ref.build_interleave_unconditional_prompt()

    requested, requested_negative = ref.request_image(expanded, expanded_negative, [c.IMAGE_START_ID])
    history = interleave.History.start(original)
    assert history.pending
    assert history.ids == requested["text_input_ids"][0].tolist()
    assert history.negative_ids() == requested_negative["text_input_ids"][0].tolist()
    # with no image yet the negative is the extension's ordinary empty negative prompt
    assert history.negative_ids() == negative == UNCONDITIONAL


# the empty negative prompt as the tokenizer gives it (build_unconditional_prompt)
UNCONDITIONAL = [c.IM_START_ID, c.USER_ID, c.NEWLINE_ID, c.IM_END_ID, c.NEWLINE_ID, c.IM_START_ID, c.ASSISTANT_ID,
                 c.NEWLINE_ID, c.IMAGE_START_ID]


def _comfy_rounds(prompt, references, pictures, critiques):
    """ComfyUI's loop: positive and negative histories after each image and the text that follows it."""
    positive = ref.expand_interleave_metadata({"text_input_ids": _ids(prompt), "reference_latents": references},
                                              image_only=False)
    negative = ref.expand_interleave_metadata({"text_input_ids": _ids(UNCONDITIONAL), "reference_latents": references},
                                              image_only=True)
    positive, negative = ref.request_image(positive, negative, [c.IMAGE_START_ID])
    for picture, critique in zip(pictures, critiques):
        tokens, image = ref.prepare_interleave_image(picture)
        positive = ref.append_interleave_image(positive, tokens, image)
        negative = ref.append_interleave_image(negative, tokens, image)
        positive, negative = ref.request_image(positive, negative, [*critique, c.IMAGE_START_ID])
    return positive, negative


@pytest.mark.parametrize("with_reference", [False, True])
def test_rounds_match_comfyui(with_reference):
    torch.manual_seed(0)
    reference = torch.rand(1, 64, 96, 3)  # ComfyUI's (B, H, W, C) in [0, 1]
    references = [reference] if with_reference else []
    grids = [c.reference_grid(64, 96)] if with_reference else []
    prompt = c.condition_input_ids(PROMPT, grids) if with_reference else list(PROMPT)
    pictures = [torch.rand(1, 3, 96, 64) * 2 - 1, torch.rand(1, 3, 100, 70) * 2 - 1]
    critiques = [[3001, 3002, 3003], [3004]]

    history = interleave.History.start(prompt, grids, ["reference"] * len(grids))
    for picture, critique in zip(pictures, critiques):
        history.append_image(picture, c.reference_grid(*picture.shape[-2:]))
        history.append_text(critique, c.IMAGE_START_ID)
    positive, negative = _comfy_rounds(PROMPT, references, pictures, critiques)

    assert history.ids == positive["text_input_ids"][0].tolist()
    assert history.negative_ids() == negative["text_input_ids"][0].tolist()
    assert history.critiques == critiques
    assert history.generated == len(pictures) and history.pending and not history.finished
    # every image block in the ids has its picture, in order (prefix_layout checks the counts)
    for ids in (history.ids, history.negative_ids()):
        c.prefix_layout(ids, history.grids)


def test_end_of_turn_finishes():
    history = interleave.History.start(PROMPT)
    with pytest.raises(ValueError):
        history.append_text([1], c.IM_END_ID)  # an image first
    history.append_image(torch.zeros(1, 3, 32, 32), (1, 1))
    with pytest.raises(ValueError):
        history.append_image(torch.zeros(1, 3, 32, 32), (1, 1))  # no request
    history.append_text([1, 2], c.IM_END_ID)
    assert history.finished and not history.pending
    assert history.ids[-3:] == [c.IMAGE_END_ID, 1, 2]
    assert history.negative_ids()[-1] == c.IMAGE_END_ID
    with pytest.raises(ValueError):
        interleave.History.start(PROMPT[:-1])


def _models(ref_module):
    from tests.test_model import _models as models

    return models(ref_module)


@torch.inference_mode()
def test_history_prefix_matches_comfyui(tiny):
    ours, _, theirs, _ = _models(tiny)
    torch.manual_seed(3)
    pictures = [c.normalize_reference(torch.rand(1, 3, 64, 96) * 2 - 1),
                c.normalize_reference(torch.rand(1, 3, 32, 64) * 2 - 1)]
    history = interleave.History.start(PROMPT)
    history.append_image(pictures[0], (2, 3))
    history.append_text([3001, 3002], c.IMAGE_START_ID)
    history.append_image(pictures[1], (1, 2))
    engine = SenseNovaTextEngine(text_encoder=ours, tokenizer=None)
    for ids in (history.ids, history.negative_ids()):
        packed = engine.encode_ids(ids, history.grids, history.pictures, "cpu", torch.float32)
        ids_t = torch.tensor([ids])
        thw = tiny.thw_indexes(ids_t, history.grids)
        k2, v2, t2 = theirs.preprocess_prefix(ids_t, history.pictures, thw, tiny.block_causal_mask(thw))
        keys, values, prefix_time = kvpack.unpack(packed[None], len(k2), k2[0].shape[1], k2[0].shape[-1])
        assert int(prefix_time[0]) == int(t2[0])
        for a, b in zip(keys + values, k2 + v2):
            assert torch.allclose(a, b, atol=2e-5, rtol=1e-4), (a - b).abs().max()


@torch.inference_mode()
def test_critique_is_greedy_up_to_a_stop(tiny):
    ours, _, _, _ = _models(tiny)
    picture = c.normalize_reference(torch.rand(1, 3, 32, 64) * 2 - 1)
    history = interleave.History.start(PROMPT)
    history.append_image(picture, (1, 2))
    engine = SenseNovaTextEngine(text_encoder=ours, tokenizer=None)
    tokens, stop = engine.critique(history, "cpu", torch.float32, max_tokens=4)
    # the same tokens by re-running the whole prefix at every step
    expected, sequence, expected_stop = [], list(history.ids), None
    for _ in range(4):
        ids, indexes, mask, _ = c.prefix_layout(sequence, history.grids)
        _, _, h = ours.prefix(ids, indexes, mask, history.pictures, "cpu", torch.float32,
                              selected=c.image_token_mask(ids))
        token = ours._next_token(h)
        if token in interleave.STOPS:
            expected_stop = token
            break
        expected.append(token)
        sequence.append(token)
    assert tokens == expected and stop == expected_stop


@torch.inference_mode()
def test_encode_keeps_the_positive_prefix(tiny, tokenizer):
    ours, _, _, _ = _models(tiny)
    engine = SenseNovaTextEngine(text_encoder=ours, tokenizer=tokenizer)
    picture = c.normalize_reference(torch.rand(1, 3, 64, 64) * 2 - 1)
    engine.encode("a red fox", [picture], False, "cpu", torch.float32)
    engine.encode("blurry", [picture], True, "cpu", torch.float32)
    assert list(engine.last_positive) == ["a red fox"]
    record = engine.last_positive["a red fox"]
    assert record.ids == engine.ids("a red fox", [(2, 2)], negative=False, thinking=False)
    assert record.grids == [(2, 2)] and len(record.references) == 1
    assert record.ids[-1] == c.IMAGE_START_ID
