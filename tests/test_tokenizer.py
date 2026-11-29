import os

import pytest

from forge_sensenova.native import conditioning as c
from forge_sensenova.native.text_engine import SenseNovaTextEngine

transformers = pytest.importorskip("transformers")

# model.CONFIG_DIR, without importing Forge's huggingface_guess
CONFIG_DIR = os.path.join(os.path.dirname(c.__file__), "huggingface", "sensenova-u1")


@pytest.fixture(scope="module")
def engine():
    # as Forge's loader builds it from the embedded model_index.json
    tokenizer = transformers.Qwen2Tokenizer.from_pretrained(os.path.join(CONFIG_DIR, "tokenizer"))
    return SenseNovaTextEngine(text_encoder=None, tokenizer=tokenizer)


def test_protocol_tokens(engine):
    tokenizer = engine.tokenizer
    for token, expected in (("<IMG_CONTEXT>", c.IMAGE_CONTEXT_ID), ("<img>", c.IMAGE_START_ID),
                            ("</img>", c.IMAGE_END_ID), ("<|im_start|>", c.IM_START_ID), ("<|im_end|>", c.IM_END_ID),
                            ("<think>", c.THINK_START_ID), ("</think>", c.THINK_END_ID)):
        assert tokenizer.convert_tokens_to_ids(token) == expected
    for text, expected in (("user", c.USER_ID), ("assistant", c.ASSISTANT_ID), ("\n", c.NEWLINE_ID),
                           ("\n\n", c.DOUBLE_NEWLINE_ID), ("Image", c.IMAGE_LABEL_ID), ("-", c.HYPHEN_ID),
                           ("0", c.DIGIT_ZERO_ID), (":", c.COLON_ID)):
        assert tokenizer.encode(text, add_special_tokens=False) == [expected]


def test_prompt_template(engine):
    ids = engine.prompt_ids("  A red fox  ")
    text = engine.tokenizer.decode(ids)
    assert text == "".join(c.prompt_parts("A red fox"))
    assert ids[0] == c.IM_START_ID and ids[-1] == c.IMAGE_START_ID
    # the references go right after "<|im_start|>user\n": the user's "\n" is its own token
    starts = [i for i, t in enumerate(ids) if t == c.IM_START_ID]
    assert ids[starts[1]:starts[1] + 3] == [c.IM_START_ID, c.USER_ID, c.NEWLINE_ID]
    # think mode opens the think block and stops there
    thinking = engine.prompt_ids("A red fox", thinking=True)
    assert thinking[-2:] == engine.tokenizer.encode("<think>\n", add_special_tokens=False)


def test_empty_prompt_is_upstreams_unconditional(engine):
    for text in ("", "   "):
        ids = engine.prompt_ids(text)
        assert engine.tokenizer.decode(ids) == c.UNCONDITIONAL_PROMPT
        assert ids[0] == c.IM_START_ID and ids[-1] == c.IMAGE_START_ID


def test_typed_markers_stay_text(engine):
    # the special image markers stay text (as in ComfyUI); <think> and </think> are added tokens without the special
    # flag, which split_special_tokens leaves alone, in ComfyUI too (upstream tokenizes the whole query unsplit)
    ids = engine.prompt_ids("a sign saying <img> and <IMG_CONTEXT>")
    body = ids[ids.index(c.USER_ID):]
    assert body.count(c.IMAGE_START_ID) == 1  # only the template's, at the end
    assert c.IMAGE_CONTEXT_ID not in ids


def test_negative_with_references_is_image_only(engine):
    ids = engine.ids("blurry", [(2, 2)], negative=True, thinking=False)
    assert ids == c.condition_input_ids([], [(2, 2)], image_only=True)
    positive = engine.ids("make it blue", [(2, 2)], negative=False, thinking=False)
    assert positive.count(c.IMAGE_CONTEXT_ID) == 4
