import torch

from forge_sensenova.native import conditioning as c
from tests.reference import comfy_sensenova as ref

# a templated prompt as the tokenizer makes it: [<|im_start|>, system..., <|im_end|>, \n, <|im_start|>, user, \n,
# text..., <|im_end|>, \n, <|im_start|>, assistant, \n, ..., <img>]
PROMPT = [c.IM_START_ID, 9125, 198, 1001, 1002, c.IM_END_ID, 198, c.IM_START_ID, c.USER_ID, 198, 2001, 2002, 2003,
          c.IM_END_ID, 198, c.IM_START_ID, c.ASSISTANT_ID, 198, c.THINK_START_ID, 271, c.THINK_END_ID, 271,
          c.IMAGE_START_ID]
GRIDS = [(2, 3), (1, 4)]


def test_condition_input_ids_match_comfyui():
    for grids in ([(2, 3)], GRIDS):
        ours = c.condition_input_ids(PROMPT, grids)
        theirs = ref.condition_input_ids(torch.tensor([PROMPT]), grids)[0].tolist()
        assert ours == theirs
        ours = c.condition_input_ids([], grids, image_only=True)
        theirs = ref.condition_input_ids(torch.tensor([PROMPT]), grids, image_only=True)[0].tolist()
        assert ours == theirs


def test_references_follow_the_user_turn():
    ids = c.condition_input_ids(PROMPT, GRIDS)
    start = PROMPT.index(c.USER_ID) + 2  # after "user", "\n"
    assert ids[:start] == PROMPT[:start]
    # "Image-1:" before each reference when there are several
    assert ids[start:start + 4] == [c.IMAGE_LABEL_ID, c.HYPHEN_ID, c.DIGIT_ZERO_ID + 1, c.COLON_ID]
    assert ids[start + 4] == c.IMAGE_START_ID
    assert ids[-len(PROMPT) + start:] == PROMPT[start:]


def test_indexes_and_mask_match_comfyui():
    ids = c.condition_input_ids(PROMPT, GRIDS)
    tensor = torch.tensor(ids)
    ours = c.thw_indexes(tensor, GRIDS)
    theirs = ref.thw_indexes(tensor[None], GRIDS)[0]
    assert torch.equal(ours, theirs)
    assert torch.equal(c.prefix_mask(ours[0], block=True), ref.block_causal_mask(theirs[None]))


def test_prefix_layout():
    ids, indexes, mask, prefix_time = c.prefix_layout(PROMPT, [])
    assert prefix_time == len(PROMPT)
    assert torch.equal(indexes[0], torch.arange(len(PROMPT)))
    assert torch.equal(mask[0, 0], torch.full((len(PROMPT),) * 2, float("-inf")).triu(1))

    expanded = c.condition_input_ids(PROMPT, GRIDS)
    ids, indexes, mask, prefix_time = c.prefix_layout(expanded, GRIDS)
    # ComfyUI: prefix_time = the largest time index + 1
    assert prefix_time == int(ref.thw_indexes(ids[None], GRIDS)[0, 0].max()) + 1
    # every image shares one time index and sees itself whole
    selected = c.image_token_mask(ids)
    times = indexes[0][selected]
    assert len(set(times.tolist())) == len(GRIDS)
    first = torch.nonzero(selected)[0, 0]
    assert mask[0, 0, first, first + 1] == 0


def test_extend_prefix_matches_comfyui_text_suffix():
    expanded = c.condition_input_ids(PROMPT, GRIDS)
    _, indexes, mask, prefix_time = c.prefix_layout(expanded, GRIDS)
    indexes2, mask2, time2 = c.extend_prefix(indexes, mask, prefix_time, 5)
    assert time2 == prefix_time + 5
    assert torch.equal(indexes2[0, -5:], torch.arange(prefix_time, prefix_time + 5))
    assert torch.equal(indexes2[1:, -5:], torch.zeros(2, 5, dtype=torch.long))
    assert torch.isinf(mask2[0, 0, -5, -4]) and mask2[0, 0, -4, 0] == 0


def test_grid_and_noise_scale():
    for h, w in ((1024, 1024), (2048, 1536), (1000, 777), (16, 16), (4096, 4096)):
        assert c.reference_grid(h, w) == ref.reference_grid(h, w, 32)
        assert c.resolution_noise_scale(h, w) == ref.resolution_noise_scale(h, w)
    assert c.resolution_noise_scale(1024, 1024) == 4.0


def test_reference_sizes():
    # upstream's automatic budget: 4 MP for one or two references, then 8 MP shared, at least 0.25 MP
    assert c.reference_pixels(1) == c.reference_pixels(2) == 2048 * 2048
    assert c.reference_pixels(4) == 2 * 2048 * 2048 // 4
    assert c.reference_pixels(100) == 512 * 512
    assert c.reference_pixels(3, megapixels=1.0) == 1024 * 1024
    image = torch.rand(1, 3, 600, 900) * 2 - 1
    fitted = c.fit_reference(image, 1024 * 1024)
    h, w = fitted.shape[-2:]
    assert h % 32 == 0 and w % 32 == 0 and abs(h * w - 1024 * 1024) < 1024 * 1024 * 0.1
    assert abs(w / h - 1.5) < 0.05


def test_normalized_reference_matches_comfyui():
    image = torch.rand(1, 3, 64, 96) * 2 - 1
    ours = c.normalize_reference(image)
    theirs = ref.preprocess_reference((image * 0.5 + 0.5).movedim(1, -1))
    assert torch.allclose(ours, theirs, atol=1e-6)
    # off the grid: ComfyUI's padding (circular to 32)
    image = torch.rand(1, 3, 50, 70) * 2 - 1
    ours = c.normalize_reference(image)
    theirs = ref._pad_to_merged_patch_size(ref.preprocess_reference((image * 0.5 + 0.5).movedim(1, -1)))
    assert torch.allclose(ours, theirs, atol=1e-6)
