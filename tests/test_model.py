import torch

from forge_sensenova.native import conditioning as c
from forge_sensenova.native import kvpack
from tests.test_conditioning import GRIDS, PROMPT

ATOL = 2e-5


def _models(ref):
    from forge_sensenova.native.text_model import SenseNovaUnderstanding
    from forge_sensenova.native.transformer import SenseNovaGeneration

    torch.manual_seed(0)
    understanding, generation = SenseNovaUnderstanding().eval(), SenseNovaGeneration().eval()
    # norms start at 1: give them some spread so a mixed-up norm shows
    for module in (understanding, generation):
        for name, p in module.named_parameters():
            if "norm" in name:
                p.data.uniform_(0.5, 1.5)
    their_text, their_dit = ref.SenseNovaTextModel().eval(), ref.SenseNovaU15().eval()
    their_text.load_state_dict(understanding.state_dict())
    their_dit.load_state_dict(generation.state_dict())
    return understanding, generation, their_text, their_dit


def _references():
    torch.manual_seed(1)
    pictures = [torch.rand(1, 3, 64, 96) * 2 - 1, torch.rand(1, 3, 32, 128) * 2 - 1]
    return [c.normalize_reference(p) for p in pictures]


def _close(a, b):
    assert a.shape == b.shape
    assert torch.allclose(a, b, atol=ATOL, rtol=1e-4), (a - b).abs().max()


@torch.inference_mode()
def test_text_prefix_matches_comfyui(tiny):
    ours, _, theirs, _ = _models(tiny)
    ids, indexes, mask, prefix_time = c.prefix_layout(PROMPT, [])
    keys, values, _ = ours.prefix(ids, indexes, mask, [], "cpu", torch.float32)
    k2, v2, t2 = theirs.preprocess_prefix(ids[None])
    assert prefix_time == int(t2[0])
    for a, b in zip(keys + values, k2 + v2):
        _close(a, b)


@torch.inference_mode()
def test_reference_prefix_matches_comfyui(tiny):
    ours, _, theirs, _ = _models(tiny)
    references = _references()
    expanded = c.condition_input_ids(PROMPT, GRIDS)
    ids, indexes, mask, prefix_time = c.prefix_layout(expanded, GRIDS)
    keys, values, _ = ours.prefix(ids, indexes, mask, references, "cpu", torch.float32)
    k2, v2, t2 = theirs.preprocess_prefix(ids[None], references, tiny.thw_indexes(ids[None], GRIDS),
                                          tiny.block_causal_mask(tiny.thw_indexes(ids[None], GRIDS)))
    assert prefix_time == int(t2[0])
    for a, b in zip(keys + values, k2 + v2):
        _close(a, b)


@torch.inference_mode()
def test_think_suffix_matches_comfyui(tiny):
    ours, _, theirs, _ = _models(tiny)
    references = _references()
    expanded = c.condition_input_ids(PROMPT, GRIDS)
    ids, indexes, mask, prefix_time = c.prefix_layout(expanded, GRIDS)
    suffix = [1500, 1501, c.THINK_END_ID, *c.THINK_SUFFIX_IDS]
    indexes2, mask2, time2 = c.extend_prefix(indexes, mask, prefix_time, len(suffix))
    ids2 = torch.cat((ids, torch.tensor(suffix)))
    selected = torch.cat((c.image_token_mask(ids), torch.zeros(len(suffix), dtype=torch.bool)))
    keys, values, _ = ours.prefix(ids2, indexes2, mask2, references, "cpu", torch.float32, selected=selected)
    thw = tiny.thw_indexes(ids[None], GRIDS)
    k2, v2, t2 = theirs.preprocess_prefix(ids[None], references, thw, tiny.block_causal_mask(thw),
                                          text_suffix=torch.tensor([suffix]))
    assert time2 == int(t2[0])
    for a, b in zip(keys + values, k2 + v2):
        _close(a, b)


@torch.inference_mode()
def test_generation_matches_comfyui(tiny):
    ours, generation, _theirs, their_dit = _models(tiny)
    references = _references()
    expanded = c.condition_input_ids(PROMPT, GRIDS)
    ids, indexes, mask, prefix_time = c.prefix_layout(expanded, GRIDS)
    keys, values, _ = ours.prefix(ids, indexes, mask, references, "cpu", torch.float32)
    # Forge: one packed conditioning per sample, the batch of two at different sigmas, a size off the 32 px grid
    context = torch.stack([kvpack.pack(keys, values, prefix_time)] * 2)
    torch.manual_seed(2)
    x = torch.randn(2, 3, 72, 100)
    sigma = torch.tensor([0.83, 0.01])  # the second below t_eps
    velocity = generation(x, sigma, context=context)
    k2 = [k.expand(2, -1, -1, -1) for k in keys]
    v2 = [v.expand(2, -1, -1, -1) for v in values]
    expected = their_dit(x, 1.0 - sigma, k2, v2, torch.tensor([prefix_time] * 2), t_eps=0.02)
    _close(velocity, expected)
    # Forge's flow denoised = x - sigma * v is the predicted clean image
    assert velocity.shape == x.shape


@torch.inference_mode()
def test_think_decoding_is_greedy(tiny):
    ours, _, _, _ = _models(tiny)
    ids, indexes, mask, prefix_time = c.prefix_layout(PROMPT, [])
    keys, values, hidden = ours.prefix(ids, indexes, mask, [], "cpu", torch.float32)
    tokens = ours.think(keys, values, hidden, prefix_time, "cpu", torch.float32, max_tokens=5)
    # the same tokens by re-running the whole prefix at every step
    expected, sequence = [], list(PROMPT)
    for _ in range(5):
        ids2, indexes2, mask2, _ = c.prefix_layout(sequence, [])
        _, _, h = ours.prefix(ids2, indexes2, mask2, [], "cpu", torch.float32)
        token = ours._next_token(h)
        expected.append(token)
        if token in (c.THINK_END_ID, c.IM_END_ID):
            break
        sequence.append(token)
    assert tokens == [t for t in expected if t != c.IM_END_ID]
