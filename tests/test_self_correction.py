# The self-correction driver without Forge: a stand-in processing object, engine and modules.shared; drawing,
# Forge's conditioning structures and saving are replaced by recorders.

import sys
import types

import pytest
import torch

from forge_sensenova.native import conditioning as c
from forge_sensenova.native import self_correction as sc
from forge_sensenova.native import settings
from forge_sensenova.native.text_engine import Prefix
from tests.test_conditioning import PROMPT


class _TextEngine:
    def __init__(self):
        self.last_positive = {"a poster": Prefix(list(PROMPT), [], [])}

    def decode(self, tokens):
        return " ".join(str(t) for t in tokens)


class _Engine:
    is_sensenova = True

    def __init__(self, replies):
        self.text_engine_sensenova = _TextEngine()
        self.replies = list(replies)
        self.critiqued = []

    def sensenova_critique(self, history, max_tokens):
        self.critiqued.append((list(history.ids), len(history.pictures)))
        return self.replies.pop(0)

    def sensenova_encode_history(self, history):
        return torch.tensor([len(history.ids)]), torch.tensor([len(history.negative_ids())])


class _P:
    def __init__(self, engine, enable_hr=False):
        self.sd_model = engine
        self.enable_hr = enable_hr
        self.firstpass_image = None
        self.extra_generation_params = {}


@pytest.fixture
def driver(monkeypatch):
    state = types.SimpleNamespace(interrupted=False, skipped=False, textinfo="")
    modules = types.ModuleType("modules")
    shared = types.ModuleType("modules.shared")
    shared.state = state
    modules.shared = shared
    monkeypatch.setitem(sys.modules, "modules", modules)
    monkeypatch.setitem(sys.modules, "modules.shared", shared)
    monkeypatch.setattr(settings, "self_correction", lambda: True)
    monkeypatch.setattr(settings, "self_correction_rounds", lambda: 5)
    monkeypatch.setattr(settings, "self_correction_save", lambda: True)
    record = types.SimpleNamespace(draws=[], saves=[], originals=[])
    monkeypatch.setattr(sc, "_conds", lambda p, positive, negative: (positive, negative))

    def draw(p, cond, uncond, seed, subseed):
        record.draws.append((int(cond), int(uncond), seed, subseed))
        return torch.full((1, 3, 64, 96), 0.1 * len(record.draws))

    monkeypatch.setattr(sc, "_draw", draw)
    monkeypatch.setattr(sc, "_save", lambda p, picture, index, seed, prompt: record.saves.append((index, seed)))

    def original(p, cond, uncond, seeds, subseeds, strength, prompts):
        record.originals.append((p.enable_hr, list(prompts)))
        return torch.zeros((len(prompts), 3, 64, 96))

    record.original = original
    record.state = state
    return record


def _sample(driver, p, prompts=("a poster",)):
    wrapped = sc.wrap(driver.original)
    return wrapped(p, "c", "uc", [100] * len(prompts), [7] * len(prompts), 0.0, list(prompts))


def test_revises_until_the_end_of_turn(driver):
    engine = _Engine([([11, 12], c.IMAGE_START_ID), ([13], c.IM_END_ID)])
    p = _P(engine, enable_hr=True)
    samples = _sample(driver, p)
    # the first image is Forge's own (without hires fix), then one revision with seed + 1
    assert driver.originals == [(False, ["a poster"])] and p.enable_hr
    assert [d[2:] for d in driver.draws] == [(101, 8)]
    assert torch.allclose(samples, torch.full((1, 3, 64, 96), 0.1))
    # the model read the first image (2 x 3 tokens) and then the revision
    grid = c.reference_grid(64, 96)
    first = PROMPT + [c.IMAGE_CONTEXT_ID] * (grid[0] * grid[1]) + [c.IMAGE_END_ID]
    assert engine.critiqued[0] == (first, 1)
    assert engine.critiqued[1][0][:len(first) + 3] == first + [11, 12, c.IMAGE_START_ID]
    # the revised image was saved with its own seed; the final one is Forge's to save
    assert driver.saves == [(1, 100)]
    assert p.extra_generation_params[sc.ROUNDS_PARAM] == 2
    assert p.extra_generation_params[sc.CRITIQUE_PARAM] == "11 12 | 13"


def test_stops_at_the_most_images(driver, monkeypatch):
    monkeypatch.setattr(settings, "self_correction_rounds", lambda: 3)
    engine = _Engine([([1], c.IMAGE_START_ID)] * 5)
    p = _P(engine)
    _sample(driver, p)
    assert [d[2] for d in driver.draws] == [101, 102]
    assert len(engine.critiqued) == 2
    assert p.extra_generation_params[sc.ROUNDS_PARAM] == 3


def test_satisfied_at_once(driver):
    engine = _Engine([([], c.IM_END_ID)])
    p = _P(engine)
    samples = _sample(driver, p)
    assert driver.draws == [] and driver.saves == [] and torch.equal(samples, torch.zeros(1, 3, 64, 96))
    assert p.extra_generation_params[sc.ROUNDS_PARAM] == 1
    assert sc.CRITIQUE_PARAM not in p.extra_generation_params


def test_interrupt_keeps_the_last_image(driver):
    engine = _Engine([([1], c.IMAGE_START_ID)] * 5)
    driver.state.interrupted = True
    _sample(driver, _P(engine))
    assert engine.critiqued == [] and driver.draws == []


def test_batches_and_other_models_pass_through(driver, monkeypatch):
    engine = _Engine([])
    _sample(driver, _P(engine), prompts=("a", "b"))
    assert driver.originals == [(False, ["a", "b"])] and driver.draws == []
    monkeypatch.setattr(settings, "self_correction", lambda: False)
    p = _P(engine, enable_hr=True)
    _sample(driver, p)
    assert driver.originals[-1] == (True, ["a poster"])
    other = _P(engine)
    other.sd_model = types.SimpleNamespace()
    monkeypatch.setattr(settings, "self_correction", lambda: True)
    _sample(driver, other)
    assert engine.critiqued == []
