# The engine's set_shift on both Forge Neo calling conventions, without Forge: a newer Forge Neo's
# set_shift(shift, width, height), which returns the shift applied for the infotext (Shift / Hires Shift), and an older
# one's set_shift(shift, *args, **kwargs), called by keyword, which returns nothing. A Shift of 0 or below (a preset
# without the slider) is upstream's 3.

import importlib
import sys
import types

import pytest

ENGINE = "forge_sensenova.native.engine"


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


class NewBase:
    """A newer Forge Neo's ForgeDiffusionEngine.set_shift: the size is required, the shift applied is returned."""

    def set_shift(self, shift, width, height):
        if not self.use_shift:
            return None
        self.applied = shift
        return shift


class CurrentBase:
    """Forge Neo's ForgeDiffusionEngine.set_shift since 2026-12-13 (8ab99171): the shift alone."""

    def set_shift(self, shift):
        if not self.use_shift:
            return None
        self.applied = shift
        return shift


class OldBase:
    """An older Forge Neo's ForgeDiffusionEngine.set_shift: anything after the shift is ignored, nothing returned."""

    def set_shift(self, shift, *args, **kwargs):
        if not self.use_shift:
            return
        self.applied = shift


@pytest.fixture
def engine(monkeypatch):
    """A SenseNova engine on the given base class, imported against stand-ins for the Forge modules it reads."""

    def load(base):
        stubs = {
            "backend": module("backend"),
            "backend.memory_management": module("backend.memory_management"),
            "backend.args": module("backend.args", dynamic_args=types.SimpleNamespace()),
            "backend.diffusion_engine": module("backend.diffusion_engine"),
            "backend.diffusion_engine.base": module("backend.diffusion_engine.base", ForgeDiffusionEngine=base,
                                                    ForgeObjects=object),
            "backend.patcher": module("backend.patcher"),
            "backend.patcher.clip": module("backend.patcher.clip", CLIP=object),
            "backend.patcher.unet": module("backend.patcher.unet", UnetPatcher=object),
            "huggingface_guess": module("huggingface_guess"),
            "huggingface_guess.latent": module("huggingface_guess.latent", LatentFormat=object),
            "huggingface_guess.model_list": module("huggingface_guess.model_list", BASE=object,
                                                   ModelType=types.SimpleNamespace(FLOW="FLOW")),
        }
        for name, stub in stubs.items():
            monkeypatch.setitem(sys.modules, name, stub)
        for name in [n for n in sys.modules if n.startswith("forge_sensenova.native.")]:
            monkeypatch.delitem(sys.modules, name)
        engine_module = importlib.import_module(ENGINE)
        result = engine_module.SenseNovaEngine.__new__(engine_module.SenseNovaEngine)
        result.use_shift = True
        return result

    yield load
    for name in [n for n in sys.modules if n.startswith("forge_sensenova.native.")]:
        sys.modules.pop(name, None)


def test_new_forge_positional_size_returns_the_shift_applied(engine):
    model = engine(NewBase)
    assert model.set_shift(5.0, 2048, 2048) == 5.0 and model.applied == 5.0
    # by keyword, as processing.py calls it
    assert model.set_shift(shift=4.5, width=1024, height=1024) == 4.5 and model.applied == 4.5


def test_new_forge_no_shift_is_upstreams(engine):
    model = engine(NewBase)
    for shift in (0, -1.0, None):
        assert model.set_shift(shift, 1024, 1024) == 3.0 and model.applied == 3.0


def test_new_forge_without_use_shift_returns_none(engine):
    model = engine(NewBase)
    model.use_shift = False
    assert model.set_shift(5.0, 1024, 1024) is None


def test_current_forge_passes_the_shift_alone(engine):
    model = engine(CurrentBase)
    assert model.set_shift(shift=5.0) == 5.0 and model.applied == 5.0
    assert model.set_shift(shift=0) == 3.0 and model.applied == 3.0
    model.use_shift = False
    assert model.set_shift(shift=5.0) is None


def test_old_forge_keyword_size_applies_the_slider(engine):
    model = engine(OldBase)
    # an older Forge Neo's processing.py calls it by keyword, and ignores what it returns
    assert model.set_shift(shift=5.0, width=1024, height=1024) == 5.0 and model.applied == 5.0
    model.set_shift(shift=0, width=1024, height=1024)
    assert model.applied == 3.0
    # without the size, as an older caller may
    model.set_shift(4.0)
    assert model.applied == 4.0
