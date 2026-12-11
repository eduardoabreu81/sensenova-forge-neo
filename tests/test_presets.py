# The sensenova UI preset in both preset systems of Forge Neo, without Forge: the registry (register_arch, from
# on_ui_settings) and the older per-architecture tables (PresetArch member + presets.register), with and without the
# SHIFT table.

import enum
import importlib
import sys
import types

import pytest

PRESETS = "forge_sensenova.native.presets"
SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


def registry(builtin=("sd", "klein")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


@pytest.fixture
def load(monkeypatch):
    """presets.py imported against stand-ins for modules_forge.presets and the modules it reads."""

    def load(presets_module, *scheduler_names, **others):
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module,
                 "modules.sd_schedulers": module("modules.sd_schedulers",
                                                 schedulers_map={n: object() for n in scheduler_names}),
                 **others}
        for name, stub in stubs.items():
            monkeypatch.setitem(sys.modules, name, stub)
        monkeypatch.delitem(sys.modules, PRESETS, raising=False)
        return importlib.import_module(PRESETS)

    yield load
    sys.modules.pop(PRESETS, None)


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


def test_registers_at_ui_settings(load):
    presets_module, registered = registry()
    script_callbacks, added = callbacks()
    presets = load(presets_module, "SenseNova", **{"modules.script_callbacks": script_callbacks})
    assert presets.uses_registry()
    presets.register()  # the tables' path does nothing here
    assert registered == {}
    presets.hook()
    assert len(added) == 1
    added[0]()
    added[0]()  # a second UI build in the same run: already there, no error
    preset = registered["sensenova"]
    assert (preset["name"], preset["arch"]) == ("SenseNova-U1.6", "sensenova")
    assert preset["shift"] is True  # the Shift slider shows
    t2i = preset["t2i"]
    assert (t2i["sampler"], t2i["scheduler"], t2i["step"], t2i["cfg"], t2i["shift"]) == ("Euler", "SenseNova", 50, 4.0,
                                                                                         3.0)
    assert preset["hr"]["sampler"] == "Use same sampler"
    for part in ("t2i", "hr", "i2i"):
        assert set(preset[part]) <= SAMPLING
        assert (preset[part]["width"], preset[part]["height"]) == (0, 0)
        assert preset[part]["shift"] == 3.0


def test_falls_back_to_simple(load):
    presets_module, registered = registry()
    script_callbacks, added = callbacks()
    presets = load(presets_module, **{"modules.script_callbacks": script_callbacks})
    presets.hook()
    added[0]()
    assert registered["sensenova"]["t2i"]["scheduler"] == "Simple"


def test_leaves_a_built_in_sensenova_alone(load):
    presets_module, registered = registry(builtin=("sd", "sensenova"))
    script_callbacks, added = callbacks()
    presets = load(presets_module, "SenseNova", **{"modules.script_callbacks": script_callbacks})
    presets.hook()
    added[0]()
    assert registered == {}


@pytest.mark.parametrize("with_shift", [True, False])
def test_tables_add_member_and_options(load, with_shift):
    PresetArch = enum.Enum("PresetArch", {"sd": 1, "klein": 2})
    tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG")}
    if with_shift:
        tables["SHIFT"] = {}

    def register(templates):
        for arch in PresetArch:
            templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
            templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

    added = {}
    opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
    presets = load(module("modules_forge.presets", PresetArch=PresetArch, register=register, **tables), "SenseNova",
                   **{"modules.shared": module("modules.shared", opts=opts)})
    assert not presets.uses_registry()
    presets.hook()  # nothing to hook without the registry
    presets.register()
    assert "sensenova" in PresetArch.__members__
    arch = PresetArch["sensenova"]
    assert tables["SCHEDULERS"][arch] == "SenseNova"
    if with_shift:
        assert tables["SHIFT"][arch] == 3.0
    assert sorted(added) == ["forge_checkpoint_sensenova", "sensenova_t2i_step"]
    assert added["sensenova_t2i_step"].default == 50
