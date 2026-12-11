# SenseNova-U1.6 support for Forge Neo
# A "sensenova" UI preset, added at runtime, in whichever preset system the installed Forge Neo has:
#   - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
#     with register_arch from on_ui_settings, since Forge clears them before every UI build. The preset then shows in
#     the Presets Editor, where the user can change it (user.json keeps the changes). Its "shift" shows Forge's Shift
#     slider, which the engine applies (use_shift);
#   - before it: PresetArch gains a member and the preset's options are registered through Forge Neo's own
#     presets.register, so they match every other preset (same mechanism as the MOSS-Image extension). Being in
#     presets.SHIFT gives the preset the Shift slider.

from enum import Enum

from modules_forge import presets

PRESET = "sensenova"
NAME = "SenseNova-U1.6"  # the preset's name in the registry: the UI Preset dropdown shows it

# upstream's sampling (examples/t2i and examples/editing): flow Euler, 50 steps, CFG 4, timestep shift 3
SAMPLER = "Euler"
SCHEDULER = "SenseNova"
FALLBACK_SCHEDULER = "Simple"
STEPS = 50
CFG = 4.0
SHIFT = 3.0


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str) -> bool:
    return key.startswith(f"{PRESET}_") or key.endswith(f"_{PRESET}")


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(presets, "register_arch")


def _scheduler() -> str:
    from modules import sd_schedulers

    # without the SenseNova scheduler (it failed to register), Simple: the same shifted curve, on Forge's grid
    return SCHEDULER if SCHEDULER in sd_schedulers.schedulers_map else FALLBACK_SCHEDULER


def preset() -> dict:
    """The preset for register_arch: the same values in txt2img, Hires. fix and img2img; a size of 0 keeps the one on
    screen, as in Forge's own presets. The top-level "shift" shows the Shift slider, the inner ones are its value."""
    first = {"sampler": SAMPLER, "scheduler": _scheduler(), "step": STEPS, "cfg": CFG, "width": 0, "height": 0,
             "batch_size": 1, "shift": SHIFT}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": STEPS, "cfg": CFG,
             "width": 0, "height": 0, "shift": SHIFT}
    return {"name": NAME, "arch": PRESET, "t2i": first, "hr": hires, "i2i": dict(first), "shift": True}


def _register_arch() -> None:
    try:
        if PRESET not in presets.PresetArch.choices():  # already there: Forge's own, or registered this UI build
            presets.register_arch(PRESET, preset())
    except Exception as e:
        # the model still works: Euler, SenseNova, 50 steps, CFG 4 by hand
        print(f"[SenseNova] could not add the {NAME} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register the preset at every UI build. scripts/sensenova.py calls this on every load
    of the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    arch = _add_enum_member(presets.PresetArch, PRESET)

    presets.SAMPLERS[arch] = SAMPLER
    presets.SCHEDULERS[arch] = _scheduler()
    presets.STEPS[arch] = STEPS
    presets.CFG[arch] = CFG
    if hasattr(presets, "SHIFT"):
        presets.SHIFT[arch] = SHIFT

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if _is_preset_option(key) and key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)
