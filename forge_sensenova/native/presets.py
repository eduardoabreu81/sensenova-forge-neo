# SenseNova-U1.6 support for Forge Neo
# A "sensenova" UI preset, added at runtime: PresetArch gains a member and the preset's options are registered through
# Forge Neo's own presets.register, so they match every other preset (same mechanism as the MOSS-Image extension).
# Being in presets.SHIFT gives the preset Forge's Shift slider, which the engine applies (use_shift).

from enum import Enum

from modules_forge import presets

PRESET = "sensenova"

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


def register() -> None:
    arch = _add_enum_member(presets.PresetArch, PRESET)

    from modules import sd_schedulers

    presets.SAMPLERS[arch] = SAMPLER
    # without the SenseNova scheduler (it failed to register), Simple: the same shifted curve, on Forge's grid
    presets.SCHEDULERS[arch] = SCHEDULER if SCHEDULER in sd_schedulers.schedulers_map else FALLBACK_SCHEDULER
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
