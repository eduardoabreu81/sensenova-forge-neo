# SenseNova-U1.6 support — reForge (Panchovix)
# reForge loads and samples SenseNova itself, on ComfyUI's code (comfy/ldm/sensenova and its text encoder): text to
# image, with LoRAs. Its prompt encoding already runs the understanding tower, and ComfyUI's tokenizer already takes
# reference pictures and a thinking turn; what lacks is a place in reForge that hands them over. This module adds:
#   - editing: a recipe (sensenova_edit) that puts reForge's "Reference images" in the prompt, each at upstream's size,
#     with upstream's image-only query as the negative pass (ComfyUI's SenseNova Conditioning node, task "image");
#   - think mode (the node's task "image thinking"), with or without reference pictures;
#   - the "SenseNova" schedule type, upstream's exact grid, and upstream's settings as the family's defaults;
#   - upstream's CFG normalization (native/cfg_norm.py);
#   - an edit's starting noise shuffled (native/sampling.py), so that the seed that made a picture can edit it.
# Think mode, the reference size and the CFG normalization are options under Settings > SenseNova, as on Forge Neo.
# Self-correction is Forge Neo only. All in memory, before any model loads; no reForge file is edited.

import sys
import types

import torch

from .native import cfg_norm, conditioning, settings
from .native.sampling import ALIASES, LABEL, NAME, SHIFT, decorrelate, pictures_key, schedule

TAG = "[SenseNova]"
SCRIPT_TITLE = "SenseNova"  # the title of the extension's script, as reForge lists it
FAMILY = "SenseNovaU15"
RECIPE = "sensenova_edit"
RECIPE_MODULE = "sensenova_extension"  # a module of the extension's own under modules_forge.comfy_recipes
FUNCTION = "text_encode_sensenova_edit"
DEFAULTS = {"steps": 50, "cfg": 4.0, "sampler": "euler", "scheduler": NAME}  # upstream's, as the sensenova preset
OPTIONS = (settings.REFERENCE_SIZE, settings.THINK, settings.THINK_TOKENS, settings.CFG_NORM)  # what reForge shows

# the running generation, whether the negative prompt is being encoded, and what think mode wrote in it: (text,
# number of references) -> token ids, so that a batch or the hires pass does not think again; the key of the edit's
# reference pictures while it samples
_generation = {"p": None, "negative": False, "thoughts": {}, "edit_key": 0}


def available() -> bool:
    """True on reForge: its family hints and ComfyUI's SenseNova text encoder import."""
    try:
        import comfy.text_encoders.sensenova  # noqa: F401
        import modules_forge.comfy_recipes  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        from modules_forge import family_hints, prompt_route

        if not isinstance(getattr(family_hints, "RECIPES", None), dict) or FAMILY not in (getattr(family_hints, "HINTS", None) or {}):
            problems.append(f"reForge has no {FAMILY} family")
        for name in ("encode", "encode_prompt"):
            if not hasattr(prompt_route, name):
                problems.append(f"modules_forge.prompt_route has no {name}")
        import comfy.ldm.sensenova.conditioning as comfy_conditioning
        import comfy.samplers

        if not hasattr(comfy_conditioning, "prepare_prefix_inputs"):
            problems.append("comfy.ldm.sensenova.conditioning has no prepare_prefix_inputs")
        if not isinstance(getattr(comfy.samplers, "SCHEDULER_HANDLERS", None), dict) or not hasattr(comfy.samplers, "SchedulerHandler"):
            problems.append("comfy.samplers has no SCHEDULER_HANDLERS / SchedulerHandler")
        from modules import sd_schedulers

        if not hasattr(sd_schedulers, "Scheduler") or not isinstance(getattr(sd_schedulers, "schedulers_map", None), dict):
            problems.append("modules.sd_schedulers has no Scheduler / schedulers_map")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def is_sensenova(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY


def start(p) -> None:
    """A generation begins (the script's process)."""
    _generation.update(p=p if is_sensenova(p) else None, negative=False, thoughts={}, edit_key=0)


def finish() -> None:
    _generation.update(p=None, negative=False, thoughts={}, edit_key=0)


# --- the prompt ------------------------------------------------------------------------------------------------------

def fit_reference(image: torch.Tensor, pixels: int) -> torch.Tensor:
    """A (1, H, W, C) picture in [0, 1] at upstream's size for a reference, sides on the 32 px grid."""
    picture = image[..., :3].movedim(-1, 1).float() * 2.0 - 1.0
    return (conditioning.fit_reference(picture, pixels) * 0.5 + 0.5).clamp(0.0, 1.0).movedim(1, -1)


def _note(key: str, value) -> None:
    p = _generation["p"]
    if p is not None:
        p.extra_generation_params[key] = value


def think(clip, tokens: dict, text: str, references: int, most: int) -> dict:
    """The thinking turn written out (greedily, up to </think> or `most` tokens), as the tokens of the prompt to encode."""
    ids = torch.tensor([[int(t[0]) for t in batch] for batch in tokens["sensenova_u15"]], dtype=torch.long)
    base = {k: v for k, v in tokens.items() if k != "sensenova_u15"}
    key = (text, references)
    written = _generation["thoughts"].get(key)
    if written is None:
        stops = (conditioning.THINK_END_ID,)
        written = list(clip.generate({**base, "text_input_ids": ids, "stop_token_ids": stops}, do_sample=False, max_length=most))
        if written and written[-1] == conditioning.IM_END_ID:
            written.pop()
        _generation["thoughts"][key] = written
        thought = clip.decode([t for t in written if t != conditioning.THINK_END_ID], skip_special_tokens=True).strip()
        print(f"\n{TAG} thinking:\n{thought}\n", flush=True)
        _note("SenseNova thinking", thought)
    suffix = ids.new_tensor([*written, *conditioning.THINK_SUFFIX_IDS]).unsqueeze(0)
    return {**base, "text_input_ids": torch.cat((ids, suffix), dim=1), "sensenova_thinking_start": ids.shape[1]}


def encode(clip, text: str, pictures: list, negative: bool):
    """A prompt with its reference pictures ((1, H, W, C) in [0, 1]) -> ComfyUI's conditioning, the understanding
    tower's keys and values. With pictures the negative is upstream's image-only query: its text is not used."""
    text = text.strip()  # the spaces a removed LoRA tag leaves behind do not change the prompt
    budget = conditioning.reference_pixels(len(pictures), settings.reference_megapixels()) if pictures else 0
    pictures = [fit_reference(x, budget) for x in pictures]
    if negative and pictures:
        return clip.encode_from_tokens_scheduled({**clip.tokenize("", images=pictures), "image_only": True})
    most = 0 if negative else settings.think_tokens()
    tokens = clip.tokenize(text, images=pictures, thinking=most > 0)
    if most:
        tokens = think(clip, tokens, text, len(pictures), most)
    if pictures:
        _note("SenseNova references", len(pictures))
    return clip.encode_from_tokens_scheduled(tokens)


def text_encode_sensenova_edit(clip, prompt, vae=None, image1=None, image2=None, image3=None, image4=None, image5=None,
                               image6=None, image7=None, image8=None, image9=None, image10=None):
    """The sensenova_edit recipe: reForge calls it for the positive prompt and then the negative one."""
    pictures = [x for x in (image1, image2, image3, image4, image5, image6, image7, image8, image9, image10) if x is not None]
    return encode(clip, prompt, pictures, _generation["negative"])


def _encode(original):
    """reForge's plain encoding (no reference pictures), with think mode for SenseNova."""

    def wrapper(clip, route, prompt):
        if _generation["p"] is None:
            return original(clip, route, prompt)
        from modules_forge import forge_memory

        with forge_memory.match_inference_mode(clip):
            return encode(clip, prompt, [], _generation["negative"])

    wrapper._sensenova_original = original
    return wrapper


def _encode_prompt(original):
    def wrapper(*args, **kwargs):
        _generation["negative"] = False
        try:
            return original(*args, **kwargs)
        finally:
            _generation["negative"] = True  # native_pipeline.conds encodes the negative right after the positive

    wrapper._sensenova_original = original
    return wrapper


def hook_prompts() -> None:
    from modules_forge import prompt_route

    for name, wrap in (("encode", _encode), ("encode_prompt", _encode_prompt)):
        current = getattr(prompt_route, name)
        if getattr(current, "_sensenova_original", None) is None:
            setattr(prompt_route, name, wrap(current))


# --- sampling --------------------------------------------------------------------------------------------------------

def _sensenova_sigmas(model_sampling, steps):
    """ComfyUI's scheduler call (model_sampling, steps)."""
    return schedule(int(steps), float(getattr(model_sampling, "shift", None) or SHIFT))


def _sensenova_sigmas_a1111(n, sigma_min=None, sigma_max=None, inner_model=None, device="cpu", **kwargs):
    return schedule(int(n)).to(device)


def register_scheduler() -> None:
    """SenseNova in the Schedule type list (reForge's own list) and in ComfyUI's table, which reForge's native sampling
    reads."""
    import comfy.samplers
    from modules import sd_schedulers, shared

    comfy.samplers.SCHEDULER_HANDLERS[NAME] = comfy.samplers.SchedulerHandler(_sensenova_sigmas)
    if NAME not in comfy.samplers.SCHEDULER_NAMES:
        comfy.samplers.SCHEDULER_NAMES.append(NAME)
    if LABEL in sd_schedulers.schedulers_map:
        return  # a UI reload imports the script again
    entry = sd_schedulers.Scheduler(NAME, LABEL, _sensenova_sigmas_a1111, aliases=list(ALIASES))
    every = getattr(sd_schedulers, "all_schedulers", None)
    if isinstance(every, list) and entry not in every:
        every.append(entry)
    hidden = getattr(getattr(shared, "opts", None), "hide_schedulers", None) or []
    if entry.label not in hidden and entry not in sd_schedulers.schedulers:
        sd_schedulers.schedulers.append(entry)
    sd_schedulers.schedulers_map.update({entry.name: entry, entry.label: entry, **{alias: entry for alias in entry.aliases}})


def _prepare_noise(original):
    def prepare_noise(latent_image, seed, *args, **kwargs):
        return decorrelate(original(latent_image, seed, *args, **kwargs), _generation["edit_key"])

    prepare_noise._sensenova_original = original
    return prepare_noise


def hook_noise() -> None:
    """Every noise reForge samples from comes from comfy.sample.prepare_noise; it is only changed during an edit."""
    import comfy.sample

    if getattr(comfy.sample.prepare_noise, "_sensenova_original", None) is None:
        comfy.sample.prepare_noise = _prepare_noise(comfy.sample.prepare_noise)


def before_sampling(p) -> None:
    pictures = [x for x in getattr(p, "_reference_pixels", None) or () if isinstance(x, torch.Tensor)]
    _generation["edit_key"] = pictures_key(pictures)
    normalize_cfg(p)


def normalize_cfg(p) -> None:
    """Before sampling: upstream's CFG normalization on a clone of the unet, when it is chosen in Settings."""
    mode = settings.cfg_norm()
    if mode == "none" or float(getattr(p, "cfg_scale", 1.0)) <= 1.0:
        return
    unet = p.sd_model.forge_objects.unet.clone()
    unet.set_model_sampler_post_cfg_function(cfg_norm.post_cfg(lambda: mode))
    p.sd_model.forge_objects.unet = unet
    p.extra_generation_params["SenseNova CFG normalization"] = mode


# --- registration ----------------------------------------------------------------------------------------------------

def mark_verified() -> None:
    """The extension's script in reForge's list of verified third-party scripts, for every family: it acts on SenseNova
    only, so reForge's "not verified with third-party scripts" notice need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    mark_verified()
    register_scheduler()
    hook_prompts()
    hook_noise()
    from modules import script_callbacks

    script_callbacks.on_ui_settings(lambda: settings.register(OPTIONS))
    from modules_forge import comfy_recipes, family_hints

    name = f"{comfy_recipes.__name__}.{RECIPE_MODULE}"
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name, "SenseNova editing recipe of the sensenova-forge-neo extension")
        sys.modules[name] = module
        setattr(comfy_recipes, RECIPE_MODULE, module)
    setattr(module, FUNCTION, text_encode_sensenova_edit)
    family_hints.RECIPES.setdefault(RECIPE, {"function": f"{RECIPE_MODULE}.{FUNCTION}", "applies_to": "encode"})
    hints = family_hints.HINTS[FAMILY]
    recipes = tuple(hints.get("recipes") or ())
    if RECIPE in recipes:
        return  # a UI reload imports the script again
    hints["recipes"] = recipes + (RECIPE,)
    defaults = hints.setdefault("defaults", {})
    defaults.setdefault("recipes", {}).setdefault(RECIPE, {})
    for key, value in DEFAULTS.items():
        defaults.setdefault(key, value)
    print(f"{TAG} reForge: editing with reference pictures (the Reference images field), think mode, the SenseNova schedule "
          "type and CFG normalization")
