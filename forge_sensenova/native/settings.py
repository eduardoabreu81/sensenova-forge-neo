# SenseNova-U1.6 support for Forge Neo
# The extension's options, on a page of their own: Settings > Stable Diffusion > SenseNova (as the MOSS-Image and
# Qwen-Image 2.1 extensions do). Reading an option outside Forge Neo (CPU tests), or before it exists, gives its
# default. Changing any of them may change the conditioning, so Forge's prompt cache is cleared.

SECTION = ("sensenova", "SenseNova")
CATEGORY = "sd"

REFERENCE_INPUT = "sensenova_img2img_reference"
REFERENCE_INPUT_LABEL = "[SenseNova] Use the img2img picture as a reference image (editing)"
REFERENCE_INPUT_INFO = ("the img2img picture goes in the prompt as the edit's reference, before ImageStitch's images; "
                        "use Denoising strength 1 for a plain edit, as upstream's; off = ordinary img2img")

REFERENCE_SIZE = "sensenova_reference_megapixels"
REFERENCE_SIZE_LABEL = "[SenseNova] Size of each reference image (megapixels)"
REFERENCE_SIZE_INFO = ("0 = upstream's: about 4 MP each for one or two images, 8 MP shared by more (at least "
                       "0.25 MP); smaller is faster and lighter")

THINK = "sensenova_think"
THINK_LABEL = "[SenseNova] Think mode"
THINK_INFO = ("the model first reasons about the prompt in text (shown in the console and the image info), then "
              "draws; slower, helps prompts that need reasoning")

THINK_TOKENS = "sensenova_think_tokens"
THINK_TOKENS_LABEL = "[SenseNova] Think mode: most tokens of reasoning"
THINK_TOKENS_INFO = "upstream's default is 1024"

SELF_CORRECTION = "sensenova_self_correction"
SELF_CORRECTION_LABEL = "[SenseNova] Self-correction (txt2img)"
SELF_CORRECTION_INFO = ("U1.6 looks at its image, writes a critique (in the image info) and draws a revision, until "
                        "it is satisfied; made for text-heavy images (posters, infographics); batch size 1, no hires "
                        "fix")

SELF_CORRECTION_ROUNDS = "sensenova_self_correction_rounds"
SELF_CORRECTION_ROUNDS_LABEL = "[SenseNova] Self-correction: most images per generation"
SELF_CORRECTION_ROUNDS_INFO = "the first image and its revisions; ComfyUI's template loops 5 times"

SELF_CORRECTION_SAVE = "sensenova_self_correction_save_rounds"
SELF_CORRECTION_SAVE_LABEL = "[SenseNova] Self-correction: also save the images it revised"
SELF_CORRECTION_SAVE_INFO = "saved beside the final image with -sc1, -sc2, ... in the file name"

CFG_NORM = "sensenova_cfg_norm"
CFG_NORM_LABEL = "[SenseNova] CFG normalization"
CFG_NORM_INFO = ("upstream's cfg_norm: none (upstream's default), global (one scale per picture) or channel (per 32 px "
                 "token); keeps CFG from overcooking contrast and detail, e.g. in edits smaller than their references")

DEFAULTS = {CFG_NORM: "none", REFERENCE_INPUT: True, REFERENCE_SIZE: 0.0, THINK: False, THINK_TOKENS: 1024, SELF_CORRECTION: False,
            SELF_CORRECTION_ROUNDS: 5, SELF_CORRECTION_SAVE: True}


def get(name: str):
    try:
        from modules.shared import opts

        return getattr(opts, name, DEFAULTS[name])
    except Exception:
        return DEFAULTS[name]


def cfg_norm() -> str:
    value = str(get(CFG_NORM))
    return value if value in ("none", "global", "channel") else "none"


def reference_input() -> bool:
    return bool(get(REFERENCE_INPUT))


def reference_megapixels() -> float:
    try:
        return max(0.0, float(get(REFERENCE_SIZE)))
    except (TypeError, ValueError):
        return 0.0


def think_tokens() -> int:
    """How many tokens think mode may write, 0 when it is off."""
    if not bool(get(THINK)):
        return 0
    try:
        return max(1, int(get(THINK_TOKENS)))
    except (TypeError, ValueError):
        return DEFAULTS[THINK_TOKENS]


def self_correction() -> bool:
    return bool(get(SELF_CORRECTION))


def self_correction_rounds() -> int:
    """How many images one generation may draw with self-correction on (the first one and its revisions)."""
    try:
        return max(1, int(get(SELF_CORRECTION_ROUNDS)))
    except (TypeError, ValueError):
        return DEFAULTS[SELF_CORRECTION_ROUNDS]


def self_correction_save() -> bool:
    return bool(get(SELF_CORRECTION_SAVE))


def clear_prompt_cache() -> None:
    from modules.processing import StableDiffusionProcessing

    StableDiffusionProcessing.cached_c = [None, None, None]
    StableDiffusionProcessing.cached_uc = [None, None, None]


def register(names=None) -> None:
    """Adds the options, or only those named (reForge has fewer)."""
    import gradio as gr
    from modules import shared
    from modules.options import OptionInfo

    options = {
        REFERENCE_INPUT: OptionInfo(DEFAULTS[REFERENCE_INPUT], REFERENCE_INPUT_LABEL).info(REFERENCE_INPUT_INFO),
        REFERENCE_SIZE: OptionInfo(DEFAULTS[REFERENCE_SIZE], REFERENCE_SIZE_LABEL, gr.Slider,
                                   {"minimum": 0.0, "maximum": 16.0, "step": 0.25}).info(REFERENCE_SIZE_INFO),
        THINK: OptionInfo(DEFAULTS[THINK], THINK_LABEL).info(THINK_INFO),
        THINK_TOKENS: OptionInfo(DEFAULTS[THINK_TOKENS], THINK_TOKENS_LABEL, gr.Slider,
                                 {"minimum": 64, "maximum": 4096, "step": 64}).info(THINK_TOKENS_INFO),
        SELF_CORRECTION: OptionInfo(DEFAULTS[SELF_CORRECTION], SELF_CORRECTION_LABEL).info(SELF_CORRECTION_INFO),
        SELF_CORRECTION_ROUNDS: OptionInfo(DEFAULTS[SELF_CORRECTION_ROUNDS], SELF_CORRECTION_ROUNDS_LABEL, gr.Slider,
                                           {"minimum": 2, "maximum": 10, "step": 1}).info(SELF_CORRECTION_ROUNDS_INFO),
        SELF_CORRECTION_SAVE: OptionInfo(DEFAULTS[SELF_CORRECTION_SAVE], SELF_CORRECTION_SAVE_LABEL)
        .info(SELF_CORRECTION_SAVE_INFO),
        CFG_NORM: OptionInfo(DEFAULTS[CFG_NORM], CFG_NORM_LABEL, gr.Radio, {"choices": ["none", "global", "channel"]})
        .info(CFG_NORM_INFO),
    }
    for name, info in options.items():
        if name in shared.opts.data_labels or (names is not None and name not in names):
            continue
        info.onchange = clear_prompt_cache
        info.section = SECTION
        info.category_id = CATEGORY
        shared.opts.add_option(name, info)
