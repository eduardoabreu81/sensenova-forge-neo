# SenseNova-U1.6 support for Forge Neo
# Checks that the installed Forge Neo has every piece the SenseNova backend builds on, before anything is patched.
# Same mechanism as the MOSS-Image extension's compat.py.

import importlib
import inspect

# what the backend imports or patches, by module; an older (or newer) Forge Neo misses some of these. The UI preset is
# not here: presets.py adapts to either preset system of Forge Neo, and without one the model still works
REQUIRED = {
    "backend.args": ("dynamic_args",),
    "backend.attention": ("attention_function",),
    "backend.memory_management": ("load_model_gpu", "should_use_bf16", "text_encoder_dtype", "vae_device",
                                  "vae_offload_device", "intermediate_device"),
    "backend.loader": ("load_huggingface_component", "possible_models", "replace_state_dict"),
    "backend.nn.krea": ("SingleStreamDiT",),
    "backend.nn.llm.llama": ("Qwen3_8B",),
    "backend.diffusion_engine.base": ("ForgeDiffusionEngine", "ForgeObjects"),
    "backend.modules.k_prediction": ("PredictionDiscreteFlow",),
    "backend.patcher.base": ("ModelPatcher",),
    "backend.patcher.clip": ("CLIP",),
    "backend.patcher.unet": ("UnetPatcher",),
    "backend.patcher.vae": ("VAE",),
    "backend.sampling.condition": ("ConditionCrossAttn",),
    "modules.sd_samplers_common": ("samples_to_images_tensor", "images_tensor_to_samples"),
    # self-correction (self_correction.py): the txt2img sample it wraps and what it draws and saves revisions with
    "modules.processing": ("StableDiffusionProcessingTxt2Img", "create_infotext"),
    "modules.prompt_parser": ("ScheduledPromptConditioning", "ComposableScheduledPromptConditioning",
                              "MulticondLearnedConditioning"),
    "modules.rng": ("ImageRNG",),
    "modules.sd_samplers": ("create_sampler",),
    "modules.images": ("save_image",),
    "modules.sd_schedulers": ("Scheduler", "all_schedulers", "schedulers", "schedulers_map"),
    "huggingface_guess.detection": ("detect_unet_config",),
    "huggingface_guess.model_list": ("models", "BASE", "ModelType"),
    "huggingface_guess.latent": ("LatentFormat",),
}

# the generation tower goes through the Krea 2 branch of the loader, the understanding tower through the Qwen3 one
# (which must still pick its Qwen3-8B class by name, inside the call, and read the text encoder dtype from
# memory_management at call time)
LOADER_BRANCHES = ("Krea2Transformer2DModel", "Qwen3Model")
LOADER_SOURCE = ("from backend.nn.llm.llama import Qwen3_8B", "from backend.nn.krea import SingleStreamDiT",
                 "memory_management.text_encoder_dtype()", "process_vae_state_dict")

# the txt2img methods and the per-batch state self-correction relies on (Forge Neo a31a8ba0, 6d5aa3bc and neo share
# them); the attributes are set by __init__ / process_images_inner, so their names are looked for in the source
TXT2IMG_METHODS = ("sample", "txt2img_image_conditioning")
TXT2IMG_SOURCE = ("self.sampler.sample(self, x, conditioning, unconditional_conditioning",
                  "self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()",
                  "p.rng = rng.ImageRNG(", "p.iteration = n")


def check() -> list[str]:
    problems: list[str] = []

    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")

    if not problems:
        from backend import loader

        problems += loader_problems(loader)
        problems += processing_problems()

    return problems


def processing_problems() -> list[str]:
    from modules import processing

    problems: list[str] = []
    txt2img = processing.StableDiffusionProcessingTxt2Img
    missing = [m for m in TXT2IMG_METHODS if not callable(getattr(txt2img, m, None))]
    if missing:
        problems.append(f"txt2img has no {', '.join(missing)}")
    source = inspect.getsource(processing)
    missing = [s for s in TXT2IMG_SOURCE if s not in source]
    if missing:
        problems.append(f"txt2img sampling no longer does {'; '.join(missing)}")
    return problems


def loader_problems(loader) -> list[str]:
    problems: list[str] = []
    # the whole module, not load_huggingface_component: another extension that loaded first (MOSS-Image, FLUX 3, ...)
    # has already put its own wrapper there, and a wrapper's source holds none of Forge's branches
    source = inspect.getsource(loader)
    missing = [b for b in LOADER_BRANCHES if f'"{b}"' not in source]
    if missing:
        problems.append(f"the model loader has no {', '.join(missing)} branch")
    missing = [s for s in LOADER_SOURCE if s not in source]
    if missing:
        problems.append(f"the model loader no longer does {'; '.join(missing)}")
    return problems


def report(problems: list[str]) -> None:
    print("[SenseNova] this Forge Neo is too old or too new for the extension, so it stays disabled "
          "(Forge Neo itself keeps working as usual):")
    for problem in problems:
        print(f"          {problem}")
