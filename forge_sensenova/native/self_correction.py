# SenseNova-U1.6 support for Forge Neo
# U1.6's native self-correction inside one txt2img generation: Forge draws the first image as usual; then, as
# upstream's interleave_gen (self_correction.py) and ComfyUI's "self-correction" loop do, the understanding tower reads
# the image back, the model writes a critique, and while it asks for another image (<img>) the generation tower draws
# a revision from the whole history, up to the "most images" setting. The last image is the generation's result; the
# revised ones can be saved beside it (-sc1, -sc2, ...); the critiques go in the image info.
#
# The hook wraps StableDiffusionProcessingTxt2Img.sample, which Forge calls once per batch with the batch's
# conditionings; anything that is not SenseNova with the setting on goes to the original untouched. Each revision has
# the batch's seed plus its round (ComfyUI's template: seed + iteration), the same size, sampler, steps and CFG. Later
# rounds ignore the negative prompt's text, as upstream does (interleave.History.negative_ids). Batch size 1 only, and
# without hires fix (it would only redo the last round): both are said in the console.

import functools
import logging

import torch

from . import conditioning, interleave, settings

logger = logging.getLogger("forge_sensenova")

CRITIQUE_PARAM = "SenseNova self-correction"
ROUNDS_PARAM = "SenseNova self-correction images"
SAVE_SUFFIX = "-sc{}"


def _active(p) -> bool:
    return (settings.self_correction() and bool(getattr(p.sd_model, "is_sensenova", False))
            and getattr(p, "firstpass_image", None) is None)


def _interrupted() -> bool:
    from modules import shared

    return bool(shared.state.interrupted or shared.state.skipped)


def _prefix(engine, prompt: str):
    """The text_engine.Prefix the first image was drawn with (the last positive encode, which a prompt cache hit
    leaves as it was)."""
    records = engine.text_engine_sensenova.last_positive
    found = records.get(prompt) or records.get(prompt.strip())
    if found is None and len(records) == 1:
        # Forge's prompt parsing may have reshaped the line (weights, escapes): the only one encoded is this one
        found = next(iter(records.values()))
    return found


def _conds(p, positive: torch.Tensor, negative: torch.Tensor):
    """Forge's structures around one positive and one negative conditioning, for the whole sampling."""
    from modules import prompt_parser

    steps = getattr(p, "firstpass_steps", None) or p.steps
    schedule = prompt_parser.ScheduledPromptConditioning(steps, positive)
    c = prompt_parser.MulticondLearnedConditioning(
        shape=(1,), batch=[[prompt_parser.ComposableScheduledPromptConditioning([schedule])]])
    uc = None if p.cfg_scale == 1 else [[prompt_parser.ScheduledPromptConditioning(steps, negative)]]
    return c, uc


def _draw(p, c, uc, seed: int, subseed: int) -> torch.Tensor:
    # what the original sample does before its sampler call, with this round's noise
    from modules import rng, sd_samplers

    generator = rng.ImageRNG(p.rng.shape, [seed], subseeds=[subseed], subseed_strength=p.subseed_strength,
                             seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)
    x = generator.next()
    p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()
    p.sampler = sd_samplers.create_sampler(p.sampler_name, p.sd_model)
    return p.sampler.sample(p, x, c, uc, image_conditioning=p.txt2img_image_conditioning(x))


def _picture(samples: torch.Tensor) -> torch.Tensor:
    """The first sample as a picture in [-1, 1] (pixel space: the samples are the image), on the CPU."""
    return samples[:1].detach().float().cpu().clamp(-1.0, 1.0)


def _save(p, picture: torch.Tensor, index: int, seed: int, prompt: str) -> None:
    import numpy as np
    from modules import images
    from modules.processing import create_infotext
    from modules.shared import opts
    from PIL import Image

    save = getattr(p, "save_samples", None)
    if callable(save) and not save():
        return
    array = ((picture[0] + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    try:
        info = create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds, iteration=getattr(p, "iteration", 0),
                               position_in_batch=0)
    except Exception:
        info = None
    images.save_image(Image.fromarray(np.ascontiguousarray(array)), p.outpath_samples, "", seed, prompt,
                      opts.samples_format, info=info, p=p, suffix=SAVE_SUFFIX.format(index))


def run(p, original, conditioning_, unconditional, seeds, subseeds, subseed_strength, prompts):
    if len(prompts) != 1:
        print(f"[SenseNova] self-correction needs batch size 1: these {len(prompts)} images are drawn without it",
              flush=True)
        return original(p, conditioning_, unconditional, seeds, subseeds, subseed_strength, prompts)

    hires = bool(getattr(p, "enable_hr", False))
    if hires:
        print("[SenseNova] self-correction: hires fix is skipped (it would only redo the last image)", flush=True)
        p.enable_hr = False
    try:
        samples = original(p, conditioning_, unconditional, seeds, subseeds, subseed_strength, prompts)
        return _correct(p, samples, seeds, subseeds, prompts[0])
    finally:
        if hires:
            p.enable_hr = True


def _correct(p, samples, seeds, subseeds, prompt: str):
    from modules import shared

    engine = p.sd_model
    rounds = settings.self_correction_rounds()
    record = _prefix(engine, prompt)
    if rounds < 2 or _interrupted():
        return samples
    if record is None or not record.ids or record.ids[-1] != conditioning.IMAGE_START_ID:
        print("[SenseNova] self-correction: the prompt's encoding was not found (prompt editing and AND are not "
              "supported); the first image is the result", flush=True)
        return samples

    history = interleave.History.start(record.ids, record.grids, record.references)
    critiques: list[str] = []
    for index in range(1, rounds):
        picture = _picture(samples)
        height, width = picture.shape[-2:]
        history.append_image(conditioning.normalize_reference(picture), conditioning.reference_grid(height, width))
        shared.state.textinfo = f"SenseNova self-correction: reading image {index}"
        tokens, stop = engine.sensenova_critique(history, interleave.CRITIQUE_TOKENS)
        history.append_text(tokens, stop)
        text = engine.text_engine_sensenova.decode(tokens).strip()
        if text:
            critiques.append(text)
            print(f"[SenseNova] self-correction, image {index}:\n{text}\n", flush=True)
        if history.finished or _interrupted():
            break
        if settings.self_correction_save():
            try:
                # image `index` was drawn with seed + index - 1
                _save(p, picture, index, seeds[0] + index - 1, prompt)
            except Exception as e:
                logger.warning(f"[SenseNova] could not save self-correction image {index}: {e}")
        positive, negative = engine.sensenova_encode_history(history)
        c, uc = _conds(p, positive, negative)
        del positive, negative
        shared.state.textinfo = f"SenseNova self-correction: drawing image {index + 1}"
        samples = _draw(p, c, uc, seeds[0] + index, subseeds[0] + index)
        del c, uc
        if _interrupted():
            break

    p.extra_generation_params[ROUNDS_PARAM] = history.generated + (1 if history.pending else 0)
    if critiques:
        # one line: the infotext is read back line by line
        p.extra_generation_params[CRITIQUE_PARAM] = " | ".join(" ".join(t.split()) for t in critiques)
    return samples


def wrap(original):
    @functools.wraps(original)
    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        if not _active(self):
            return original(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength,
                            prompts)
        return run(self, original, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength,
                   prompts)

    sample._sensenova = True
    return sample
