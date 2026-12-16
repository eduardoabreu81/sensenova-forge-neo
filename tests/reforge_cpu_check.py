"""reForge CPU check of SenseNova's editing recipe, think mode, schedule and CFG normalization (no weights, no GPU).
Not part of the pytest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import os
import sys
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import comfy.cli_args  # noqa: E402
import torch  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()
from modules import shared_init  # noqa: E402

shared_init.initialize()
import comfy.ldm.sensenova.conditioning as comfy_conditioning  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy.ldm.sensenova.sampling import upstream_sigmas  # noqa: E402
from comfy.text_encoders.sensenova import SenseNovaTokenizer  # noqa: E402
from modules import sd_schedulers  # noqa: E402
from modules_forge import families, family_controls, family_hints, family_ui, native_pipeline, prompt_route  # noqa: E402

from forge_sensenova import reforge  # noqa: E402
from forge_sensenova.native import conditioning, settings  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def family_now():
    return families.describe(comfy.supported_models.SenseNovaU15({"image_model": "sensenova_u15"}))


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
check("before apply: no reference field for SenseNova", not family_ui.takes_references(family_now()))
reforge.apply()
reforge.apply()
family = family_now()
check("recipe registered once, on by default", (family_hints.HINTS[reforge.FAMILY].get("recipes") or ()).count(reforge.RECIPE) == 1 and reforge.RECIPE in family.defaults.get("recipes", {}))
check("reForge shows its Reference images field for it", family_ui.takes_references(family))
check("family defaults: upstream's", {k: family.defaults.get(k) for k in reforge.DEFAULTS} == reforge.DEFAULTS)
check("SenseNova listed once in the schedule types", [x.label for x in sd_schedulers.schedulers].count("SenseNova") == 1 and "SenseNova" in native_pipeline.schedulers())
check("reForge prefers it for SenseNova", family_controls.preferred_sampler(family, (["Euler"], ["Simple", "SenseNova"]))[1] == "SenseNova")
for steps in (50, 8, 4):
    grid = comfy.samplers.calculate_sigmas(types.SimpleNamespace(shift=3.0), "sensenova", steps)
    check(f"schedule, {steps} steps: upstream's grid", torch.allclose(grid, upstream_sigmas(steps, 3.0), atol=1e-6) and len(grid) == steps + 1)

# the real tokenizer, and ComfyUI's own preparation of the prefix, which refuses a prompt that does not fit its pictures
tokenizer = SenseNovaTokenizer()
THOUGHT = tokenizer.sensenova_u15.tokenizer.encode("The clock shows 12:55.", add_special_tokens=False)


class FakeClip:
    def __init__(self):
        self.calls, self.generated = [], []

    def tokenize(self, text, **kwargs):
        return tokenizer.tokenize_with_weights(text, **kwargs)

    def generate(self, tokens, **kwargs):
        self.generated.append((tokens, kwargs))
        return [*THOUGHT, conditioning.THINK_END_ID]

    def decode(self, ids, skip_special_tokens=True):
        return tokenizer.sensenova_u15.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def encode_from_tokens_scheduled(self, tokens):
        ids = tokens.get("text_input_ids")
        if ids is None:
            ids = torch.tensor([[int(t[0]) for t in batch] for batch in tokens["sensenova_u15"]], dtype=torch.long)
        start = tokens.get("sensenova_thinking_start")
        prefix = ids if start is None else ids[:, :start]
        pictures = tokens.get("reference_latents")
        prepared, references, *_ = comfy_conditioning.prepare_prefix_inputs(prefix, pictures, 32, torch.float32, image_only=tokens.get("image_only", False))
        self.calls.append(types.SimpleNamespace(ids=ids[0].tolist(), prefix=prepared[0].tolist(), references=references, pictures=pictures, suffix=None if start is None else ids[0, start:].tolist()))
        return [[ids.unsqueeze(-1).float(), {"text_input_ids": ids}]]


def words(ids):
    return tokenizer.sensenova_u15.tokenizer.decode([i for i in ids if i != conditioning.IMAGE_CONTEXT_ID])


settings.get = lambda name: options.get(name, settings.DEFAULTS[name])
options = {settings.REFERENCE_SIZE: 0.25}  # small pictures keep the attention mask of the check small


def generation(**extra):
    p = types.SimpleNamespace(**{**dict(sd_model=types.SimpleNamespace(family=family, forge_objects=types.SimpleNamespace(vae=None)), extra_generation_params={}, reference_images=None,
                                        variant_recipes=None, variant_recipe=None, recipes=None, cfg_scale=4.0), **extra})
    reforge.start(p)
    return p


def conds(p, positive, negative=""):
    """The order of native_pipeline.conds: the positive prompt, then the negative one."""
    clip = FakeClip()
    encoder = native_pipeline.references(p, family)
    prompt_route.encode_prompt(clip, "literal", positive, 20, False, encoder)
    prompt_route.encode_schedule(clip, "literal", negative, 20, False, encoder)
    return clip


from PIL import Image  # noqa: E402

photo, wide = Image.new("RGB", (900, 700), (200, 60, 60)), Image.new("RGB", (800, 300), (30, 60, 200))
p = generation()
clip = conds(p, " a red fox ", "")
check("text to image: upstream's template", words(clip.calls[0].ids).endswith("user\na red fox<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<img>"), words(clip.calls[0].ids)[-70:])
check("empty negative: upstream's unconditional query", words(clip.calls[1].ids) == conditioning.UNCONDITIONAL_PROMPT)
check("no think mode, no note in the infotext", not clip.generated and not p.extra_generation_params)

p = generation(reference_images=[photo, wide])
clip = conds(p, "Put the first one beside the second", "blurry")
positive, negative = clip.calls
sizes = [tuple(x.shape) for x in positive.pictures]
check("edit: each picture at the budget, on the 32 px grid", all(h % 32 == 0 and w % 32 == 0 and abs(h * w / 262144 - 1) < 0.15 for _, h, w, _ in sizes), str(sizes))
check("edit: both pictures in the user turn, labelled", "user\nImage-1:<img></img>\nImage-2:<img></img>\nPut the first one" in words(positive.prefix), words(positive.prefix)[-150:])
grids = [conditioning.reference_grid(*x.shape[1:3]) for x in positive.pictures]
check("edit: the same ids as on Forge Neo", positive.prefix == conditioning.condition_input_ids(positive.ids, grids))
check("edit: the negative pass is the pictures alone", negative.prefix == conditioning.condition_input_ids([], grids, image_only=True) and "blurry" not in words(negative.prefix))
check("edit: the infotext counts them", p.extra_generation_params == {"SenseNova references": 2})

options[settings.THINK], options[settings.THINK_TOKENS] = True, 256
p = generation(reference_images=[photo])
clip = conds(p, "What time is it three hours later?")
reforge._generation["negative"] = False
conds_again = prompt_route.encode_prompt(clip, "literal", "What time is it three hours later?", 20, False, native_pipeline.references(p, family))
positive, negative = clip.calls[:2]
tokens, arguments = clip.generated[0]
check("think: the model writes after an open think block", words(tokens["text_input_ids"][0].tolist()).endswith("assistant\n<think>\n") and arguments["max_length"] == 256 and tokens["stop_token_ids"] == (conditioning.THINK_END_ID,) and not arguments["do_sample"])
check("think: the picture goes to the thinking too", len(tokens["reference_latents"]) == 1)
check("think: the reasoning, then \\n\\n<img>", positive.suffix == [*THOUGHT, conditioning.THINK_END_ID, *conditioning.THINK_SUFFIX_IDS])
check("think: not for the negative prompt", negative.suffix is None)
check("think: once per prompt in a generation", len(clip.generated) == 1 and clip.calls[-1].suffix == positive.suffix)
check("think: the reasoning is in the infotext", p.extra_generation_params.get("SenseNova thinking") == "The clock shows 12:55.")
p = generation()
clip = conds(p, "a clock")
check("think without pictures", len(clip.generated) == 1 and clip.calls[0].suffix is not None and clip.calls[1].suffix is None)
options.update({settings.THINK: False})

other = types.SimpleNamespace(sd_model=types.SimpleNamespace(family=types.SimpleNamespace(name="MingImage")), extra_generation_params={})
reforge.start(other)
seen = []
plain = types.SimpleNamespace(tokenize=lambda text: seen.append(text) or text, encode_from_tokens_scheduled=lambda tokens: [[tokens, {}]])
from modules_forge import forge_memory  # noqa: E402

forge_memory.match_inference_mode = lambda clip: __import__("contextlib").nullcontext()
check("other families keep reForge's encoding", prompt_route.encode(plain, "literal", " a cat ")[0][0] == " a cat " and seen == [" a cat "])


class FakeUnet:
    def __init__(self):
        self.functions = []

    def clone(self):
        return FakeUnet()

    def set_model_sampler_post_cfg_function(self, function):
        self.functions.append(function)


for mode, cfg, expected in (("none", 4.0, 0), ("global", 4.0, 1), ("channel", 1.0, 0)):
    options[settings.CFG_NORM] = mode
    p = generation(cfg_scale=cfg)
    before = p.sd_model.forge_objects.unet = FakeUnet()
    reforge.normalize_cfg(p)
    check(f"CFG normalization {mode}, CFG {cfg:g}: {'on' if expected else 'off'}", len(p.sd_model.forge_objects.unet.functions) == expected and not before.functions)
# an edit's starting noise, through reForge's own noise function
import comfy.sample  # noqa: E402

options[settings.CFG_NORM] = "none"
latent = torch.zeros(1, 3, 64, 64)
p = generation()
reforge.before_sampling(p)
plain_noise = comfy.sample.prepare_noise(latent, 42)
check("text to image: reForge's noise", torch.equal(plain_noise, comfy.sample.prepare_noise._sensenova_original(latent, 42)))
p = generation()
p._reference_pixels = [torch.rand(1, 32, 32, 3)]
reforge.before_sampling(p)
edit_noise = comfy.sample.prepare_noise(latent, 42)
check("an edit: the noise shuffled, the same each time", not torch.equal(edit_noise, plain_noise) and torch.equal(edit_noise, comfy.sample.prepare_noise(latent, 42)) and torch.equal(edit_noise.flatten().sort().values, plain_noise.flatten().sort().values))
reforge.finish()
check("after it: reForge's noise again", torch.equal(comfy.sample.prepare_noise(latent, 42), plain_noise))
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
