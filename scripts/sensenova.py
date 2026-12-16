# SenseNova-U1.6 support for Forge Neo and reForge
# Entry point: the WebUI imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered in the checkpoint list. Everything runs in the module scope; any failure leaves
# the WebUI unchanged and says so in the console.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False  # Forge Neo: the extension's own SenseNova engine
REFORGE = False  # reForge (Panchovix): reForge's own SenseNova, with what it lacks (forge_sensenova/reforge.py)

try:
    from forge_sensenova import reforge

    if reforge.available():
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            REFORGE = True
    else:
        from forge_sensenova.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        else:
            from forge_sensenova.native import patches

            patches.apply()
            ENABLED = True
except Exception:
    print("[SenseNova] failed to enable, the WebUI is unchanged:")
    traceback.print_exc()

if REFORGE:
    from modules import scripts as _scripts

    class SenseNovaReforge(_scripts.Script):
        """reForge, no UI: tells the prompt encoding which generation runs, and the sampling its pictures."""

        def title(self):
            return reforge.SCRIPT_TITLE

        def show(self, is_img2img):
            return _scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def process(self, p, *args):
            reforge.start(p)

        def process_before_every_sampling(self, p, *args, **kwargs):
            if reforge.is_sensenova(p):
                reforge.before_sampling(p)

        def postprocess(self, p, processed, *args):
            reforge.finish()

if ENABLED:
    try:
        from forge_sensenova.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[SenseNova] could not add its UI preset: {e}")

    from modules import scripts as _scripts

    class SenseNovaScript(_scripts.Script):
        """Forge Neo, no UI: shuffles an edit's starting noise (native/sampling.py), so that the seed that made a
        picture can edit it."""

        def title(self):
            return "SenseNova"

        def show(self, is_img2img):
            return _scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def process_before_every_sampling(self, p, *args, **kwargs):
            engine, noise = getattr(p, "sd_model", None), kwargs.get("noise")
            if not getattr(engine, "is_sensenova", False) or not engine.edit_key or noise is None:
                return
            from forge_sensenova.native.sampling import decorrelate

            changed = getattr(p, "modified_noise", None)
            p.modified_noise = decorrelate(noise if changed is None else changed, engine.edit_key)
