import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))

# the real model's sizes, small: same structure (4 query heads of 16 sharing 2 key/value heads, halves and quarters of
# the head for the 3D RoPE, a vision width of HIDDEN / 4 as in the 8B), two layers
TINY = dict(HIDDEN=64, INTERMEDIATE=96, LAYERS=2, HEADS=4, KV_HEADS=2, HEAD_DIM=16, VOCAB=152000, VISION=16)


def headers(name: str) -> dict:
    with gzip.open(FIXTURES / f"{name}.headers.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def tiny(monkeypatch):
    """The extension's layers and the ComfyUI reference, both at TINY sizes."""
    from forge_sensenova.native import layers
    from tests.reference import comfy_sensenova as ref

    for name, value in TINY.items():
        monkeypatch.setattr(ref.D, name, value)
        monkeypatch.setattr(layers, "VISION_DIM" if name == "VISION" else name, value)
    return ref
