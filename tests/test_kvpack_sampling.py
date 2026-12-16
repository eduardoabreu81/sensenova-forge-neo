import pytest
import torch

from forge_sensenova.native import kvpack, sampling
from tests.reference import comfy_sensenova as ref


def _kv(layers=3, heads=2, length=7, dim=4, dtype=torch.float32):
    keys = [torch.randn(1, heads, length, dim, dtype=dtype) for _ in range(layers)]
    values = [torch.randn(1, heads, length, dim, dtype=dtype) for _ in range(layers)]
    return keys, values


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("prefix_time", [0, 7, 255, 300, 9999])
def test_round_trip(dtype, prefix_time):
    keys, values = _kv(dtype=dtype)
    packed = kvpack.pack(keys, values, prefix_time)
    assert packed.shape == (8, kvpack.width(3, 2, 4))
    # Forge stacks prompts into a batch and casts to the computation dtype
    batch = torch.stack((packed, packed)).to(dtype)
    k, v, t = kvpack.unpack(batch, 3, 2, 4)
    assert t.tolist() == [prefix_time, prefix_time]
    for a, b in zip(keys, k):
        assert torch.equal(a[0], b[0]) and torch.equal(a[0], b[1])
    for a, b in zip(values, v):
        assert torch.equal(a[0], b[1])


def test_foreign_conditioning_is_refused():
    with pytest.raises(ValueError, match="another model"):
        kvpack.unpack(torch.zeros(1, 5, kvpack.width(3, 2, 4)), 3, 2, 4)
    keys, values = _kv()
    with pytest.raises(ValueError, match="wide"):
        kvpack.unpack(kvpack.pack(keys, values, 7)[None], 3, 2, 8)


@pytest.mark.parametrize("steps", [1, 8, 50])
@pytest.mark.parametrize("shift", [1.0, 3.0, 5.0])
def test_schedule_is_upstreams_grid(steps, shift):
    # upstream steps t = 1 - shift(1 - linspace(0, 1)) from noise to clean; Forge's sigma = 1 - t
    expected = 1.0 - ref.upstream_timesteps(steps, shift)
    assert torch.allclose(sampling.schedule(steps, shift), expected, atol=1e-6)
    assert sampling.schedule(steps, shift)[0] == 1.0 and sampling.schedule(steps, shift)[-1] == 0.0


def test_an_edits_noise_is_shuffled_by_its_pictures():
    from forge_sensenova.native.sampling import decorrelate, pictures_key

    noise = torch.randn(2, 3, 64, 96)
    first, second = torch.rand(1, 3, 40, 40), torch.rand(1, 3, 40, 40)
    key = pictures_key([first])
    shuffled = decorrelate(noise, key)
    assert shuffled.shape == noise.shape and not torch.equal(shuffled, noise)
    # the same values: each pixel keeps its three channels, every picture of a batch the same order
    assert torch.equal(shuffled.sum(dim=1).flatten(1).sort().values, noise.sum(dim=1).flatten(1).sort().values)
    # and no trace of the noise it came from
    assert abs(float((shuffled * noise).mean())) < 0.03
    # reproducible with the same pictures, another order with others
    assert torch.equal(shuffled, decorrelate(noise, pictures_key([first.clone()])))
    assert len({key, pictures_key([second]), pictures_key([first, second])}) == 3
    # without pictures the noise is left as it is
    assert pictures_key([]) == 0 and decorrelate(noise, 0) is noise
