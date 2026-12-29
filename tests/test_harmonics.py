"""CUDA tests compare against the actual harmonics serialized in a LASP export."""
import os
from types import SimpleNamespace

import pytest
import torch

from catpipe_engine import Engine
from catpipe_engine.harmonics import ORDERS, _compatible, fused, reference, select_backend


def test_compatibility_and_fallback():
    funcs = SimpleNamespace()
    for l in ORDERS:
        setattr(funcs, str(l), SimpleNamespace(original_name="SphericalHarmonics",
                normalize=True, normalization="integral", _ls_list=[l]))
    layers = [SimpleNamespace(sph=[l, 1, 0]) for l in (2, 4, 6)]
    model = SimpleNamespace(sph_function=funcs, sph_layers=SimpleNamespace(children=lambda: layers),
                            z_emb=SimpleNamespace(weight=torch.empty(1)))
    assert _compatible(model)
    assert select_backend(model, "auto") == "torch"
    assert select_backend(model, "torch") == "torch"
    with pytest.raises(ValueError, match="requires"):
        select_backend(model, "cuda")
    with pytest.raises(ValueError, match="harmonics"):
        select_backend(model, "bad")
    getattr(funcs, "6").normalization = "component"
    assert not _compatible(model)
    getattr(funcs, "6").normalization = "integral"
    layers.pop()
    assert not _compatible(model)


@pytest.fixture
def engine():
    if not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"):
        pytest.skip("requires CUDA and CATPIPE_MODEL")
    return Engine(os.environ["CATPIPE_MODEL"])


def test_fused_gradient(engine):
    assert engine.harmonics_backend == "cuda"
    # Noncontiguous, non-block multiple, axis-aligned and padding directions.
    torch.manual_seed(7)
    x = torch.cat((torch.randn(257, 3), torch.eye(3), -torch.eye(3),
                   torch.full((1, 3), 5.))).cuda().T.contiguous().T.requires_grad_()
    with torch.jit.optimized_execution(False):
        expected = reference(engine.model, x)
        actual = fused(x)
        for l in ORDERS:
            torch.testing.assert_close(actual[l], expected[l], atol=4e-6, rtol=1e-5)
            g = torch.randn_like(actual[l])
            def derivative(out):
                return torch.autograd.grad(out[l], x, g, retain_graph=True)[0]
            torch.testing.assert_close(derivative(actual), derivative(expected),
                                       atol=5e-5, rtol=2e-5)
    assert fused(x[:0])[6].shape == (0, 13)
    with pytest.raises(ValueError):
        fused(x.double())


def test_replay_changed_vectors(engine):
    from catpipe_engine.network import Runner
    from catpipe_engine import Structure
    import numpy as np

    ref = Runner(engine.model, False, "torch")
    frame = Structure(np.array([6, 8]), np.array([[1., 1., 1.], [2.1, 1.2, 1.]]), np.eye(3)*12)
    b = engine.prepare_batch([frame])
    layout = b._layout
    with torch.jit.optimized_execution(False):
        for dy in (0., .13):
            b.positions[1, 1] += dy
            result = engine.calculate_tensors(b)
            edges, vec = layout.geometry(b.positions, layout.wrap(b.positions))
            values = ref(layout.z, layout.frame, edges, vec, layout.volumes)
            for x, y in zip((result.energy, result.forces, result.stress), values):
                torch.testing.assert_close(x.reshape(-1), y.reshape(-1), atol=1e-4, rtol=1e-5)
