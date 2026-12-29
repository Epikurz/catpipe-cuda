"""Check the PTH radial network, CUDA cutoff masking and Hermite derivatives."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from catpipe_engine import Engine, Structure
from catpipe_engine.radial import _Basis, _Weight, _Spline, expansion, select_radial


def test_select_radial():
    model = SimpleNamespace(z_emb=SimpleNamespace(weight=torch.empty(1)))
    assert select_radial(model, "auto") == "torch"
    assert select_radial(model, "torch") == "torch"
    for invalid in ("cuda", "spline", "unknown"):
        with pytest.raises(ValueError):
            select_radial(model, invalid)


@pytest.fixture(scope="module")
def engine():
    if not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"):
        pytest.skip("requires CUDA and CATPIPE_MODEL")
    return Engine(os.environ["CATPIPE_MODEL"], radial="spline")


def test_radial_cutoff_and_derivative(engine):
    m = engine.model
    assert select_radial(m, "auto") == "cuda"
    torch.manual_seed(61)
    radii = torch.tensor([0., .001, 1., 2., m.cutoff-.0001, m.cutoff, m.cutoff+.0001, 2.])
    x = torch.zeros(len(radii), 3, device=engine.device)
    x[:, 0] = radii
    x = torch.cat((x, torch.randn(257, 3, device=engine.device))).requires_grad_()
    valid = torch.ones(len(x), device=x.device, dtype=torch.bool)
    valid[7] = False
    with torch.jit.optimized_execution(False):
        raw, factor = expansion(m, x, valid, "torch")
        ref = torch.stack((raw*factor).split(m.pair_dim, -1))
        grad = torch.randn_like(ref)

        def derivative(t):
            return torch.autograd.grad(t, x, grad)[0]

        expected = derivative(ref)
        raw, factor = expansion(m, x, valid, "cuda")
        direct = _Weight.apply(raw, factor, m.pair_dim)
        spline = _Spline.apply(x, valid, engine.runner.table, m.cutoff, m.pair_dim)
        for y in (direct, spline):
            torch.testing.assert_close(y, ref, atol=2e-5, rtol=1e-5)
            dx = derivative(y)
            torch.testing.assert_close(dx, expected, atol=2e-4, rtol=1e-5)
            assert not y[:, 5:8].any() and not dx[5:8].any()
            assert not dx[0].any()


@pytest.mark.parametrize("width", [1, 31, 48, 65])
def test_basis_general_width(engine, width):
    x = torch.randn(3, 13, device=engine.device).T.requires_grad_()
    mask = torch.arange(13, device=x.device) % 2 == 0
    offsets = torch.linspace(0, 4., width, device=x.device)
    a, f = _Basis.apply(x, mask, offsets, -2., 4.)
    r = x.norm(dim=1, keepdim=True)
    b = (-2.*(r-offsets).square()).exp()
    g = .5*(1+(r*torch.pi/4).cos())*(r<4)*mask[:, None]
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(f, g)
    torch.testing.assert_close(torch.autograd.grad((a.sum()+f.sum()), x)[0],
                               torch.autograd.grad((b.sum()+g.sum()), x)[0], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        _Basis.apply(x.double(), mask, offsets, -2., 4.)


def test_spline_replay_and_cache(engine):
    from catpipe_engine.network import Runner
    original = Runner(engine.model, False, engine.harmonics_backend, "torch")
    a = Structure(np.array([6, 8]), np.array([[1., 1., 1.], [2.1, 1.2, 1.]]), np.eye(3)*12)
    for dy in (0., .19):
        a.positions[1, 1] += dy
        b = engine.prepare_batch([a])
        layout = b._layout
        edges, vec = layout.geometry(b.positions, layout.wrap(b.positions))
        with torch.jit.optimized_execution(False):
            e, f, _ = original(layout.z, layout.frame, edges, vec, layout.volumes)
        for result in (engine.calculate(a), engine.optimize([a], steps=0)[0]):
            np.testing.assert_allclose(result.forces, f.cpu().numpy(), atol=1e-4)
            assert result.energy == pytest.approx(e.item(), abs=1e-4)
        assert engine.last_optimization[-1]["graph_hit"] == bool(dy)
