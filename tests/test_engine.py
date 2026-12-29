"""Exercise packing and differentiation without distributing LASP weights."""
import os

import numpy as np
import pytest
import torch
from torch import nn

from catpipe_engine import Engine, Structure


def frame(n=2):
    return Structure(np.arange(1, n + 1),
                     np.array([[0., 0., 0.], [1.3, 0.5, 0.1], [0.2, 1.7, 0.3]])[:n],
                     np.diag([7., 8., 9.]))


class Layer(nn.Module):
    original_name = "SphConv3"
    sph = [1, 1, 0]

    def __init__(self):
        super().__init__()
        self.x_down = nn.Linear(4, 3)
        self.x_up0 = nn.Linear(3, 3)
        self.x_up1 = nn.Linear(3, 3)
        self.x_uph = nn.Linear(3, 3)
        self.node_layer = nn.Linear(9, 4)


class ToyModel(nn.Module):
    cutoff = 3.
    pair_dim = 3

    def __init__(self):
        super().__init__()
        self.z_emb = nn.Embedding(4, 4)
        self.E_emb = nn.Embedding(4, 1)
        self.sph_layers = nn.ModuleList([Layer()])
        self.sph_function = nn.ModuleDict({"1": nn.Identity()})
        self.energy_layer = nn.Linear(4, 1)
        self.rbf_function = nn.Linear(1, 3)

    def cutoff_factor(self, d):
        return 1 - d / self.cutoff


@pytest.fixture
def engine(monkeypatch):
    torch.manual_seed(100)
    monkeypatch.setattr(torch.jit, "load", lambda *a, **k: ToyModel().double())
    return Engine("stub", device="cpu", batch_size=2)


def test_mixed_and_tail(engine):
    a, b = frame(), frame(3)
    b.cell[1, 0] = 1.2
    b.pbc = [True, True, False]
    with torch.inference_mode():
        results = engine.calculate_batch(iter([a, b, a]))
    for pred, single in zip(results, [engine.calculate(a), engine.calculate(b), engine.calculate(a)]):
        assert pred.energy == pytest.approx(single.energy)
        np.testing.assert_allclose(pred.forces, single.forces, atol=1e-10)
        np.testing.assert_allclose(pred.stress, single.stress, atol=1e-10)
        np.testing.assert_allclose(pred.forces.sum(0), 0, atol=1e-10)


def test_periodic_self_images(engine):
    a, b = frame(1), frame(1)
    a.cell[0, 0] = 2.
    b.pbc = False
    batch = engine.prepare_batch([a, b])
    edges, vectors = batch._layout.geometry(batch.positions, batch.positions)
    assert (edges[1] == -1).all()
    assert edges[0][edges[0] >= 0].tolist() == [0, 0]
    assert sorted(vectors[0, edges[0] >= 0, 0].tolist()) == [-2., 2.]


def test_gradient_and_stress(engine):
    a = frame(3)
    result = engine.calculate(a)
    h = 1e-5
    energies, strain = [], []
    for sign in (1, -1):
        b = frame(3)
        b.positions[1, 0] += sign * h
        energies.append(engine.calculate(b).energy)
        b = frame(3)
        b.positions[:, 0] *= 1 + sign * h
        b.cell[:, 0] *= 1 + sign * h
        strain.append(engine.calculate(b).energy)
    assert result.forces[1, 0] == pytest.approx((energies[1]-energies[0])/(2*h), abs=1e-8)
    assert result.stress[0] == pytest.approx(
        (strain[0]-strain[1])/(2*h*np.linalg.det(a.cell)), abs=1e-9)


def test_invalid(engine):
    assert engine.calculate_batch([]) == []
    with pytest.raises(ValueError, match="batch_size"):
        engine.calculate_batch([], 0)
    a = frame()
    a.numbers[0] = 5
    with pytest.raises(ValueError, match="atomic numbers"):
        engine.calculate(a)
    a = frame()
    a.cell[0] = 0
    with pytest.raises(ValueError, match="Singular"):
        engine.calculate(a)
    a = frame()
    a.positions[0, 0] = np.nan
    with pytest.raises(ValueError, match="coordinates"):
        engine.calculate(a)


@pytest.mark.skipif(not os.getenv("CATPIPE_MODEL") or not torch.cuda.is_available(),
                    reason="set CATPIPE_MODEL and enable CUDA")
def test_cuda_reuse():
    e = Engine(os.environ["CATPIPE_MODEL"], batch_size=2)
    a, b = frame(3), frame()
    first = e.calculate_batch([a, b])
    original = first[0].forces.copy()
    graph = e.runner.graph
    b.positions[0, 0] += .2
    again = e.calculate_batch([b, a, b])
    assert graph is e.runner.graph
    np.testing.assert_array_equal(original, first[0].forces)
    np.testing.assert_allclose(again[1].forces, original, atol=1e-4)
    np.testing.assert_allclose(again[0].forces, again[2].forces, atol=1e-4)
    assert abs(first[1].energy - again[0].energy) > 1e-5


def test_verlet_cutoff_and_periodic_wrap(engine):
    a = frame()
    a.positions[:] = [[6.98, 0, 0], [3.03, 0, 0]]
    batch = engine.prepare_tensors(a.numbers, a.positions, a.cell[None], [2])
    for dx, builds in [(0, 1), (.08, 1), (.12, 1), (.16, 2), (.1, 2), (-.1, 3)]:
        pos = batch.positions.clone()
        pos[0, 0] += dx
        result = engine.calculate_tensors(batch, pos)
        fresh = engine.prepare_tensors(a.numbers, pos, a.cell[None], [2])
        expected = engine.calculate_tensors(fresh)
        assert batch.neighbor_rebuilds == builds
        for name in ("energy", "forces", "stress"):
            torch.testing.assert_close(getattr(result, name), getattr(expected, name))


def test_snapshot_and_no_skin(engine):
    a = frame()
    no_skin = Engine("stub", device="cpu", skin=0)
    b = no_skin.prepare_batch([a])
    x = no_skin.calculate_tensors(b)
    a.cell[:] = 0
    a.positions[:] = 2
    a.numbers[:] = 0
    y = no_skin.calculate_tensors(b)
    torch.testing.assert_close(x.energy, y.energy)
    assert b.neighbor_rebuilds == 2
    with pytest.raises(ValueError, match="another"):
        engine.calculate_tensors(b)
    with pytest.raises(ValueError, match="d3"):
        no_skin.calculate_tensors(b, d3_only=True)
    with pytest.raises(ValueError, match="CUDA"):
        Engine("stub", device="cpu", d3=True)


@pytest.mark.skipif(not os.getenv("CATPIPE_MODEL") or not torch.cuda.is_available(),
                    reason="set CATPIPE_MODEL and enable CUDA")
@pytest.mark.parametrize("damping", ["zero", "bj"])
def test_batched_d3(damping):
    engine = Engine(os.environ["CATPIPE_MODEL"], d3=True, d3_damping=damping)
    a, b = frame(1), frame(3)
    a.cell = np.diag([4., 5., 6.])
    b.cell[1, 0] = 1.2
    # 256 threads for one atom and a non-divisible number of periodic images.
    batch = engine.prepare_batch([a, b])
    corr = engine.calculate_tensors(batch, d3_only=True)
    assert batch.neighbor_rebuilds == 0
    layout = batch._layout
    energy, forces, stress = engine.dispersion(layout, layout.wrap(batch.positions), with_stress=False)
    assert stress is None
    torch.testing.assert_close(energy, corr.energy)
    torch.testing.assert_close(forces, corr.forces, rtol=1e-5, atol=1e-6)
    assert (corr.energy < 0).all() and corr.energy.is_cuda
    torch.testing.assert_close(corr.forces[0], torch.zeros_like(corr.forces[0]), atol=1e-6, rtol=0)
    for i, structure in enumerate([a, b]):
        one = engine.calculate_tensors(engine.prepare_batch([structure]), d3_only=True)
        torch.testing.assert_close(corr.energy[i], one.energy[0])
        torch.testing.assert_close(corr.stress[i], one.stress[0])
    total = engine.calculate_tensors(batch)
    saved = total.forces.clone()
    new_pos = batch.positions.clone()
    new_pos[2, 0] += 0.02
    changed = engine.calculate_tensors(batch, new_pos)
    assert batch.neighbor_rebuilds == 1
    torch.testing.assert_close(saved, total.forces)
    assert not torch.equal(changed.energy[1], total.energy[1])
    step = .003
    plus, minus = batch.positions.clone(), batch.positions.clone()
    plus[2, 0] += step
    minus[2, 0] -= step
    fd = (engine.calculate_tensors(batch, minus, d3_only=True).energy[1]
          - engine.calculate_tensors(batch, plus, d3_only=True).energy[1]) / (2*step)
    assert abs(fd - corr.forces[2, 0]) < 2e-4
    a.pbc = False
    with pytest.raises(ValueError, match="PBC"):
        engine.prepare_batch([a])
