from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from ase.vibrations.data import VibrationsData

from catpipe_engine import Engine
from catpipe_engine.freq_cli import save_result


class Harmonic:
    """Analytic force oracle with unequal masses, off-diagonal terms and one instability."""
    frequency = Engine.frequency
    batch_size = 5
    model = SimpleNamespace(z_emb=SimpleNamespace(weight=torch.empty(0, dtype=torch.float64)))

    def __init__(self):
        self.h = torch.diag(torch.arange(1., 10., dtype=torch.float64))
        self.h[0, 0] = -.6
        self.h[0, 7] = self.h[7, 0] = 1.2
        self.calls = []

    def prepare_batch(self, frames):
        return SimpleNamespace(positions=torch.tensor(np.vstack([a.positions for a in frames])))

    def calculate_tensors(self, batch, positions):
        self.calls.append(len(positions)//3)
        forces = -(positions.reshape(-1, 9) @ self.h).view(-1, 3)
        return SimpleNamespace(forces=forces)


@pytest.mark.parametrize("nfree", [2, 4])
def test_modes(tmp_path, nfree):
    a = Atoms("HCO", positions=np.eye(3), cell=[7]*3, pbc=True)
    a.set_constraint(FixAtoms(indices=[1]))
    engine = Harmonic()
    r = engine.frequency(a, nfree=nfree)
    assert (r.dofs == [0, 1, 2, 6, 7, 8]).all()
    assert sum(engine.calls) == 6*nfree and engine.calls[-1] == 6*nfree % 5
    h = engine.h.numpy()[np.ix_(r.dofs, r.dofs)]
    np.testing.assert_allclose(r.hessian, h, atol=1e-12)
    np.testing.assert_allclose(r.dynamical_matrix @ r.eigenvectors,
                               r.eigenvectors * r.eigenvalues, atol=1e-12)
    np.testing.assert_allclose(h @ r.hessian_eigenvectors,
                               r.hessian_eigenvectors * r.hessian_eigenvalues, atol=1e-12)
    vib = VibrationsData.from_2d(a, h, indices=[0,2])
    w = vib.get_frequencies()
    np.testing.assert_allclose(r.frequencies_cm1, w.real-w.imag, atol=1e-7)
    oracle = vib.get_modes(all_atoms=True)[0].real
    assert abs(np.sum(r.mode()*oracle)/np.linalg.norm(oracle)) == pytest.approx(1.)
    assert not r.mode()[1].any()
    assert not np.allclose(r.mode(), r.mode(kind="hessian"))
    info = save_result(r, tmp_path/"out", sign=-1)
    assert info["imaginary_indices"] == [0]
    np.testing.assert_allclose(np.loadtxt(tmp_path/"out/MODECAR"), -r.mode(), atol=1e-12)
    with np.load(tmp_path/"out/vibrations.npz") as saved:
        np.testing.assert_allclose(saved["eigenvectors"], r.eigenvectors)
    with pytest.raises(FileExistsError):
        r.write_modecar(tmp_path/"out/MODECAR")


def test_partial_and_stable(tmp_path):
    engine = Harmonic()
    a = Atoms("HCO", positions=np.eye(3))
    mask = np.zeros((3, 3))
    mask[2, 1] = -.02
    result = engine.frequency(a, displacement=mask, masses=[1, 12, 18])
    assert result.dofs.tolist() == [7]
    assert result.eigenvalues[0] == pytest.approx(8/18)
    assert not result.imaginary_indices.size
    save_result(result, tmp_path/"out")
    assert not (tmp_path/"out/MODECAR").exists()
    with pytest.raises(ValueError, match="No imaginary"):
        result.write_modecar(tmp_path/"MODECAR")
    result.write_modecar(tmp_path/"MODECAR", index=0)
    np.testing.assert_array_equal(np.loadtxt(tmp_path/"MODECAR").ravel(), np.eye(9)[7])


@pytest.mark.parametrize("kwargs", [dict(nfree=3), dict(batch_size=0), dict(displacement=-.1),
                                     dict(active_indices=[]), dict(active_indices=[3]),
                                     dict(active_indices=[2], fixed_indices=[2]),
                                     dict(masses=[0., 1., 2.]), dict(imaginary_threshold=-1)])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        Harmonic().frequency(Atoms("HCO"), **kwargs)


def test_four_point_cancels_cubic_force_error():
    class CubicForce(Harmonic):
        def calculate_tensors(self, batch, positions):
            return SimpleNamespace(forces=-positions**3)
    engine = CubicForce()
    a = Atoms("H", positions=[[1., 1., 1.]])
    for nfree, curvature in [(2, 3.01), (4, 3.)]:
        r = engine.frequency(a, nfree=nfree, displacement=.1)
        np.testing.assert_allclose(r.hessian, np.eye(3)*curvature, atol=1e-12)
    with pytest.raises(ValueError, match="precision"):
        engine.frequency(a, displacement=1e-20)


def test_imaginary_threshold_is_classification_only():
    engine = Harmonic()
    a = Atoms("HCO", positions=np.eye(3))
    r = engine.frequency(a, imaginary_threshold=1e4)
    assert not r.imaginary_indices.size
    assert r.frequencies_cm1[0] < 0
    assert r.eigenvalues[0] < 0


def test_auto_batch_limits():
    from catpipe_engine.frequency import _batch_limit
    gib = 1024**3
    assert _batch_limit(68, 60, 108, 7*gib) == 6
    assert _batch_limit(68, 69, 108, 7*gib) == 4
    assert _batch_limit(136, 60, 108, 7*gib) == 3
    assert _batch_limit(68, 60, 108, gib//2) == 2
    assert _batch_limit(68, 60, 108, 0) == 1
    assert _batch_limit(68, 60, 2, 7*gib) == 2
    assert _batch_limit(68, 60, 20, 7*gib) == 5


def test_auto_batch_cpu(tmp_path):
    engine = Harmonic()
    r = engine.frequency(Atoms("HCO"), batch_size="auto")
    assert engine.calls == [1] * 18
    assert save_result(r, tmp_path/"auto")["batch_size"] == 1
    fixed = engine.frequency(Atoms("HCO"), batch_size=4)
    assert fixed.batch_size == 4
    np.testing.assert_allclose(r.hessian, fixed.hessian)
