from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from catpipe_engine import Engine, Structure


class Saddle:
    dimer = Engine.dimer
    frequency = Engine.frequency
    batch_size = 2
    model = SimpleNamespace(z_emb=SimpleNamespace(weight=torch.empty(0, dtype=torch.float64)))

    def prepare_batch(self, frames):
        return SimpleNamespace(positions=torch.tensor(np.vstack([a.positions for a in frames])))

    def calculate_tensors(self, batch, positions):
        h = positions.new_tensor([-2., 3., 5.])
        return SimpleNamespace(forces=-positions*h,
                               energy=(positions.square()*h).sum(1)/2)


def test_rotation_translation_and_verify(tmp_path):
    a = Atoms("HH", positions=[[1., 2., 3.], [.4, -.3, .1]])
    a.set_constraint(FixAtoms(indices=[0]))
    file = tmp_path/"MODECAR"
    np.savetxt(file, [[1, 1, 1], [1, 1, 0]])
    result = Saddle().dimer(a, file, fmax=1.e-7, alpha=4.)
    assert result.converged and result.curvature == pytest.approx(-2.)
    assert result.history[0]["rotations"] == 1
    assert result.steps >= 4
    np.testing.assert_allclose(result.mode, [[0, 0, 0], [1, 0, 0]], atol=1e-10)
    np.testing.assert_allclose(result.structure.positions[1], 0, atol=1e-7)
    np.testing.assert_array_equal(result.structure.positions[0], a.positions[0])
    np.testing.assert_array_equal(a.positions[1], [.4, -.3, .1])
    np.testing.assert_allclose(result.forces[0], [2., -6., -15.])
    v = Saddle().frequency(result.structure)
    assert v.imaginary_indices.tolist() == [0]
    assert abs(np.vdot(v.mode(kind="hessian"), result.mode)) == pytest.approx(1.)


def test_positive_curvature_and_step_limit():
    a = Structure(np.array([1]), np.zeros((1, 3)), np.eye(3))
    r = Saddle().dimer(a, [[0, 1, 0]])
    assert not r.converged and r.status == "stalled" and r.curvature > 0
    a.positions[0] = [.2, .3, .4]
    r = Saddle().dimer(a, [[1, 0, 0]], steps=0)
    assert not r.converged and r.status == "step_limit" and r.evaluations == 2
    r = Saddle().dimer(a, [[0, 1, 0]], steps=1, alpha=1., maxstep=.05)
    np.testing.assert_allclose(r.structure.positions, [[.2, .35, .4]])


@pytest.mark.parametrize("options", [dict(dr=0), dict(rot_max=-1), dict(fmax=np.inf),
                                     dict(fn_min=2), dict(fixed_indices=[0]), dict(steps=-1)])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        Saddle().dimer(Atoms("HH"), [[1, 0, 0], [0, 0, 0]], **options)


@pytest.mark.parametrize("optimizer", ["fire", "quickmin", "sd", "damped"])
def test_reference_motion(optimizer):
    a = Atoms("H", positions=[[.2, .1, .1]])
    r = Saddle().dimer(a, [[1,0,0]], optimizer=optimizer, dt=.1, damping=.3,
                       steps=400, fmax=.002)
    assert r.converged and r.fmax <= .002
