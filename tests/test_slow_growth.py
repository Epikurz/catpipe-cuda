from types import SimpleNamespace
import os

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from catpipe_engine.slow_growth import slow_growth, KB, ACC
from catpipe_engine.growth_cli import save_result


class Spring:
    def __init__(self, k=2):
        self.k = k

    def calculate(self, atoms):
        d = atoms.positions[1]-atoms.positions[0]
        return SimpleNamespace(energy=.5*self.k*(d@d), forces=self.k*np.array([d,-d]))


def system(q=1):
    return Atoms("FeH", positions=[[0,0,1],[0,0,1+q]], cell=[10,10,14], pbc=True)


def run(a, **kwargs):
    return slow_growth(Spring(), a, group=[1], reference=[0], backend="reference",
                       **dict(dict(end=2., steps=10, equil=0, temperature=0), **kwargs))


@pytest.mark.parametrize("coord", ["height","distance","vertical"])
@pytest.mark.parametrize("windows", [0, 6])
def test_harmonic_sign_and_frozen(coord, windows):
    opts = dict(coordinate=coord, fixed_indices=[0], windows=windows, samples=3, stride=4)
    fwd = run(system(), **opts)
    back = run(system(2), end=1., **opts)
    assert np.allclose(fwd.profile[0], fwd.profile_q**2-1)
    assert back.profile[0,-1] == pytest.approx(-3.)
    assert np.all(fwd.frames[:,:,0] == [0,0,1])
    assert fwd.frame_steps[-1] == len(fwd.target)-1
    assert fwd.summary().get("apparent_adsorption_eV") is None
    if windows:
        assert not fwd.summary()["interior_peak"]


def test_radial_metric_and_moving_reference():
    r = run(system(), coordinate="distance", windows=3, samples=10, temperature=300)
    assert np.allclose(r.profile_gradient[0], 2*r.profile_q-2*KB*300/r.profile_q)
    assert abs(r.error).max() < 1e-12


def test_moving_reference_and_vertical():
    r = run(system(), coordinate="vertical", stride=1, replicas=2, temperature=300)
    dr = np.diff(r.frames, axis=2)
    assert np.allclose(dr[:,:,:,:2], 0)
    assert not np.allclose(r.frames[0], r.frames[1])
    r = run(system(), coordinate="vertical", stride=1)
    assert np.allclose(r.frames[0].transpose(0,2,1) @ system().get_masses(),
                       system().positions.T @ system().get_masses())


def test_timestep_convergence():
    # Unconstrained lateral component evolves as a harmonic oscillator.
    a = system()
    a.positions[1,0] = 1.
    exact = np.cos(8*np.sqrt(2*ACC/a.get_masses()[1]))
    errors = [abs(run(a, fixed_indices=[0], friction=0, dt=8/n,
                      steps=n).frames[0,-1,1,0]-exact) for n in (8,16,32)]
    assert errors[0] > 3.9*errors[1] > 3.9**2*errors[2]


def test_periodic_output(tmp_path):
    a = system()
    a.positions[1,2] -= 14
    r = run(a, fixed_indices=[0], stride=3)
    assert r.profile_q[0] == pytest.approx(1)
    out = tmp_path/"out"
    save_result(r, a, out, {}, [0,1])
    assert np.allclose(read(out/"trajectory_0.extxyz").positions,r.frames[0,-1])
    with pytest.raises(FileExistsError):
        save_result(r, a, out, {})


@pytest.mark.parametrize("bad", [dict(windows=1),dict(end=-1),dict(dt=0),
                                 dict(fixed_indices=[1]),dict(end=5,coordinate="distance")])
def test_invalid(bad):
    with pytest.raises(ValueError):
        run(system(), **bad)


@pytest.mark.skipif(not os.environ.get("CC_GROWTH_MODEL"), reason="needs model and CUDA")
@pytest.mark.parametrize("coordinate", ["height", "vertical", "distance"])
def test_gpu(coordinate):
    from catpipe_engine import Engine
    engine = Engine(os.environ["CC_GROWTH_MODEL"], d3=True)
    a = read(os.environ["CC_GROWTH_STRUCTURE"])
    opts = dict(group=[56], reference=[34], end=2., steps=5, windows=3, samples=2,
                equil=2, friction=0, replicas=2, coordinate=coordinate, stride=3,
                fix_below=.3, fix_mode="percent")
    gpu = engine.slow_growth(a, **opts)
    ref = engine.slow_growth(a, backend="reference", **opts)
    assert np.allclose(gpu.frames, ref.frames, atol=2e-6, rtol=0)
    assert np.allclose(gpu.profile, ref.profile, atol=1e-4, rtol=0)
    assert np.all(gpu.frames[:,:,gpu.fixed] == a.positions[gpu.fixed])


def test_window_barriers_and_reverse():
    class DoubleWell:
        def calculate(self, a):
            z = a.positions[1,2]-a.positions[0,2]-2
            f = [0.,0.,4*z*(1-z*z)]
            return SimpleNamespace(energy=(1-z*z)**2, forces=np.array([[0.,0.,0.],f]))

    for start, end in [(1,3), (3,1)]:
        result = slow_growth(DoubleWell(), system(start), group=[1], reference=[0],
                             fixed_indices=[0], end=end, windows=101, steps=1,
                             equil=0, samples=1, backend="reference", temperature=0.)
        info = result.summary()
        assert info["peak_q_A"] == pytest.approx(2)
        assert info["apparent_adsorption_eV"] == pytest.approx(1., abs=.001)
        assert info["apparent_desorption_eV"] == pytest.approx(1., abs=.001)
