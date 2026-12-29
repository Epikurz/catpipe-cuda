from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from catpipe_engine import Engine, FrequencyResult, Relaxation


def frame(x):
    a = Atoms("CO", positions=[[1., 0., 0.], [x, 0., 0.]], cell=[10.]*3, pbc=True)
    a.set_constraint(FixAtoms(indices=[0]))
    return a


class Wells:
    connectivity = Engine.connectivity

    def __init__(self):
        self.called = False
        self.center_force = 0.
        self.freqs = [-200., 120., 250.]
        self.same = False

    def calculate(self, ts):
        return SimpleNamespace(energy=0., forces=np.array([[99., 0., 0.], [self.center_force, 0., 0.]]))

    def frequency(self, ts, **options):
        assert options["active_indices"].tolist() == [1]
        return FrequencyResult(ts.numbers, ts.positions.copy(), np.asarray(ts.cell), np.ones(2),
                               np.arange(3,6), np.ones(3)*.01, 2, np.eye(3), 0., np.eye(3),
                               np.array([-1.,1.,2.]), np.eye(3), np.array(self.freqs),
                               np.ones(3), np.eye(3), 10., 2)

    def optimize(self, trials, **options):
        self.called = True
        assert len(trials) == 2
        assert list(options["fixed_indices"]) == [0]
        results = []
        for a in trials:
            assert a.positions[0,0] == 1.
            assert abs(a.positions[1,0]-5.) == pytest.approx(.15)
            right = self.same or a.positions[1,0] > 5.
            results.append(Relaxation(frame(6. if right else 4.).positions, -1. if right else -2.,
                                      np.zeros((2,3)), 0., 1, 2, options["steps"] > 0))
        return results


def test_connectivity_sign_and_mapping(tmp_path):
    e = Wells()
    ts = frame(5.)
    a, b = frame(14.), frame(6.)
    r = e.connectivity(ts, initial=a, final=b)
    assert r.connected and r.initial is r.minus and r.final is r.plus
    assert r.barrier == 2. and r.reverse_barrier == 1.
    assert r.distances["minus_initial"]["max_A"] == pytest.approx(0.)
    assert ts.positions[1,0] == 5.
    direction = -3.*r.mode
    direction[0] = 7.
    path = tmp_path/"MODECAR"
    np.savetxt(path, direction)
    flip = e.connectivity(ts, path, initial=a, final=b)
    assert flip.connected and flip.initial.sign == 1 and flip.frequency is None
    assert flip.mode[0,0] == 0.
    reverse = e.connectivity(ts, r.frequency, initial=b, final=a)
    assert reverse.barrier == 1. and reverse.reverse_barrier == 2.
    with pytest.raises(ValueError, match="center"):
        e.connectivity(frame(5.1), r.frequency)


def test_unverified_and_failures():
    e = Wells()
    ts = frame(5.)
    for options, status in [
        ({}, "distinct"),
        (dict(steps=0), "unconverged"),
        (dict(min_drop=1.), "not_downhill"),
        (dict(initial=frame(4), final=frame(8)), "mismatch"),
        (dict(initial=frame(4), final=frame(4)), "ambiguous"),
    ]:
        r = e.connectivity(ts, **options)
        assert r.status == status and not r.connected
        assert r.barrier is None and r.reverse_barrier is None
    e.same = True
    assert e.connectivity(ts).status == "same_endpoint"


def test_stationary_and_first_order():
    e = Wells()
    e.center_force = .1
    assert e.connectivity(frame(5)).status == "not_stationary"
    e.center_force = 0.
    for values in ([-9., 10., 20.], [-400., -11., 10.]):
        e.freqs = values
        assert e.connectivity(frame(5)).status == "not_first_order"
    assert not e.called
    e.freqs = [-400., -9., 10.]
    assert e.connectivity(frame(5)).status == "distinct"


@pytest.mark.parametrize("options", [
    dict(initial=frame(4)), dict(tolerance=0.), dict(batch_size=3), dict(match_indices=[0]),
    dict(steps=-1), dict(displacement=np.nan), dict(mode=[[1,0,0],[0,0,0]]),
])
def test_invalid(options):
    with pytest.raises(ValueError):
        Wells().connectivity(frame(5), **options)


def test_triclinic_and_wrong_species():
    a, b, ts = frame(4), frame(6), frame(5)
    for x in (a,b,ts):
        x.cell[1,0] = 3.
    a.positions[1] += a.cell[1]
    assert Wells().connectivity(ts, initial=a, final=b).connected
    b.numbers[1] = 1
    with pytest.raises(ValueError, match="matching"):
        Wells().connectivity(ts, initial=a, final=b)


def test_dimer_input():
    from catpipe_engine import DimerResult

    ts = DimerResult(frame(5.), 0., np.zeros((2,3)), np.ones((2,3)), -1.,
                     0., 1, 2, True, "converged", [], np.array([1]))
    assert Wells().connectivity(ts, initial=frame(4), final=frame(6)).connected
    ts.converged = False
    with pytest.raises(ValueError, match="unconverged"):
        Wells().connectivity(ts)


def test_deferred_downhill_keeps_atom_masks_and_signs():
    from catpipe_engine.auto_ts import _drive, AutoTSResult
    wells = Wells()
    seen = []

    def optimize(trials, **kw):
        assert kw == dict(steps=600, fmax=.02, maxstep=.15, batch_size=4)
        assert all(a.constraints[0].get_indices().tolist() == [0] for a in trials)
        seen.append(len(trials))
        return [r for i in (0, 2)
                for r in wells.optimize(trials[i:i+2], steps=600, fixed_indices=[0])]

    def job(reverse):
        a, b = frame(4.), frame(6.)
        request, finish = wells.connectivity(frame(5.), initial=b if reverse else a,
                                             final=a if reverse else b, _defer=True)
        relaxed, share = yield request
        assert share >= 0
        return AutoTSResult(connectivity=finish(relaxed))

    results = _drive(SimpleNamespace(optimize=optimize), [job(False), job(True)], 2)
    assert seen == [4]
    assert [r.connectivity.barrier for r in results] == [2., 1.]
