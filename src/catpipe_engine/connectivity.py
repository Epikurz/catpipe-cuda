"""Follow the two signs of a Cartesian mode and compare atom-mapped endpoints."""
from dataclasses import dataclass, field

import numpy as np

from .dimer import DimerResult, _prepare, _result_structure
from .frequency import FrequencyResult
from .constraints import _indices, height_limit, selection
from .relax import Relaxation


@dataclass
class Endpoint:
    sign: int
    structure: object
    relaxation: Relaxation
    drop: float  # TS energy minus relaxed endpoint energy, eV


@dataclass
class ConnectivityResult:
    status: str
    energy: float
    fmax: float
    active_indices: np.ndarray
    match_indices: np.ndarray
    mode: np.ndarray | None = None
    frequency: FrequencyResult | None = None
    plus: Endpoint | None = None
    minus: Endpoint | None = None
    initial: Endpoint | None = None
    final: Endpoint | None = None
    distances: dict = field(default_factory=dict)

    @property
    def connected(self):
        return self.status == "connected"

    @property
    def barrier(self):
        return self.initial.drop if self.connected else None

    @property
    def reverse_barrier(self):
        return self.final.drop if self.connected else None


def _check_reference(ts, ref):
    if (not np.array_equal(ts.numbers, ref.numbers)
            or not np.array_equal(np.broadcast_to(ts.pbc, (3,)), np.broadcast_to(ref.pbc, (3,)))
            or np.shape(ref.cell) != (3, 3)
            or not np.allclose(ts.cell, ref.cell, rtol=0, atol=1.e-6)
            or np.shape(ref.positions) != np.shape(ts.positions)
            or not np.isfinite(ref.positions).all()):
        raise ValueError("Expected finite endpoints with matching atom order, cell and PBC")


def _distance(a, b, indices):
    dx = np.asarray(a.positions)[indices] - np.asarray(b.positions)[indices]
    pbc = np.broadcast_to(a.pbc, (3,))
    cell = np.asarray(a.cell)
    if pbc.any():
        if np.array_equal(cell, np.diag(cell.diagonal())) and (cell.diagonal() > 0).all():
            dx = dx - np.rint(dx/cell.diagonal())*cell.diagonal()*pbc
        else:
            from ase.geometry import find_mic
            dx = find_mic(dx, cell, pbc)[0]
    d = np.linalg.norm(dx, axis=1)
    return dict(max_A=float(d.max()), rms_A=float(np.sqrt(np.mean(d*d))))


def _classify(result, initial, final, tolerance, min_drop):
    plus, minus = result.plus, result.minus
    dist = result.distances

    def matches(label, a, b):
        dist[label] = _distance(a, b, result.match_indices)
        return dist[label]["max_A"] <= tolerance

    same = matches("plus_minus", plus.structure, minus.structure)
    if initial is not None:
        refs_same = matches("initial_final", initial, final)
        pi = matches("plus_initial", plus.structure, initial)
        pf = matches("plus_final", plus.structure, final)
        mi = matches("minus_initial", minus.structure, initial)
        mf = matches("minus_final", minus.structure, final)
    if not (plus.relaxation.converged and minus.relaxation.converged):
        return "unconverged"
    if min(plus.drop, minus.drop) <= min_drop:
        return "not_downhill"
    if same:
        return "same_endpoint"
    if initial is None:
        return "distinct"
    if refs_same or (pi and pf) or (mi and mf):
        return "ambiguous"
    if pi and mf:
        result.initial, result.final = plus, minus
    elif mi and pf:
        result.initial, result.final = minus, plus
    else:
        return "mismatch"
    return "connected"


def connectivity(engine, ts, mode=None, *, initial=None, final=None, displacement=.15,
                 fixed_indices=(), active_indices=None, match_indices=None,
                 fix_below=None, max_height_to_fix=None, fix_mode=None,
                 tolerance=.2, min_drop=0., ts_fmax=.05, fmax=.02, steps=600,
                 maxstep=.15, batch_size=2, delta=.01, nfree=2, imaginary_threshold=10.,
                 _defer=False):
    """Test local downhill connectivity. A raw mode bypasses the frequency check.

    Optional initial/final are already atom-mapped references. The displacement
    is the norm of a full Cartesian perturbation, not a per-atom displacement.
    """
    if isinstance(ts, DimerResult):
        if not ts.converged:
            raise ValueError("Cannot verify an unconverged Dimer result")
        if active_indices is None:
            active_indices = ts.active_indices
        ts = ts.structure
    if (initial is None) != (final is None):
        raise ValueError("Supply both initial and final references or neither")
    if (not all(np.isfinite(v) and v > 0 for v in (tolerance, displacement, ts_fmax, fmax, maxstep))
            or not all(np.isfinite(v) and v >= 0 for v in (min_drop, imaginary_threshold))
            or type(steps) is not int or not 0 <= steps <= 10**6
            or type(batch_size) is not int or batch_size not in (1, 2)):
        raise ValueError("Invalid connectivity controls")
    if initial is not None:
        for ref in (initial, final):
            _check_reference(ts, ref)
    height = height_limit(fix_below, max_height_to_fix, fix_mode)
    mask, _ = selection(ts, fixed_indices, active_indices, height)
    active = np.flatnonzero(~mask)
    dofs = np.flatnonzero(np.repeat(~mask, 3))
    match = active if match_indices is None else _indices(match_indices, len(ts.numbers), "match")
    if not len(match) or not np.isin(match, active).all():
        raise ValueError("Match indices must be a nonempty subset of active atoms")
    pred = engine.calculate(ts)
    peak = float(np.linalg.norm(pred.forces[active], axis=1).max())
    result = ConnectivityResult("not_stationary", float(pred.energy), peak, active, match)
    if peak > ts_fmax:
        return result
    if mode is None:
        mode = engine.frequency(ts, active_indices=active, displacement=delta, nfree=nfree,
                                imaginary_threshold=imaginary_threshold, batch_size="auto")
    if isinstance(mode, FrequencyResult):
        if (not np.array_equal(mode.numbers, ts.numbers)
                or not np.allclose(mode.positions, ts.positions, atol=1.e-6, rtol=0)
                or not np.allclose(mode.cell, ts.cell, atol=1.e-6, rtol=0)
                or not np.isin(mode.dofs, dofs).all()):
            raise ValueError("Frequency result does not match the center or active coordinates")
        if not np.isfinite(mode.frequencies_cm1).all():
            raise ValueError("Nonfinite frequencies")
        result.frequency = mode
        negative = np.flatnonzero(mode.frequencies_cm1 < -imaginary_threshold)
        if len(negative) != 1:
            result.status = "not_first_order"
            return result
        mode = mode.mode(int(negative[0]))
    x, axis, fixed, _ = _prepare(ts, mode, active, ())
    result.mode = axis
    trials = [_result_structure(ts, x + sign*displacement*axis, fixed) for sign in (1,-1)]

    def finish(relaxed):
        result.plus, result.minus = [
            Endpoint(sign, _result_structure(ts, r.positions, fixed), r, float(pred.energy-r.energy))
            for sign, r in zip((1,-1), relaxed, strict=True)
        ]
        result.status = _classify(result, initial, final, tolerance, min_drop)
        return result

    if _defer:
        # Each displaced ASE frame already carries its own FixAtoms mask.
        return ("downhill", trials, steps, fmax, maxstep), finish
    return finish(engine.optimize(trials, fixed_indices=np.flatnonzero(fixed), fmax=fmax,
                                  steps=steps, maxstep=maxstep, batch_size=batch_size))
