"""Fixed-cell minimum-mode following inspired by VTST 6.6.1 dimer.F."""
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .motion import motion
from .constraints import height_limit, selection


@dataclass
class DimerResult:
    structure: object
    energy: float
    forces: np.ndarray
    mode: np.ndarray
    curvature: float
    fmax: float
    steps: int
    evaluations: int
    converged: bool
    status: str
    history: list
    active_indices: np.ndarray


def _dot(a, b):
    return float(np.vdot(a, b))


def _unit(a):
    length = np.linalg.norm(a)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Expected a nonzero finite mode on active atoms")
    return a / length


def _rotate(endpoint, force, n, dr, rot_max, fn_min, fn_max):
    # The finite difference gives -H n. Always refresh the final curvature,
    # including when the rotation budget is exhausted.
    previous = direction = None
    for count in range(rot_max + 1):
        action = (endpoint(n) - force) / dr
        curvature = -_dot(action, n)
        tangent = action + curvature * n
        residual = np.linalg.norm(tangent)
        if (count == rot_max or residual <= fn_min or
                (count and np.linalg.norm(previous) < fn_max)):
            return n, curvature, float(residual), count
        search = tangent.copy()
        if previous is not None:
            denominator = _dot(previous, previous)
            if abs(_dot(tangent, previous)) <= .5 * denominator:
                search += direction * (_dot(tangent, tangent - previous) / denominator)
        search -= _dot(search, n) * n
        if _dot(search, tangent) <= 0:
            search = tangent
        previous, direction = tangent, search
        u = _unit(search)
        # Fit the curvature in the (n,u) plane from slopes at 0 and pi/4.
        trial = (n + u) / np.sqrt(2.)
        slope = _dot((endpoint(trial) - force) / dr, (u - n) / np.sqrt(2.))
        theta = .5 * np.arctan2(_dot(tangent, u), -slope)
        n = _unit(np.cos(theta) * n + np.sin(theta) * u)


def _translate(force, pairs, alpha, maxstep):
    step = force.copy()
    coeff = []
    for s, y, rho in reversed(pairs):
        coeff.append(rho * _dot(s, step))
        step -= coeff[-1] * y
    step /= alpha
    for (s, y, rho), c in zip(pairs, reversed(coeff)):
        step += s * (c - rho * _dot(y, step))
    return step * (maxstep / max(maxstep, np.linalg.norm(step, axis=1).max()))


def _validate(rot_max, steps, memory, dr, fn_min, fn_max, fmax, maxstep, alpha):
    if any(type(v) is not int or v < 0 for v in (rot_max, steps, memory)):
        raise ValueError("steps, rot_max and memory must be nonnegative integers")
    if (not np.isfinite([dr, fn_min, fn_max, fmax, maxstep, alpha]).all()
            or min(dr, fmax, maxstep, alpha) <= 0 or not 0 <= fn_min <= fn_max):
        raise ValueError("Invalid dimer controls")


def _prepare(structure, mode, active_indices, fixed_indices, fix_below=None):
    x = np.array(structure.positions, dtype=float, copy=True)
    fixed, _ = selection(structure, fixed_indices, active_indices, fix_below)
    active = np.flatnonzero(~fixed)
    if isinstance(mode, (str, Path)):
        mode = np.loadtxt(mode, ndmin=2)
    n = np.array(mode, dtype=float, copy=True)
    if n.shape != x.shape or not np.isfinite(n).all():
        raise ValueError("Expected a finite N x 3 Cartesian mode")
    n[fixed] = 0
    n = _unit(n)
    return x, n, fixed, active


def _result_structure(structure, x, fixed):
    out = structure.copy() if hasattr(structure, "copy") else copy(structure)
    out.positions = x.copy()
    if hasattr(out, "set_constraint"):
        from ase.constraints import FixAtoms
        out.set_constraint(FixAtoms(mask=fixed))
    return out


def dimer(engine, structure, mode, *, fixed_indices=(), active_indices=None,
          fix_below=None, max_height_to_fix=None, fix_mode=None,
          dr=.005, rot_max=4, fn_min=.01, fn_max=1., fmax=.03, steps=300,
          maxstep=.1, alpha=50., memory=10, optimizer="lbfgs", dt=.1, dtmax=.12, damping=.1):
    """Search with a Cartesian N x 3 direction or a headerless MODECAR file."""
    _validate(rot_max, steps, memory, dr, fn_min, fn_max, fmax, maxstep, alpha)
    height = height_limit(fix_below, max_height_to_fix, fix_mode)
    x, n, fixed, active = _prepare(structure, mode, active_indices, fixed_indices, height)
    motion(optimizer, dt, dtmax, damping)
    velocity = np.zeros_like(x)
    delta, mix, good = dt, .1, 0
    batch = engine.prepare_batch([structure])
    evaluations = 0

    def evaluate(pos):
        nonlocal evaluations
        coords = torch.as_tensor(pos, dtype=batch.positions.dtype, device=batch.positions.device)
        pred = engine.calculate_tensors(batch, coords)
        evaluations += 1
        raw = pred.forces.detach().cpu().numpy().astype(float)
        energy = float(pred.energy[0])
        if not np.isfinite(energy) or not np.isfinite(raw).all():
            raise FloatingPointError("Nonfinite Dimer energy or forces")
        return energy, raw, np.where(fixed[:, None], 0., raw)

    def endpoint(axis):
        return evaluate(x + dr * axis)[2]

    history, pairs = [], []
    last = None
    status = "step_limit"
    for step in range(steps + 1):
        energy, raw, force = evaluate(x)
        n, curvature, residual, rotations = _rotate(endpoint, force, n, dr, rot_max, fn_min, fn_max)
        peak = float(np.linalg.norm(force, axis=1).max())
        history.append(dict(step=step, energy=energy, fmax=peak, curvature=curvature,
                            rotational_force=residual, rotations=rotations, evaluations=evaluations))
        if peak <= fmax and curvature < 0:
            status = "converged"
            break
        if step == steps:
            break
        along = _dot(force, n) * n
        effective = force - 2 * along if curvature < 0 else -along
        if optimizer == "lbfgs" and last is not None and memory:
            old_x, old_force, old_curvature = last
            s, y = x - old_x, old_force - effective
            sy = _dot(s, y)
            if (old_curvature < 0) != (curvature < 0) or sy <= 1.e-14:
                pairs.clear()
            else:
                pairs.append((s, y, 1. / sy))
                pairs = pairs[-memory:]
        if optimizer == "lbfgs":
            trial = x + _translate(effective, pairs, alpha, maxstep)
        else:
            reset = last is None or (last[2] < 0) != (curvature < 0)
            if reset:
                velocity.fill(0.)
                delta, mix, good = dt, .1, 0
            power = _dot(velocity, effective)
            ff = _dot(effective, effective)
            if optimizer == "damped":
                velocity = ((1-.5*damping)*velocity + dt*effective)/(1+.5*damping)
            elif optimizer == "fire":
                if power > 0 and ff > 0:
                    velocity = ((1-mix)*velocity +
                                mix*np.sqrt(_dot(velocity, velocity)/ff)*effective)
                    good += 1
                    if good > 5:
                        delta, mix = min(dtmax, delta*1.1), mix*.99
                elif not reset:
                    delta, mix, good = delta*.5, .1, 0
                    velocity.fill(0.)
                velocity += delta*effective
            else:
                proj = power/ff if optimizer == "quickmin" and power > 0 and ff > 0 else 0.
                velocity = (dt+proj)*effective
            scale = maxstep/max(maxstep, delta*np.linalg.norm(velocity, axis=1).max())
            trial = x + delta*scale*velocity
            if optimizer == "damped":
                velocity *= scale
        last = x, effective, curvature
        if np.array_equal(trial, x):
            status = "stalled"
            break
        x = trial

    out = _result_structure(structure, x, fixed)
    return DimerResult(out, energy, raw, n, curvature, peak, step, evaluations,
                       status == "converged", status, history, active)
