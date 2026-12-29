"""Atom-mapped interpolation and GPU image-dependent pair potential."""
from copy import copy
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from .constraints import _indices, height_limit, selection
from .dimer import _result_structure


@dataclass
class PreparedPath:
    images: list
    active_indices: np.ndarray
    mapping: np.ndarray  # final atom index for each initial atom
    report: dict


def _geometry(a):
    """Rows are lattice, dual vectors, then neighboring reduced translations."""
    pbc = np.broadcast_to(a.pbc, (3,))
    cell = np.asarray(a.cell, dtype=float)
    if cell.shape != (3,3) or not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-10:
        raise ValueError("Expected finite, nonsingular cell")
    extra = np.empty((0,3))
    if pbc.any() and not np.allclose(cell@cell.T, np.diag(np.diag(cell@cell.T)), atol=1e-12):
        from ase.geometry import minkowski_reduce
        cell = np.asarray(minkowski_reduce(cell, pbc=pbc)[0])
        shifts = list(product(*[(-1,0,1) if flag else (0,) for flag in pbc]))
        extra = np.array([s for s in shifts if any(s)])@cell
    dual = np.zeros((3,3))
    if pbc.any():
        dual[pbc] = np.linalg.pinv(cell[pbc]).T
    return np.vstack((cell, dual, extra))


def _mic(dx, geom):
    r = dx-np.rint(dx@geom[3:6].T)@geom[:3]
    best = r
    for shift in geom[6:]:
        v = r+shift
        best = np.where((np.sum(v*v, axis=-1)<np.sum(best*best, axis=-1))[...,None], v, best)
    return best


def _map(a, b, geom, mapping, protected, fixed):
    n = len(a.numbers)
    identity = np.arange(n)
    lock = fixed.copy()
    lock[_indices(protected, n, "protected indices")] = True
    za, zb = np.asarray(a.numbers), np.asarray(b.numbers)
    if not np.array_equal(np.sort(za), np.sort(zb)):
        raise ValueError("Endpoint element counts differ")
    xa, xb = np.asarray(a.positions), np.asarray(b.positions)
    if xa.shape != (n,3) or xb.shape != (n,3) or not np.isfinite([xa,xb]).all():
        raise ValueError("Invalid endpoint coordinates")
    info = {}
    if isinstance(mapping, str):
        if mapping not in ("identity", "validate", "hungarian"):
            raise ValueError("Expected identity, validate, hungarian or an index permutation")
        order = identity.copy()
        if mapping != "identity":
            from scipy.optimize import linear_sum_assignment
            if not np.array_equal(za[lock], zb[lock]):
                raise ValueError("Protected atoms have different elements")
            for z in np.unique(za[~lock]):
                ia = np.flatnonzero((za==z) & ~lock)
                ib = np.flatnonzero((zb==z) & ~lock)
                cost = np.linalg.norm(_mic(xa[ia,None]-xb[ib], geom), axis=-1)
                rows, cols = linear_sum_assignment(cost)
                order[ia[rows]] = ib[cols]
            info["candidate"] = order.tolist()
            info["candidate_sum_A"] = float(np.linalg.norm(_mic(xa-xb[order],geom),axis=1).sum())
            if mapping == "validate":
                order = identity
    else:
        order = _indices(mapping, n, "mapping")
        if len(order)!=n or not np.array_equal(order[lock], identity[lock]):
            raise ValueError("Mapping must cover all atoms and preserve fixed and protected indices")
    if not np.array_equal(za, zb[order]):
        raise ValueError("Mapping does not preserve element identity")
    distances = np.linalg.norm(_mic(xb[order]-xa,geom),axis=1)
    info.update(mapping=order.tolist(), sum_A=float(distances.sum()), max_A=float(distances.max()))
    if np.array_equal(order, identity):
        return b, order, info
    if hasattr(b, "constraints"):
        return b[order], order, info
    out = copy(b)
    out.numbers, out.positions = zb[order], xb[order]
    return out, order, info


def _distances(dx, geom):
    """Exact MIC lengths, avoiding full vector arrays for unlikely translations."""
    if len(geom)==6 or dx.size < 1024:
        return np.linalg.norm(_mic(dx,geom),axis=-1)
    flat = dx.reshape(-1,3)
    r = flat - np.rint(flat @ geom[3:6].T) @ geom[:3]
    best = np.sum(r*r,axis=1)
    # A translated vector beats r only if 2 r.s + s.s < 0. Recompute
    # candidate lengths directly, including ties near the cell boundary.
    for shift in geom[6:]:
        norm2 = shift @ shift
        ids = np.flatnonzero(r @ shift <= (-.5+1e-12)*norm2)
        if len(ids):
            v = r[ids] + shift
            best[ids] = np.minimum(best[ids],np.sum(v*v,axis=1))
    return np.sqrt(best).reshape(dx.shape[:-1])


def _pairs(x, geom):
    return _distances(x[:,None]-x[None,:], geom)


def _inspect(xyz, geom, threshold):
    i, j = np.triu_indices(xyz.shape[1], 1)
    count = 0
    closest = None
    for frame, x in enumerate(xyz):
        if not len(i):
            break
        dist = _distances(x[i]-x[j],geom)
        k = dist.argmin()
        if closest is None or dist[k] < closest["distance_A"]:
            closest = dict(image=frame, pair=[int(i[k]),int(j[k])], distance_A=float(dist[k]))
        count += int((dist < threshold).sum())
    return dict(closest=closest, collisions=count)


def _seed(xyz, geom, fixed, threshold):
    # A perfectly collinear exchange has no transverse force. Break the
    # symmetry perpendicular to the relative motion before evaluating 1/r^4.
    for x in xyz[1:-1]:
        i, j = np.where(np.triu(_pairs(x,geom) < threshold, 1))
        for a,b in zip(i,j):
            if fixed[a] and fixed[b]:
                raise ValueError("Overlapping fixed atoms")
            dv = xyz[-1,a]-xyz[0,a] - (xyz[-1,b]-xyz[0,b])
            if np.linalg.norm(dv) < 1e-10:
                dv = np.array([1.,0.,0.])
            v = np.cross(dv, np.eye(3)[abs(dv).argmin()])
            if np.dot(v, _mic(x[a]-x[b], geom)) < 0:
                v = -v
            v *= threshold/np.linalg.norm(v)
            if not fixed[a]:
                x[a] += v if fixed[b] else .5*v
            if not fixed[b]:
                x[b] -= v if fixed[a] else .5*v


def prepare_path(engine, initial, final=None, *, n_images=None, fixed_indices=(), active_indices=None,
                 fix_below=None, max_height_to_fix=None, fix_mode=None, mic=True, mapping="identity",
                 protected_indices=(), interpolation="linear", min_distance=.6,
                 idpp_steps=300, idpp_fmax=.05, idpp_spring=1.):
    """Build and check a band. Reject unresolved collisions before model inference."""
    from .neb import _band, _solve

    engine.last_idpp = None
    if interpolation not in ("linear", "idpp", "auto"):
        raise ValueError("Expected linear, idpp or auto interpolation")
    if (type(idpp_steps) is not int or not 1 <= idpp_steps <= 10**6
            or not all(np.isfinite(v) and v>0 for v in (min_distance,idpp_fmax,idpp_spring))):
        raise ValueError("Invalid IDPP or distance controls")
    fixed_indices = list(fixed_indices)
    active_indices = None if active_indices is None else list(active_indices)
    height = height_limit(fix_below, max_height_to_fix, fix_mode)
    if final is None:
        initial = list(initial)
        if len(initial)<3 or not isinstance(mapping,str) or mapping != "identity":
            raise ValueError("Explicit bands require at least three images in identity order")
        a = initial[0]
    else:
        a = initial
    if not 1 <= len(a.numbers) <= 1024:
        raise ValueError("Expected 1 to 1024 atoms")
    geom = _geometry(a)
    mask, _ = selection(a, fixed_indices, active_indices, height)
    mapped, order, info = _map(a, final if final is not None else initial[-1],
                               geom, mapping, protected_indices, mask)
    first, path, fixed = _band(initial, mapped if final is not None else None,
                               n_images, fixed_indices, active_indices, mic, height)
    before = _inspect(path, geom, min_distance)
    info.update(before=before, min_distance_A=float(min_distance),
                mapping_mode=mapping if isinstance(mapping, str) else "explicit",
                interpolation="linear" if final is not None else "provided")
    if before["collisions"] and _inspect(path[[0,-1]],geom,min_distance)["collisions"]:
        raise ValueError("Endpoint collision below min_distance")
    if interpolation == "idpp" or (interpolation == "auto" and before["collisions"]):
        dev = engine.solver_device
        if dev.type != "cuda":
            raise ValueError("IDPP requires a CUDA device")
        targets = np.stack([_pairs(path[i], geom) for i in (0,-1)], axis=-1)
        if before["collisions"]:
            _seed(path, geom, fixed, min_distance)
        m = len(path)-2
        with torch.cuda.device(dev):
            stream = engine._solver_stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                params = tuple(torch.tensor(v, device=dev, dtype=torch.float64).contiguous()
                               for v in (targets, geom))
                values = _solve(engine, None, path, fixed, (0.,0.), 0, m, stream,
                                idpp_steps,-1,idpp_spring,idpp_fmax,.03,.12,.05,4,0,.3,
                                idpp=params)
        path, _, _, _, _, log = values
        info.update(interpolation="idpp", **engine.last_idpp, steps=len(log)-1, fmax=float(log[-1,0]),
                    converged=bool(log[-1,0]<=idpp_fmax))
    info["after"] = _inspect(path,geom,min_distance) if info["interpolation"]=="idpp" else before
    if info["after"]["collisions"]:
        raise ValueError(f"Unresolved path collision: {info['after']['closest']}")
    images = [_result_structure(first,x,fixed) for x in path]
    return PreparedPath(images, np.flatnonzero(~fixed), order, info)
