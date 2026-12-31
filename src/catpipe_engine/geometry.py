"""FP64 batched geometry and stable CatPipe deduplication, independent of HPNN."""
from functools import lru_cache
from itertools import product

import numpy as np
import torch


@lru_cache(maxsize=128)
def _basis(cell, pbc):
    """Project onto the periodic subspace, including cells missing a vacuum vector."""
    from ase.geometry import minkowski_reduce
    cell = np.array(cell).reshape(3, 3)
    axes = cell[list(pbc)]
    if np.linalg.matrix_rank(axes) != len(axes):
        raise ValueError("Dependent periodic cell vectors")
    gram = axes @ axes.T
    orthogonal = np.allclose(gram, np.diag(gram.diagonal()), atol=1e-14, rtol=0)
    if not orthogonal:
        reduced, _ = minkowski_reduce(cell, pbc=pbc)
        axes = np.asarray(reduced)[list(pbc)]
    shifts = [] if orthogonal else [s for s in product((-1, 0, 1), repeat=len(axes)) if any(s)]
    return axes, np.linalg.pinv(axes), np.asarray(shifts).reshape(-1, len(axes)) @ axes


def _frame(a, fingerprint):
    from ase.data import atomic_numbers
    if hasattr(a, "numbers"):
        cell = np.asarray(a.cell, dtype=float)
        x = np.asarray(a.positions, dtype=float)
        z = np.asarray(a.numbers)
        pbc = tuple(np.broadcast_to(a.pbc, (3,)).astype(bool).tolist())
        if fingerprint:
            if np.linalg.matrix_rank(cell) != 3:
                raise ValueError("CatPipe fingerprints require a full cell")
            x = x @ np.linalg.inv(cell)
    else:
        cell = np.asarray(a.D2C, dtype=float)
        x = np.asarray([r[:3] for r in a.all], dtype=float)
        z = np.asarray([atomic_numbers[r[3]] for r in a.all])
        pbc = (True, True, False)
        if not fingerprint:
            x = x @ cell
    if (not len(z) or x.shape != (len(z), 3) or cell.shape != (3, 3)
            or not np.isfinite(x).all() or not np.isfinite(cell).all()):
        raise ValueError("Invalid cell or coordinates")
    return tuple(z.tolist()), tuple(cell.ravel()), pbc, x


def _device(request, work):
    if request == "auto":
        return "cuda" if work >= 49152 and torch.cuda.is_available() else "cpu"
    device = torch.device(request)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected auto, cpu, cuda or cuda:N")
    return str(device)


def _compute(coords, key, mode, factor, device):
    z, cell, pbc = key
    n = len(z)
    gpu = device != "cpu"
    def array(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64) if gpu else np.asarray(x)
    def norm(x):
        return torch.linalg.vector_norm(x, dim=-1) if gpu else np.linalg.norm(x, axis=-1)
    x = array(coords)
    if mode == "fingerprints":
        # CatPipe dist3d wraps each fractional component independently, even
        # for slabs. Half-cell ties retain their original sign in skew cells.
        x = x % 1.
        delta = x[:, :, None] - x[:, None, :]
        delta -= delta.round()
        means = norm(delta @ array(np.reshape(cell, (3, 3)))).mean(-1)
        groups = []
        for s in dict.fromkeys(z):
            group = means[:, [i for i, v in enumerate(z) if v == s]]
            groups.append(group.sort(-1).values if gpu else np.sort(group, axis=-1))
        return torch.cat(groups, -1).cpu().numpy() if gpu else np.concatenate(groups, axis=-1)

    i, j = np.triu_indices(n, 1)
    if gpu:
        ii, jj = (torch.as_tensor(v, device=device) for v in (i, j))
    else:
        ii, jj = i, j
    delta = x[:, ii] - x[:, jj]
    if any(pbc):
        axes, inverse, shifts = _basis(cell, pbc)
        delta -= (delta @ array(inverse)).round() @ array(axes)
        distances = norm(delta)
        for shift in array(shifts):
            other = norm(delta + shift)
            distances = torch.minimum(distances, other) if gpu else np.minimum(distances, other)
    else:
        distances = norm(delta)
    if mode == "overlaps":
        from ase.data import covalent_radii
        radii = covalent_radii[list(z)]
        if not np.isfinite(radii).all() or (radii <= 0).any():
            raise ValueError("Missing covalent radius")
        result = (distances < array(factor * (radii[i] + radii[j]))).any(-1)
        return result.cpu().numpy() if gpu else result
    output = np.zeros((len(coords), n, n))
    output[:, i, j] = output[:, j, i] = distances.cpu().numpy() if gpu else distances
    return output


def _membership(frame):
    from .roles import selected
    ids = selected(frame) if hasattr(frame, "numbers") else getattr(frame, "ads_indices", None)
    return None if ids is None else tuple(sorted(ids))


def _batch(frames, mode, device, factor=None):
    groups = {}
    for idx, a in enumerate(frames):
        z, cell, pbc, xyz = _frame(a, mode == "fingerprints")
        if mode == "fingerprints":
            # Only permute identical elements within the same role.
            ads = set(_membership(a) or ())
            z = tuple((v, i in ads) for i, v in enumerate(z))
        groups.setdefault((z, cell, pbc), []).append((idx, xyz))
    if not groups:
        return np.empty((0,) + {"overlaps": (), "distances": (0, 0),
                                "fingerprints": (0,)}[mode], bool if mode == "overlaps" else float)
    if mode != "overlaps" and len({len(k[0]) for k in groups}) != 1:
        raise ValueError("Expected equal atom counts")
    if mode == "fingerprints" and len({tuple(v for v, _ in k[0]) for k in groups}) != 1:
        raise ValueError("Fingerprints require a common atom order")
    result = [None] * sum(map(len, groups.values()))
    for key, rows in groups.items():
        n = len(key[0])
        backend = _device(device, len(rows) * n * n)
        # Cap transient pair arrays independently of the HPNN batch size.
        budget = 64 << 20
        if backend != "cpu":
            budget = min(256 << 20, torch.cuda.mem_get_info(None if backend == "cuda" else backend)[0] // 8)
        chunk = max(1, budget // (128 * n * n))
        for start in range(0, len(rows), chunk):
            ids, coords = zip(*rows[start:start+chunk])
            values = _compute(np.stack(coords), key, mode, factor, backend)
            for i, value in zip(ids, values, strict=True):
                result[i] = value
    return np.asarray(result)


def distances(frames, *, device="auto"):
    """Minimum-image distance matrices (B,N,N) in Å, respecting frame PBC."""
    return _batch(frames, "distances", device)


def overlaps(frames, factor=.7, *, device="auto"):
    """One flag per frame. True for any distinct pair below its radius cutoff."""
    from ._chem.structure_filter import validate_overlap_factor
    return _batch(frames, "overlaps", device, validate_overlap_factor(factor))


def fingerprints(frames, *, device="auto"):
    """CatPipe 3D mean distances (including self) sorted within each element and role."""
    return _batch(frames, "fingerprints", device)


def deduplicate(frames, energies, *, dist_dif=.2, ene_diff=.1, device="auto", return_mapping=False):
    """Return retained input indices, optionally paired with each input's representative.

    The first retained match in stable energy order wins, even if several qualify.
    """
    frames = list(frames)
    energies = np.asarray(energies, dtype=float)
    if energies.shape != (len(frames),) or not np.isfinite(energies).all():
        raise ValueError("Expected one finite energy per frame")
    if not all(np.isfinite(v) and v > 0 for v in (dist_dif, ene_diff)):
        raise ValueError("Expected positive finite thresholds")
    if not frames:
        return ([], []) if return_mapping else []
    roles = [_membership(a) for a in frames]
    vectors = fingerprints(frames, device=device)
    scale = max(np.abs(a.cell if hasattr(a, "numbers") else a.D2C).max() for a in frames)
    tol = 128 * np.finfo(float).eps * max(1., scale) * vectors.shape[1]**1.5
    exact = {}
    def reference(i):
        if i not in exact:
            a = frames[i]
            exact[i] = (np.array(a._vect_dist_scalar()) if roles[i] is None and hasattr(a, "_vect_dist_scalar")
                        else fingerprints([a], device="cpu")[0])
        return exact[i]

    representatives = list(range(len(frames)))
    keep = []
    from collections import deque
    windows = {}
    for i in np.argsort(energies, kind="stable").tolist():
        window = windows.setdefault(roles[i], deque())
        while window and energies[i] - energies[window[0]] >= ene_diff:
            window.popleft()
        if window:
            candidates = list(window)
            diff = np.linalg.norm(vectors[candidates] - vectors[i], axis=1)
            for k in np.flatnonzero(np.abs(diff - dist_dif) <= tol):
                diff[k] = np.linalg.norm(reference(i) - reference(candidates[k]))
            match = diff < dist_dif
            if match.any():
                representatives[i] = candidates[match.argmax()]
                continue
        keep.append(i)
        window.append(i)
    return (keep, representatives) if return_mapping else keep
