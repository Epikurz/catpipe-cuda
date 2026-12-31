"""Batched central differences of forces at a fixed geometry."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import batch_policy
from .constraints import height_limit, selection

# sqrt(eV / (amu Angstrom^2)) / (2 pi c), matching ASE's CODATA 2014.
_TO_CM = 521.470900401055


@dataclass
class FrequencyResult:
    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    masses: np.ndarray
    dofs: np.ndarray  # flat indices into [atom, xyz]
    displacements: np.ndarray
    nfree: int
    hessian: np.ndarray
    asymmetry: float
    dynamical_matrix: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray  # columns in mass-weighted coordinates
    frequencies_cm1: np.ndarray  # negative for imaginary
    hessian_eigenvalues: np.ndarray
    hessian_eigenvectors: np.ndarray
    imaginary_threshold: float
    batch_size: int

    @property
    def active_indices(self):
        return np.unique(self.dofs // 3)

    @property
    def imaginary_indices(self):
        return np.flatnonzero(self.frequencies_cm1 < -self.imaginary_threshold)

    @property
    def evaluations(self):
        return self.nfree * len(self.dofs)

    def mode(self, index=0, *, kind="vibration", sign=1):
        """Return a full N x 3 Cartesian unit vector in input atom order."""
        if kind not in ("vibration", "hessian") or sign not in (-1, 1):
            raise ValueError("Expected vibration or hessian and sign +1 or -1")
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.dofs):
            raise ValueError("Mode index out of range (zero-based)")
        if kind == "vibration":
            v = self.eigenvectors[:, index] / np.sqrt(self.masses[self.dofs // 3])
        else:
            v = self.hessian_eigenvectors[:, index]
        out = np.zeros_like(self.positions, dtype=float)
        # Resolve the arbitrary sign without changing the relative components.
        out.flat[self.dofs] = v * (sign * np.sign(v[np.argmax(abs(v))]) / np.linalg.norm(v))
        return out

    def write_modecar(self, path="MODECAR", index=None, *, kind="vibration", sign=1):
        """With no explicit index, require at least one significant imaginary mode."""
        if index is None:
            if not len(self.imaginary_indices):
                raise ValueError("No imaginary mode below the requested threshold")
            index = 0
        v = self.mode(index, kind=kind, sign=sign)
        with Path(path).open("x") as f:
            np.savetxt(f, v, fmt="%20.12E")
        return v


def _inputs(a, active_indices, fixed_indices, displacement, masses, fix_below=None):
    n = len(a.numbers)
    _, active = selection(a, fixed_indices, active_indices, fix_below)
    d = np.asarray(displacement, dtype=float)
    if d.ndim == 0:
        if d <= 0:
            raise ValueError("displacement must be positive")
        d = np.full((n, 3), float(d))
    if d.shape != (n, 3) or not np.isfinite(d).all():
        raise ValueError("Expected finite displacement in Angstrom or an N x 3 mask")
    dofs = (3 * active[:, None] + np.arange(3)).ravel()
    dofs = dofs[d.ravel()[dofs] != 0]
    if not len(dofs):
        raise ValueError("No active degrees of freedom")
    if masses is None:
        if hasattr(a, "get_masses"):
            masses = a.get_masses()
        else:
            try:
                from ase.data import atomic_masses
            except ImportError as exc:
                raise ValueError("Supply masses in amu or install ASE") from exc
            masses = atomic_masses[np.asarray(a.numbers)]
    masses = np.asarray(masses, dtype=float)
    if masses.shape != (n,) or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Expected one finite positive mass per atom in amu")
    return dofs, abs(d.ravel()[dofs]), masses.copy()


def _batch_limit(atoms, width, evaluations, free_bytes, element_bytes=4):
    """Initial GPU memory estimate, not a guarantee of allocation or throughput."""
    # The graph rounds the neighbor axis up to 16. Count fixed atoms as well.
    slots = atoms * ((width + 15) // 16 * 16)
    # Empirical throughput target for 68 atoms, 64 slots and six frames.
    target = 68 * 64 * 6 // slots
    # Allow 24 KiB per padded pair at fp32 and reserve half the free memory.
    frame_bytes = slots * 24 * 1024 * max(4, element_bytes) // 4
    limit = max(1, min(evaluations, target, free_bytes // (2 * frame_bytes)))
    # Avoid a short final batch when a nearby divisor is available.
    return next((b for b in range(limit, 0, -1)
                 if b * 4 >= limit * 3 and evaluations % b == 0), limit)


def _auto_batch(engine, structure, evaluations):
    if getattr(engine, "backend", None) in ("eqv2", "dpa3"):
        return min(evaluations, engine.batch_size)
    if getattr(engine, "backend", None) == "turbomace":
        if engine.device.type == "cpu":
            return 1
        free, _ = torch.cuda.mem_get_info(engine.device)
        # Initial ceiling based on small-system throughput. Retry on CUDA OOM.
        return max(1, min(evaluations, 64, 4096 // len(structure.numbers),
                          free // (2 * 512 * 1024 * len(structure.numbers))))
    weight = engine.model.z_emb.weight
    if not weight.is_cuda:
        return 1
    batch = engine.prepare_batch([structure])
    layout = batch._layout
    layout.geometry(batch.positions, layout.wrap(batch.positions))
    width = layout.edges.shape[1]
    free, _ = torch.cuda.mem_get_info(weight.device)
    return _batch_limit(len(structure.numbers), width, evaluations, free, weight.element_size())


def _force_hessian(engine, a, dofs, delta, nfree, batch_size):
    # Schedule all signed perturbations in batches. Reuse one prepared layout
    # for complete batches, with a separate shorter layout for the tail.
    n = len(a.numbers)
    size = len(dofs)
    batch = engine.prepare_batch([a]*batch_size)
    dev, dtype = batch.positions.device, batch.positions.dtype
    idx = torch.as_tensor(dofs, device=dev)
    h = torch.as_tensor(delta, device=dev)
    signs, factors = (([-1, 1], [1., -1.]) if nfree == 2 else
                      ([-2, -1, 1, 2], [-1., 8., -8., 1.]))
    scales = h[:, None] * h.new_tensor(signs)
    shifts = scales.flatten().to(dtype)
    axes = idx.repeat_interleave(nfree)
    base = batch.positions[:n].flatten()
    if base.numel() != n*3 or not torch.isfinite(shifts).all():
        raise ValueError("Invalid coordinates or displacement")
    centers = base[axes]
    if ((centers + shifts) == centers).any():
        raise ValueError("Displacement is below coordinate precision")
    values = h.new_empty((size*nfree, size))
    for first in range(0, len(axes), batch_size):
        end = min(first + batch_size, len(axes))
        b = end - first
        if len(batch.positions) != b*n:
            batch = engine.prepare_batch([a]*b)
        positions = batch.positions.clone().reshape(b, n*3)
        positions[torch.arange(b, device=dev), axes[first:end]] += shifts[first:end]
        pred = engine.calculate_tensors(batch, positions.view(-1, 3))
        values[first:end] = pred.forces.reshape(b, n*3).index_select(1, idx)
    # H_ij = - dF_i / dx_j. Keep finite differences and eigensolves in float64.
    derivatives = (values.view(size, nfree, size) * h.new_tensor(factors)[None, :, None]).sum(1)
    return (derivatives / ((2 if nfree == 2 else 12) * h[:, None])).T


@torch.inference_mode(False)
def frequency(engine, structure, *, active_indices=None, fixed_indices=(), displacement=.01,
              fix_below=None, max_height_to_fix=None, fix_mode=None,
              nfree=2, masses=None, batch_size=None, imaginary_threshold=0.):
    """Compute fixed-cell normal modes. The threshold (cm^-1) only filters classification."""
    size = engine.batch_size if batch_size is None else batch_size
    if type(nfree) is not int or nfree not in (2, 4):
        raise ValueError("Expected nfree=2 or 4")
    if size != "auto" and (type(size) is not int or size < 1):
        raise ValueError("Expected positive integer batch_size or auto")
    if not np.isfinite(imaginary_threshold) or imaginary_threshold < 0:
        raise ValueError("imaginary_threshold must be finite and nonnegative")
    height = height_limit(fix_below, max_height_to_fix, fix_mode)
    dofs, delta, masses = _inputs(structure, active_indices, fixed_indices, displacement, masses, height)
    auto = size == "auto"
    if auto:
        size = _auto_batch(engine, structure, len(dofs) * nfree)
    size = min(size, len(dofs) * nfree, getattr(engine, "system_limit", None) or size)
    while True:
        try:
            raw, size = batch_policy.retry(engine, ("freq", len(structure.numbers), nfree), size,
                              lambda count: _force_hessian(engine, structure, dofs, delta, nfree, count))
            break
        except torch.cuda.OutOfMemoryError:
            if not auto or size == 1:
                raise
            size //= 2
    if not torch.isfinite(raw).all():
        raise FloatingPointError("Nonfinite force difference")
    h = (raw + raw.T) * .5
    invroot = torch.as_tensor(masses[dofs // 3], device=h.device).rsqrt()
    dyn = h * (invroot[:, None] * invroot[None, :])
    evals, vectors = torch.linalg.eigh(dyn)
    curvatures, directions = torch.linalg.eigh(h)
    freq = evals.sign() * evals.abs().sqrt() * _TO_CM
    arrays = [x.cpu().numpy() for x in (dyn, evals, vectors, freq, curvatures, directions)]
    return FrequencyResult(np.array(structure.numbers), np.array(structure.positions),
                           np.array(structure.cell), masses, dofs, delta, nfree,
                           h.cpu().numpy(), float((raw-raw.T).abs().max()),
                           *arrays, float(imaginary_threshold), size)
