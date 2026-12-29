from __future__ import annotations
import math
from functools import lru_cache
from itertools import product
import numpy as np
from ase import Atoms
from ase.data import covalent_radii, atomic_numbers
from ase.neighborlist import primitive_neighbor_list
from ase.geometry import find_mic, minkowski_reduce, wrap_positions
DEFAULT_OVERLAP_FACTOR = 0.7
def validate_overlap_factor(factor):
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor <= 0:
        raise ValueError("overlap_factor must be a finite positive number")
    return float(factor)

@lru_cache(maxsize=128)
def _reciprocal_cell(cell_values, periodic):
    cell = np.asarray(cell_values).reshape(3, 3)
    periodic_cell = cell[np.asarray(periodic)]
    if np.linalg.matrix_rank(periodic_cell) != len(periodic_cell):
        raise ValueError("periodic cell vectors must be independent and nonzero")
    if np.linalg.matrix_rank(cell) != 3:
        return None
    inverse = np.linalg.inv(cell)
    return inverse, np.linalg.norm(inverse, axis=0)

@lru_cache(maxsize=128)
def _partial_periodic_images(cell_values, periodic):
    cell = np.asarray(cell_values).reshape(3, 3)
    reduced, _ = minkowski_reduce(cell, pbc=periodic)
    # Nearest-image search in a Minkowski-reduced cell, as in ASE's find_mic.
    offsets = product(*(range(-1, 2) if axis else (0,) for axis in periodic))
    return reduced, np.asarray(list(offsets)) @ reduced

def find_overlaps(slab, factor=DEFAULT_OVERLAP_FACTOR):
    """Return sorted (i, j, distance, threshold) for distinct overlapping atoms.

    ``slab`` can be an ASE Atoms or catpipe's legacy fractional-coordinate
    struct. None disables the check; invalid geometry raises ValueError.
    Each pair is reported once, using its shortest periodic image distance.
    """
    if factor is None:
        return []
    factor = validate_overlap_factor(factor)
    if isinstance(slab, Atoms):
        positions, cell, pbc = slab.positions, np.asarray(slab.cell), slab.pbc
    else:
        cell = np.asarray(slab.D2C, dtype=float)
        positions = np.asarray([a[:3] for a in slab.all], dtype=float).reshape((-1, 3)) @ cell
        pbc = np.array([True, True, False])
    if not np.isfinite(positions).all() or not np.isfinite(cell).all():
        raise ValueError("non-finite atomic coordinates or cell")
    cell_values = tuple(cell.ravel())
    periodic = tuple(pbc)
    reciprocal = _reciprocal_cell(cell_values, periodic) if any(periodic) else None
    try:
        radii = (covalent_radii[slab.numbers] if isinstance(slab, Atoms)
                 else np.asarray([covalent_radii[atomic_numbers[a[3]]] for a in slab.all]))
    except KeyError as exc:
        raise ValueError(f"unknown element: {exc.args[0]}") from exc
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("missing covalent radius")
    if len(positions) < 2:
        return []
    left, right = np.triu_indices(len(positions), k=1)
    vectors = positions[right] - positions[left]
    thresholds = factor * (radii[left] + radii[right])
    if not any(periodic):
        distances = np.linalg.norm(vectors, axis=1)
    elif reciprocal is not None:
        inverse, reciprocal_lengths = reciprocal
        fractional = vectors @ inverse
        fractional[:, pbc] -= np.rint(fractional[:, pbc])
        # Necessary, conservative distance bound: |fractional_k| <= d *
        # |reciprocal_k|. This cheaply rejects distant pairs even in skew
        # cells; remaining pairs are checked using minimum-image distances.
        near = np.all(np.abs(fractional) <= thresholds[:, None] * reciprocal_lengths + 1e-12, axis=1)
        if not near.any():
            return []
        left, right, thresholds = left[near], right[near], thresholds[near]
        if all(periodic):
            _, distances = find_mic(vectors[near], cell, pbc=pbc)
        else:
            reduced, shifts = _partial_periodic_images(cell_values, periodic)
            wrapped = wrap_positions(vectors[near], reduced, pbc=pbc, eps=0)
            distances = np.linalg.norm(wrapped + shifts[:, None], axis=2).min(axis=0)
    else:
        # ASE also supports partial-periodic cells with missing vacuum vectors.
        left, right, distances = primitive_neighbor_list(
            'ijd', pbc, cell, positions, cutoff=factor * radii, self_interaction=False)
        thresholds = factor * (radii[left] + radii[right])
    pairs = {}
    for i, j, distance, threshold in zip(left, right, distances, thresholds):
        if i >= j or distance >= threshold:
            continue
        key = (int(i), int(j))
        pairs[key] = min(float(distance), pairs.get(key, math.inf))
    return sorted([(i, j, d, float(factor * (radii[i] + radii[j])))
                   for (i, j), d in pairs.items()], key=lambda item: (item[2], item[0], item[1]))

def has_overlap(slab, factor=DEFAULT_OVERLAP_FACTOR):
    return bool(find_overlaps(slab, factor))

def filter_overlap(struct_list, factor=DEFAULT_OVERLAP_FACTOR, log=None, label="structure"):
    """Return (kept structures, dropped count), optionally logging bad pairs."""
    if factor is None or not struct_list:
        return list(struct_list), 0
    validate_overlap_factor(factor)
    kept, dropped = [], 0
    for slab in struct_list:
        bad = find_overlaps(slab, factor)
        if not bad:
            kept.append(slab)
            continue
        dropped += 1
        if log is not None:
            i, j, distance, threshold = bad[0]
            log(f"  [overlap-filter] dropped 1 {label}: {len(bad)} pair(s), "
                f"worst {_elem(slab, i)}#{i + 1}-{_elem(slab, j)}#{j + 1} "
                f"d={distance:.4f} A (< {threshold:.4f} A at factor {factor})")
    return kept, dropped

def _elem(slab, idx):
    return slab[idx].symbol if isinstance(slab, Atoms) else slab.all[idx][3]
