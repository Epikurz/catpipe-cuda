"""CatPipe dissociation sites and batched rigid fragment placements."""
import copy

import numpy as np

from .vasptools import get_radi, struct


def get_is(slab, isname, database, bmin=0.78, bmax=1.15, *, ads_indices=None):
    reference = [slab.tran2d(atom) for atom in database[isname]]
    elements = {atom[3] for atom in reference}
    atoms = slab.all if ads_indices is None else [slab.all[i] for i in ads_indices]
    if ads_indices is not None and len(atoms) != len(reference):
        return None
    candidates = [atom for atom in atoms if atom[3] in elements]
    _, matches = slab.getads(candidates, reference, bmin, bmax, first_only=True)
    return [list(atom) for atom in matches[0]] if matches else None


def get_is_index(slab, isname, database, *, ads_indices=None):
    atoms = get_is(slab, isname, database, ads_indices=ads_indices)
    return [slab.all.index(atom) for atom in atoms] if atoms else None


def get_fs_and_sites(slab: struct, isname, fsname1, fsname2, database,
                     bmin=0.78, bmax=1.15, *, ads_is=None):
    """Split the adsorbate and enumerate sites on the exposed substrate."""
    if ads_is is None:
        ads_is = get_is(slab, isname, database, bmin, bmax)
    if not ads_is:
        raise ValueError(f"Unable to locate {isname} on the initial slab")

    left = [slab.tran2d(atom) for atom in database[fsname1]]
    right = [slab.tran2d(atom) for atom in database[fsname2]]
    _, _, splits = slab.splitads(ads_is, left, right, bmin, bmax)

    clean = slab
    for atom in ads_is:
        clean = clean.remove(atom)  # remove returns a new structure
    sites = np.asarray(clean.delaunaysites(periodic_fallback=True, anchors=(left[0][3],right[0][3]))).reshape(-1, 3)
    return splits, (sites + [0., 0., 1.3 / slab.c_norm]).tolist()


def _distance(slab, x, y):
    """Broadcast struct.dist, including its half-cell ties and z convention."""
    x, y = np.asarray(x) % 1., np.asarray(y) % 1.
    delta = x[..., :2] - y[..., :2]
    shifted = np.broadcast_to(x, np.broadcast_shapes(x.shape, y.shape)).copy()
    shifted[..., :2] -= np.rint(delta)
    return np.linalg.norm(shifted @ slab.D2C - y @ slab.D2C, axis=-1)


def _placements(slab, group, fixed, anchor, sites):
    """Move one fragment to all eligible sites, keeping site order."""
    if not len(sites):
        return
    a, b = [np.asarray(slab.tran2d(slab.tran2c(atom))[:3]) for atom in (fixed, anchor)]
    sites = np.asarray(sites)
    mask = ((_distance(slab, a, sites) >= 1.3 * slab.dist(a, b))
            & (_distance(slab, b, sites) <= 2.5))
    if not mask.any():
        return
    ids = [slab.all.index(atom) for atom in group]
    rest = [atom for i, atom in enumerate(slab.all) if i not in ids]
    ref = np.array([r[:3] for r in rest])
    radii = np.array([get_radi(r) for r in rest])
    origin = np.array([slab.tran2c(r)[:3] for r in group])
    offset = sites[mask] @ slab.D2C - slab.tran2c(anchor)[:3]
    # Bound temporary fragment by slab distance arrays for large surfaces.
    chunk = max(1, 131072 // (len(group) * len(rest)))
    fragment_radii = np.array([get_radi(r) for r in group])
    for start in range(0, len(offset), chunk):
        xyz = (origin + offset[start:start+chunk, None, :]) @ slab.C2D
        distances = _distance(slab, xyz[:, :, None, :], ref)
        keep = (distances >= .7).all(axis=(1, 2))
        xyz = xyz[keep]
        if not len(xyz):
            continue
        # Height adjustment uses the lowest fragment atom and its nearest
        # neighbour before adjustment, including the stationary product.
        low = xyz[:, :, 2].argmin(axis=1)
        row = np.arange(len(low))
        nearest = distances[keep][row, low].argmin(axis=1)
        first, second = xyz[row, low], ref[nearest]
        delta = first - second
        delta[:, :2] -= np.rint(delta[:, :2])
        delta[:, 2] = 0.
        lateral = _distance(slab, delta, np.zeros(3))
        target = 1.1 * (fragment_radii[low] + radii[nearest])
        adjust = lateral < target
        dz = (first @ slab.D2C - second @ slab.D2C)[:, 2]
        shift = np.sqrt(target[adjust]**2 - lateral[adjust]**2) - dz[adjust]
        xyz[adjust, :, 2] += shift[:, None] * slab.C2D[2, 2]
        for coords in xyz:
            yield ids, coords


def placements(slab, isname, fsname1, fsname2, database, local_site=None, *,
               unique_sites=True, ads_is=None):
    """Yield broken bond and changed rows without cloning the substrate."""
    split_result, sites = get_fs_and_sites(
        slab, isname, fsname1, fsname2, database, ads_is=ads_is
    )
    if local_site is not None:
        sites = local_site.sites(slab, sites, core=False)

    if unique_sites:
        # Adjacent Delaunay triangles share bridge midpoints. Preserve the
        # first occurrence, without wrapping, rounding or merging fragments.
        sites = list(dict.fromkeys(map(tuple, sites)))

    for split_pattern in split_result:
        group1 = split_pattern[0][0]
        group2 = split_pattern[1][0]
        a = split_pattern[0][1]
        b = split_pattern[1][1]
        bond = (slab.all.index(a), slab.all.index(b))
        if local_site is not None:
            from .vacancy import as_atoms
            active = list(bond)
            if not local_site.accepts(as_atoms(slab), active):
                continue

        for ids, coords in _placements(slab, group2, a, b, sites):
            yield bond, ids, coords
        if a != b:
            for ids, coords in _placements(slab, group1, b, a, sites):
                yield bond, ids, coords


def gen_dis(slab, isname, fsname1, fsname2, database, overlap_factor=0.7, local_site=None):
    """Materialize placements for callers that need legacy struct objects."""
    from .structure_filter import filter_overlap

    split_structures = []
    for bond, ids, coords in placements(slab, isname, fsname1, fsname2, database, local_site):
        candidate = copy.deepcopy(slab)
        for idx, pos in zip(ids, coords):
            i, j = slab.locate_atom(slab.all[idx])
            candidate.classed[i][j] = [*pos, slab.all[idx][3]]
        candidate.all = candidate.getall()
        candidate.broken_bond = bond
        split_structures.append(candidate)

    # Drop any generated FS structure with overlapping atoms (PBC-aware).
    if overlap_factor is not None and split_structures:
        split_structures, n_drop = filter_overlap(
            split_structures, factor=overlap_factor,
            label="FS structure")
        if n_drop:
            print(f"  [overlap-filter] FS generation ({isname}->{fsname1}+{fsname2}): "
                  f"dropped {n_drop} structure(s) with atom overlaps")

    if local_site is not None:
        split_structures = [s for s in split_structures if local_site.pair(slab, s)]
    return split_structures
