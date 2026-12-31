"""Endpoint validation, geometric selection, scheduling and Auto-TS export."""
from collections import deque
from functools import lru_cache
from copy import deepcopy
from dataclasses import dataclass
import json

import numpy as np

from .geometry import _basis, distances
from .lasp_output import _block


@dataclass
class ReactionPair:
    initial: object
    final: object
    is_index: int
    fs_index: int
    reaction: dict
    permutation: list
    total_move: float
    shared_sources: list
    is_member: int
    fs_member: int
    is_energy: float
    fs_energy: float

    @property
    def source_index(self):
        """Compatibility field, populated only when both actual rows coincide."""
        if self.reaction["type"] == "dissociate":
            return self.is_index if self.is_index == self.reaction["fs_parent"] else None
        return self.is_member if self.is_member == self.fs_member else None


@lru_cache(maxsize=128)
def _slab_images(key):
    """Cache the cell-dependent part of ASE's 2D minimum-image search."""
    from ase.geometry import complete_cell, minkowski_reduce
    from itertools import product

    cell = complete_cell(np.reshape(key, (3, 3)))
    reduced, _ = minkowski_reduce(cell, pbc=(True, True, False))
    # Prefer zero, then ASE's lexicographic order on tied image distances.
    shifts = [(0, 0, 0)] + [(i, j, 0) for i, j in product((-1, 0, 1), repeat=2) if i or j]
    vectors = np.asarray(shifts) @ reduced
    return np.asarray(reduced), np.asarray(vectors)


def _mic(delta, cell):
    if cell.orthorhombic:
        xy = cell.diagonal()[:2]
        delta[:, :2] -= np.rint(delta[:, :2] / xy) * xy
        return delta, np.linalg.norm(delta, axis=1)
    if not cell.array[:2].any(axis=1).all():
        from ase.geometry import find_mic
        return find_mic(delta, cell, (True, True, False))
    reduced, shifts = _slab_images(tuple(cell.array.ravel()))
    # Use solve (as in ASE) to preserve wrap and tie decisions at cell edges.
    frac = np.linalg.solve(reduced.T, delta.T).T
    frac[:, :2] %= 1.
    wrapped = frac @ reduced
    images = wrapped[None] + shifts[:, None]
    # Sum the three Cartesian components explicitly; a generic reduction
    # dominates the small, frequently repeated endpoint checks.
    x, y, z = np.moveaxis(images, 2, 0)
    lengths = np.sqrt(x*x + y*y + z*z)
    choice = lengths.argmin(axis=0), np.arange(len(delta))
    return images[choice], lengths[choice]


class _PathCheck:
    """Cache IS pair clearances for linear interpolation with slab periodicity."""

    def __init__(self, initial, factor):
        from ase.data import covalent_radii
        from ._chem.structure_filter import validate_overlap_factor
        radii = covalent_radii[initial.numbers]
        if not np.isfinite(radii).all() or (radii <= 0).any():
            raise ValueError("Missing covalent radius")
        slab = initial.copy()
        slab.pbc = (True, True, False)
        self.i, self.j = np.triu_indices(len(slab), 1)
        self.cut = validate_overlap_factor(factor) * (radii[self.i] + radii[self.j])
        self.clearance = distances([slab], device="cpu")[0, self.i, self.j] - self.cut
        axes, inv, shifts = _basis(tuple(slab.cell.array.ravel()), tuple(slab.pbc))
        # After rounding, a nonzero image has a fractional component >= 1/2.
        # Its Cartesian length is at least half the corresponding plane spacing.
        if len(shifts) and self.cut.max(initial=0.) + 1e-10 < .5 / np.linalg.norm(inv, axis=0).max():
            shifts = ()
        self.basis = axes, inv, shifts

    def overlaps(self, xyz, delta, lengths, count):
        # A pair cannot close by more than the sum of the two path lengths,
        # including when its nearest periodic image changes along the path.
        near = self.clearance <= lengths[self.i] + lengths[self.j] + 1e-10
        if not near.any():
            return False
        i, j = self.i[near], self.j[near]
        t = np.linspace(0, 1, max(2, count) + 1)[:, None, None]
        coords = xyz + t * delta
        diff = coords[:, i] - coords[:, j]
        axes, inv, shifts = self.basis
        diff -= (diff @ inv).round() @ axes
        cut = self.cut[near]
        if (np.linalg.norm(diff, axis=-1) < cut).any():
            return True
        return any((np.linalg.norm(diff + shift, axis=-1) < cut).any() for shift in shifts)


def _screen(initial, final, perm, active, factor, site, max_move=np.inf, checks=None):
    from ase.calculators.singlepoint import SinglePointCalculator
    from .constraints import selection
    if checks is None:
        checks = {}
    def mask(frame):
        key = ("fixed", id(frame))
        if key not in checks:
            checks[key] = selection(frame, allow_frozen=True)[0]
        return checks[key]

    fixed = mask(initial)
    if fixed[active].any() or not np.array_equal(fixed, mask(final)[perm]):
        return None
    delta, lengths = _mic(final.positions[perm] - initial.positions, initial.cell)
    move = float(lengths[active].sum())
    count = int(lengths[active].max()//.5)
    if move > max_move or not 0 < count <= 8 or move > 13 or np.any(lengths[fixed]>1.e-6):
        return None
    if id(initial) not in checks:
        checks[id(initial)] = _PathCheck(initial, factor)
    if checks[id(initial)].overlaps(initial.positions, delta, lengths, count):
        return None
    mapped = final[perm]
    if site is not None and not site.pair(initial,mapped):
        return None
    mapped.calc = SinglePointCalculator(mapped,energy=final.get_potential_energy(),
        forces=final.get_forces(apply_constraint=False)[perm],stress=final.calc.results.get("stress"))
    return move,mapped


def _member_validator(graph, factor):
    """Read the graph once per search. Validate only plausible endpoint members."""
    from ._chem.lasptools import ALLSTR, carblocklist2strulist

    @lru_cache(maxsize=1)
    def database():
        with open(graph) as f:
            return json.load(f)

    cache = {}
    def matches(out, idx, representative):
        if idx == representative:
            return True
        key = id(out), idx, representative
        if key not in cache:
            archive = ALLSTR([])
            archive.blocked = [_block(out.frames[idx], out.results[idx], idx)[0]]
            archive.allstr = carblocklist2strulist(archive.blocked)
            from .roles import grouped
            labels = archive.recog(database(), overlap_factor=factor, device="cpu",
                                   ads_by_frame=[grouped(out.frames[idx])])
            cache[key] = not archive.geometry_rejections and labels == [out.labels[representative]]
        return cache[key]

    return matches


def _schedule(pairs):
    """Low-energy FS first within each IS, then cycle across IS queues."""
    queues = {}
    for pair in sorted(pairs,key=lambda p:(p.fs_energy,p.fs_index,p.is_energy,p.is_index)):
        queues.setdefault(pair.is_index,deque()).append(pair)
    ordered = []
    while queues:
        for i in list(queues):
            ordered.append(queues[i].popleft())
            if not queues[i]:
                del queues[i]
    return ordered


def _ranked(starts, ends, variants, variants_for):
    """Rank the Cartesian product in arrays. Materialize only visited rows."""
    from heapq import merge

    def ranked_block(left, right, mappings):
        # Reuse the same indexed coordinates for every equivalent member.
        frame = left[0][1][1]
        active = np.asarray(left[0][1][4], dtype=int)
        x = np.stack([r[1].positions[active] for _, r in left])
        indices = np.stack([perm[active] for perm, _ in mappings])
        # A symmetric adsorbate can yield many permutations of the same
        # atom pairs. Evaluate each distinct displacement once per endpoint.
        if len(indices) > 1:
            columns, gather = np.unique(indices + np.arange(len(active)) * len(frame),
                                        return_inverse=True)
            src, dst = divmod(columns, len(frame))
            x = x[:, src]
        else:
            dst = indices[0]
        y = np.stack([r[1].positions[dst] for _, r in right])
        delta = y[None] - x[:, None]
        _, lengths = _mic(delta.reshape(-1, 3), frame.cell)
        lengths = lengths.reshape(-1, len(dst))
        if len(indices) > 1:
            lengths = lengths[:, gather.ravel()].reshape(-1, len(active))
        moves, peaks = lengths.sum(1), lengths.max(1)
        valid = np.flatnonzero((moves <= 13 + 1e-10) & (peaks >= .5 - 1e-10)
                               & (peaks <= 4.5 + 1e-10))
        order = valid[np.argsort(moves[valid], kind="stable")]
        del delta, lengths, peaks, valid, x, y
        for k in order:
            pair, m = divmod(int(k), len(mappings))
            i, j = divmod(pair, len(right))
            initial, final = left[i][1], right[j][1]
            perm, reaction = mappings[m]
            yield moves[k], (left[i][0], right[j][0], m), (
                initial[0], final[0], initial[1], final[1], initial[4], perm, reaction)

    blocks = []
    for left in starts.values():
        _, a, ig, ga, _, atoms, topology = left[0][1]
        for right in ends.values():
            _, b, fg, gb, _, other, target = right[0][1]
            if atoms != other or not np.array_equal(a.numbers, b.numbers):
                continue
            key = len(a), topology, target
            if key not in variants:
                variants[key] = list(variants_for(a, b, ig, fg, ga, gb))
            mappings = variants[key]
            if not mappings:
                continue
            # Bound the displacement tensor for large equivalence groups.
            chunk = max(1, 262144 // (len(atoms)*len(mappings)*len(right)))
            for start in range(0, len(left), chunk):
                blocks.append(ranked_block(left[start:start+chunk], right, mappings))
    for move, _, row in merge(*blocks, key=lambda x: x[:2]):
        yield move, row


def _collision_filter(ranked, factor):
    """After repeated rejections, discard definite collisions in small batches.

    Test only adsorbate contacts at one of the existing interpolation samples.
    Keep every borderline case for the original whole-slab path check.
    """
    from itertools import islice
    from ase.data import covalent_radii

    yield from islice(ranked, 4)
    while chunk := list(islice(ranked, 64)):
        _, (_, _, a, _, active, _, _) = chunk[0]
        if len(chunk) < 4 or not a.cell.orthorhombic or len(a)*len(active) > 16384:
            yield from chunk
            continue
        # Within a group, distinct members can expose different adsorbate IDs.
        # Keep the general path for mixed compositions, cells and ID sets.
        box = a.cell.diagonal()[:2]
        if any(set(ids) != set(active) or not np.array_equal(x.cell, a.cell)
               or not np.array_equal(x.numbers, a.numbers)
               for _, (_, _, x, _, ids, _, _) in chunk):
            yield from chunk
            continue
        xyz = np.stack([x.positions for _, (_, _, x, _, _, _, _) in chunk])
        delta = np.stack([y.positions[perm] for _, (_, _, _, y, _, perm, _) in chunk]) - xyz
        delta[:, :, :2] -= np.rint(delta[:, :, :2] / box) * box
        peak = np.linalg.norm(delta[:, active], axis=2).max(axis=1)
        count = np.maximum(2, peak // .5)
        t = (count // 2) / count
        mid = xyz + t[:, None, None] * delta
        diff = mid[:, active, None, :] - mid[:, None, :, :]
        diff[..., :2] -= np.rint(diff[..., :2] / box) * box
        radii = covalent_radii[a.numbers]
        cut = factor * (radii[active, None] + radii[None, :])
        cut[np.arange(len(active)), active] = 0.
        bad = (np.linalg.norm(diff, axis=-1) < cut - 1.e-9).any(axis=(1, 2))
        for entry, reject in zip(chunk, bad):
            if not reject:
                yield entry


def _search(initials, finals, variants_for, factor, site, is_energy, fs_energy, sources, valid_members):
    """Select one screened geometry per independent IS/FS group combination."""
    pairs = []
    variants = {}
    def prepare(rows):
        groups = {}
        for index, (idx, a, ids, bonds) in enumerate(rows):
            active = ids[0] + ids[1]
            topology = (tuple(map(tuple, ids)), tuple(sorted(bonds.edges)),
                        tuple(bonds.nodes(data="symbol")))
            key = topology, tuple(a.numbers), tuple(a.cell.array.ravel())
            entry = idx, a, ids, bonds, active, frozenset(active), topology
            groups.setdefault(key, []).append((index, entry))
        return groups

    ends_by_group = {j: prepare(rows) for j, rows in finals.items()}
    for i, rows in initials.items():
        checks = {}
        starts = prepare(rows)
        for j, ends in ends_by_group.items():
            best = None
            ranked = _ranked(starts, ends, variants, variants_for)
            for estimate, row in _collision_filter(ranked, factor):
                if best and estimate > best[0][0] + 1e-10:
                    break
                u, v, a, b, active, perm, reaction = row
                result = _screen(a, b, perm, active, factor, site, checks=checks)
                if result is None or not valid_members(i, j, u, v):
                    continue
                move, mapped = result
                rank = (move, b.get_potential_energy(), a.get_potential_energy(), v, u, tuple(perm))
                if best is None or rank < best[0]:
                    best = rank, u, v, a, mapped, reaction, perm
            if best is None:
                continue
            rank,u,v,a,mapped,reaction,perm = best
            reaction = deepcopy(reaction)
            reaction["overlap_factor"] = factor
            shared = sources(i,j,v,reaction)
            pairs.append(ReactionPair(a,mapped,i,j,reaction,perm.tolist(),rank[0],shared,
                                      u,v,float(is_energy[i]),float(fs_energy[j])))
    return _schedule(pairs)


def _save(root,pairs,ads,graph):
    from pathlib import Path
    from ._chem import ADS, GRAPH
    from .lasp_output import _publish, HEADER
    from types import SimpleNamespace
    from .constraints import selection
    files = {}
    if pairs:
        config = {key:str(Path(path).resolve()) for key,path,default in
                  (("adsjson",ads,ADS),("graphjson",graph,GRAPH))
                  if Path(path).resolve()!=Path(default).resolve()}
        files[root/"pairs"/"config.json"] = [[json.dumps(config,indent=2)+"\n"]]
    queue = []
    for priority,pair in enumerate(pairs):
        directory = root/"pairs"/f"{pair.is_index}_to_{pair.fs_index}"
        rows = [[HEADER]]
        for i,a in enumerate((pair.initial,pair.final)):
            r = SimpleNamespace(positions=a.positions,energy=a.get_potential_energy())
            rows.append(_block(a,r,i)[0])
        files[directory/"uncm.arc"] = rows
        fixed = np.flatnonzero(selection(pair.initial,allow_frozen=True)[0]).tolist()
        entry = dict(priority=priority, directory=directory.name,
                     is_index=pair.is_index, fs_index=pair.fs_index,
                     is_member=pair.is_member, fs_member=pair.fs_member,
                     is_rep_eV=pair.is_energy, fs_rep_eV=pair.fs_energy,
                     is_eV=float(pair.initial.get_potential_energy()),
                     fs_eV=float(pair.final.get_potential_energy()), total_move_A=pair.total_move)
        queue.append(entry)
        metadata = dict(pair.reaction,**entry,fixed_indices=fixed,
                        permutation=pair.permutation,shared_sources=pair.shared_sources,
                        source_index=pair.source_index,
                        index_base=0)
        files[directory/"reaction.json"] = [[json.dumps(metadata,indent=2)+"\n"]]
    if queue:
        files[root/"pairs"/"queue.json"] = [[json.dumps(queue,indent=2)+"\n"]]
    _publish(files)
