"""Position-sensitive deduplication for ordinary dissociation final states."""
from dataclasses import dataclass

import numpy as np

from .geometry import _basis, deduplicate


@dataclass(frozen=True)
class FSTolerances:
    energy: float = .05
    ads_rmsd: float = .15
    ads_max: float = .30
    slab_rmsd: float = .15

    def __post_init__(self):
        if not all(np.isfinite(x) and x > 0 for x in vars(self).values()):
            raise ValueError("FS energy and displacement thresholds must be positive and finite")

    def match(self, frames, results, ids):
        """Map original row numbers to lowest-energy matching retained rows."""
        groups = {}
        mapping = {}
        for i in sorted(ids, key=lambda i: results[i].energy):
            a, r = frames[i], results[i]
            ads = tuple(sorted(a.info["ads_indices"]))
            if not ads or len(set(ads)) != len(ads) or ads[0] < 0 or ads[-1] >= len(a):
                raise ValueError("Invalid FS adsorbate indices")
            active = np.ones(len(a), bool)
            if r.active_indices is not None:
                active[:] = False
                active[list(r.active_indices)] = True
            cell = tuple(a.cell.array.ravel())
            key = (tuple(a.numbers), cell, ads, tuple(active))
            retained = groups.setdefault(key, [])
            # Retained rows older than the energy window cannot match later rows.
            while retained and r.energy - results[retained[0]].energy >= self.energy:
                retained.pop(0)
            mapping[i] = i
            if retained:
                axes, inverse, shifts = _basis(cell, (True, True, False))
                mobile = active.copy()
                mobile[list(ads)] = False
                # Bound scratch memory even for a large degenerate energy window.
                for start in range(0, len(retained), 256):
                    batch = retained[start:start+256]
                    dx = np.asarray([results[j].positions for j in batch], dtype=float) - r.positions
                    dx -= np.rint(dx @ inverse) @ axes
                    dist = np.linalg.norm(dx, axis=-1)
                    for shift in shifts:
                        dist = np.minimum(dist, np.linalg.norm(dx + shift, axis=-1))
                    d = dist[:, ads]
                    ok = (d.max(axis=1) < self.ads_max) & ((d*d).mean(axis=1) < self.ads_rmsd**2)
                    if mobile.any():
                        ok &= (dist[:, mobile]**2).mean(axis=1) < self.slab_rmsd**2
                    if not active.all():
                        ok &= (dist[:, ~active] <= 1.e-6).all(axis=1)
                    if ok.any():
                        mapping[i] = batch[ok.argmax()]
                        break
            if mapping[i] == i:
                retained.append(i)
        return mapping


def pair_groups(out, expected, dist_dif, ene_diff, device):
    """Group strict FS representatives for scheduling only, retaining all positions."""
    ids = [j for j in out.indices["recog"] if sorted(out.labels[j]) == expected]
    keep, mapping = deduplicate([out.optimized(j) for j in ids],
                                [out.results[j].energy for j in ids],
                                dist_dif=dist_dif, ene_diff=ene_diff, device=device,
                                return_mapping=True)
    groups = {ids[k]: [] for k in keep}
    for j, k in zip(ids, mapping, strict=True):
        groups[ids[k]].append(j)
    return groups
