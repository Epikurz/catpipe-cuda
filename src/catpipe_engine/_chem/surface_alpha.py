"""Periodic slab alpha shapes. Alpha has units of inverse Angstrom."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError


@dataclass(frozen=True)
class SurfaceSelection:
    indices: tuple[int, ...]
    alpha: float | None
    interval: tuple[float, float] | None
    method: str


def plateau(samples, top):
    """Prefer broad plateaus retaining the highest atom; equal counts do not suffice."""
    runs = []
    start = 0
    for stop in range(1, len(samples) + 1):
        if stop < len(samples) and samples[stop][1] == samples[start][1]:
            continue
        ids = samples[start][1]
        if top in ids and stop - start >= 3:
            lo, hi = samples[start][0], samples[stop-1][0]
            mid = samples[(start + stop - 1)//2][0]
            runs.append((stop-start, -abs(mid-.45), mid, lo, hi, ids))
        start = stop
    if runs:
        _, _, mid, lo, hi, ids = max(runs)
        return SurfaceSelection(ids, mid, (lo, hi), "plateau")


def scan(points, cell, alphas):
    """One triangulation. A face is exposed while only one adjacent tetrahedron survives."""
    offsets = [(0,0,0), (1,0,0), (1,1,0), (1,-1,0), (0,1,0),
               (0,-1,0), (-1,0,0), (-1,1,0), (-1,-1,0)]
    xyz = (points[None,:,:] + (np.asarray(offsets) @ cell)[:,None,:]).reshape(-1,3)
    mesh = Delaunay(xyz)
    tetra = xyz[mesh.simplices]
    # Circumcenters relative to vertex zero. Skip degenerate tetrahedra.
    edges = tetra[:,1:] - tetra[:,:1]
    lengths2 = np.einsum('ijk,ijk->ij', edges, edges)
    valid = np.abs(np.linalg.det(edges)) > 1e-12 * lengths2.max(axis=1)**1.5
    centers = np.linalg.solve(edges[valid], .5*lengths2[valid,:,None])[...,0]
    cutoff = np.zeros(len(tetra)+1)  # neighbor -1 is outside the hull
    cutoff[:-1][valid] = 1 / np.linalg.norm(centers, axis=1)
    ends = np.searchsorted(alphas, cutoff)
    # Difference array counts exposed faces incident to each central-cell atom.
    delta = np.zeros((len(alphas)+1, len(points)), dtype=int)
    for opposite in range(4):
        start = ends[mesh.neighbors[:,opposite]]
        stop = ends[:-1]
        visible = start < stop
        for vertex in range(4):
            if vertex == opposite:
                continue
            ids = mesh.simplices[:,vertex]
            keep = visible & (ids < len(points))
            np.add.at(delta, (start[keep], ids[keep]), 1)
            np.add.at(delta, (stop[keep], ids[keep]), -1)
    z = points[:,2]
    upper = z > (z.max()+z.min())*.5
    return [(float(a), tuple(np.flatnonzero((counts>0) & upper).tolist()))
            for a, counts in zip(alphas, delta[:-1].cumsum(axis=0), strict=True)]


def select_surface(points, cell):
    z = points[:,2]
    if np.ptp(z) > 1e-8:
        try:
            samples = scan(points, cell, np.arange(15, 81)/100)
        except QhullError:
            samples = []
        result = plateau(samples, int(z.argmax()))
        if result is not None:
            return result
    return SurfaceSelection(tuple(np.flatnonzero(z >= z.max()-1.5).tolist()),
                            None, None, "height_fallback")
