"""Solvent-accessible surfaces of xy-periodic slabs connected to the upper vacuum."""
import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ProbeSelection:
    indices: tuple[int, ...]
    probes: tuple[float, ...]
    areas: tuple[tuple[float, ...], ...]  # probe-major, square Angstrom
    method: str = "probe"


def surface_method():
    method = os.environ.get("CATPIPE_SURFACE_METHOD", "probe").strip().lower()
    if method not in ("probe", "alpha"):
        raise ValueError("CATPIPE_SURFACE_METHOD must be probe or alpha")
    return method


def _from_top(free):
    """Six-connected components with periodic x/y seams and open z."""
    components, count = label(free)
    reachable = np.zeros(count+1, bool)
    reachable[components[:, :, -1]] = True
    reachable[0] = False
    if count <= 1:
        return reachable[components]
    edges = []
    for axis in (0, 1):
        a, b = np.moveaxis(components, axis, 0)[[0,-1]]
        mask = (a != b) & (a > 0) & (b > 0)
        edges.extend(zip(a[mask], b[mask]))
    if edges:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        graph = coo_matrix((np.ones(len(edges)), tuple(zip(*edges))), shape=(count+1,)*2)
        _, group = connected_components(graph, directed=False)
        reachable = np.isin(group, group[reachable])
    return reachable[components]


def _accessible_grid(images, radii, shape, floor, step, tree, xy):
    # Block vertical intervals intersecting each inflated atom. Padding in squared
    # distance also keeps the straight line between adjacent free nodes clear.
    levels = int(np.ceil((np.max(images[:,2]+radii)-floor)/step))+3
    delta = np.zeros((len(xy), levels+1), np.int32)
    pad2 = .25 * step**2
    spans = np.sqrt(radii**2 + pad2)
    for p, radius, ids in zip(images, spans, tree.query_ball_point(images[:,:2], spans), strict=True):
        if not ids:
            continue
        ids = np.asarray(ids)
        offset = xy[ids] - p[:2]
        dz = np.sqrt(np.maximum(0., radius**2 - np.einsum('ij,ij->i',offset,offset)))
        lo = np.maximum(0, np.ceil((p[2]-floor-dz)/step).astype(int))
        hi = np.maximum(0, np.floor((p[2]-floor+dz)/step).astype(int)+1)
        delta[ids, lo] += 1
        delta[ids, hi] -= 1
    free = delta[:,:-1].cumsum(axis=1, dtype=np.int32) == 0
    return _from_top(free.reshape(*shape,levels))


@lru_cache(maxsize=4)
def _directions(samples):
    k = np.arange(samples)
    z = 1 - (k+.5)*2/samples
    theta = k*np.pi*(3-np.sqrt(5))
    r = np.sqrt(1-z*z)
    return np.column_stack((r*np.cos(theta), r*np.sin(theta), z))


def _areas(points, radius, images, owners, neighbors, directions, grid, floor, step, inv):
    """Sample tangencies on inflated atomic spheres, including sides and overhangs."""
    result = np.zeros(len(points))
    shape = np.array(grid.shape[:2])
    basis = np.linalg.inv(inv) / shape[:,None]
    for i, p in enumerate(points):
        if p[2] < floor-1e-8:
            continue
        ids = np.asarray(neighbors[i])
        diff = images[ids]-p
        d2 = np.einsum('ij,ij->i',diff,diff)
        other = radius[owners[ids]]
        keep = (d2 > 1e-16) & (d2 < (radius[i]+other)**2)
        # A point on i's shell is clear if it lies outside every other shell.
        limit = (d2[keep]+radius[i]**2-other[keep]**2)/(2*radius[i])
        clear = np.all(np.einsum("ij,kj->ik", directions, diff[keep]) <= limit, axis=1)
        contacts = p + radius[i]*directions[clear]
        contacts = contacts[contacts[:,2] >= floor]
        if not len(contacts):
            continue
        uv = (contacts[:,:2] @ inv)*shape
        coords = np.column_stack((uv,(contacts[:,2]-floor)/step))
        base = np.floor(coords).astype(int)
        seen = np.zeros(len(contacts),bool)
        # Connect the exact tangent to a reachable corner of its grid cell.
        # Check the entire segment against neighboring spheres, not just the ends.
        for corner in product((0,1),repeat=3):
            nodes = base + corner
            active = np.flatnonzero(~seen & grid[nodes[:,0]%shape[0],nodes[:,1]%shape[1],nodes[:,2]])
            if not len(active):
                continue
            delta = nodes[active]-coords[active]
            v = np.column_stack((delta[:,:2] @ basis, delta[:,2]*step))
            outward = np.einsum('ij,ij->i',contacts[active]-p,v) >= -1e-10
            active, v = active[outward], v[outward]
            if not len(active):
                continue
            close = (d2 > 1e-16) & (d2 <= (radius[i]+other+2*step)**2)
            rel = images[ids[close]][None,:,:] - contacts[active,None,:]
            vv = np.einsum('ij,ij->i',v,v)
            t = np.einsum('ijk,ik->ij',rel,v)/np.maximum(vv[:,None],1e-24)
            rel -= np.clip(t,0,1)[:,:,None]*v[:,None,:]
            seen[active] = np.all(np.einsum('ijk,ijk->ij',rel,rel) >= other[close]**2-1e-10,axis=1)
        result[i] = seen.sum()*4*np.pi*radius[i]**2/len(directions)
    return result


def rolling_surface(points, cell, radii, *, probes=(.6,1.4), step=.20, samples=1024, min_area=1.):
    """Return top-accessible atoms and per-probe center contact areas, in input order."""
    points = np.array(points, dtype=float, copy=True)
    cell = np.asarray(cell, float)
    radii = np.asarray(radii,float)
    probes = tuple(float(r) for r in probes)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or
            radii.shape != (len(points),) or cell.shape != (3,3) or
            not np.isfinite(points).all() or not np.isfinite(cell).all() or
            not np.isfinite(radii).all() or np.any(radii <= 0) or
            not np.allclose(cell[:2,2],0) or abs(np.linalg.det(cell[:2,:2])) < 1e-9):
        raise ValueError("Expected finite atom positions, positive radii and an xy slab cell")
    if (not probes or min(probes)<=0 or step<=0 or min_area<=0 or
            not np.isfinite((*probes,step,min_area)).all() or
            not isinstance(samples,int) or samples<1):
        raise ValueError("Invalid rolling probe settings")
    lattice = cell[:2,:2]
    inv = np.linalg.inv(lattice)
    floor = (points[:,2].min()+points[:,2].max())*.5
    # Anchor sampling to the slab rather than the arbitrary cell origin.
    points[:,:2] = (((points[:,:2]-points[0,:2]) @ inv) % 1) @ lattice
    shape = np.maximum(1,np.ceil(np.linalg.norm(lattice,axis=1)/step).astype(int))
    xy = (np.indices(shape).reshape(2,-1).T / shape) @ lattice
    tree = cKDTree(xy)
    cutoff = 2*(radii.max()+max(probes)+step)
    extent = np.ceil(cutoff*np.linalg.norm(inv,axis=0)).astype(int)
    shifts = np.indices(2*extent+1).reshape(2,-1).T - extent
    offsets = np.column_stack((shifts @ lattice,np.zeros(len(shifts))))
    images = (points[None,:,:]+offsets[:,None,:]).reshape(-1,3)
    owners = np.tile(np.arange(len(points)),len(shifts))
    use = images[:,2]+radii[owners]+max(probes)+2*step >= floor
    images, owners = images[use], owners[use]
    neighbors = cKDTree(images).query_ball_point(points,cutoff)
    directions = _directions(samples)
    areas = []
    for probe in probes:
        radius = radii+probe
        grid = _accessible_grid(images,radius[owners],shape,floor,step,tree,xy)
        areas.append(_areas(points,radius,images,owners,neighbors,directions,grid,floor,step,inv))
    ids = np.flatnonzero(np.all(np.asarray(areas)>=min_area,axis=0))
    return ProbeSelection(tuple(ids.tolist()),probes,tuple(tuple(a.tolist()) for a in areas))

@lru_cache(maxsize=16)
def _cached(xyz, cell, radii):
    return rolling_surface(np.frombuffer(xyz).reshape(-1,3),
                           np.frombuffer(cell).reshape(3,3), np.frombuffer(radii))


def default_probe(points, cell, radii):
    """Reuse identical slab scans across species without retaining mutable arrays."""
    return _cached(*(np.asarray(x, dtype=np.float64).tobytes() for x in (points,cell,radii)))


@lru_cache(maxsize=64)
def _element_area(xyz, cell, radii, element):
    from ase.data import atomic_numbers, covalent_radii
    probe = float(covalent_radii[atomic_numbers[element]])
    return rolling_surface(np.frombuffer(xyz).reshape(-1,3),
                           np.frombuffer(cell).reshape(3,3), np.frombuffer(radii),
                           probes=(probe,))


def anchor_surface(points, cell, radii, anchors, outer):
    """Add element-accessible recesses within the depth of the outer surface."""
    if not outer.indices:
        return outer
    elements = sorted(set(anchors).intersection("CHON"))
    if not elements:
        return outer
    args = tuple(np.asarray(x, dtype=np.float64).tobytes() for x in (points,cell,radii))
    floor = points[list(outer.indices),2].min()
    ids = set(outer.indices)
    probes, areas = list(outer.probes), list(outer.areas)
    for element in elements:
        result = _element_area(*args, element)
        ids.update(i for i in result.indices if points[i,2] >= floor - 1.e-8)
        probes.extend(result.probes)
        areas.extend(result.areas)
    return ProbeSelection(tuple(sorted(ids)),tuple(probes),tuple(areas))
