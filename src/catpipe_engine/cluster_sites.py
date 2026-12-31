"""Geometry for finite particles and particles on a periodic support."""
from dataclasses import dataclass

import numpy as np
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.neighborlist import neighbor_list
from scipy.spatial import Delaunay


def unit(v):
    return v / np.linalg.norm(v)


def mic(a, v):
    v = np.asarray(v)
    if not a.pbc.any():
        return v
    return find_mic(v.reshape(-1, 3), a.cell, a.pbc)[0].reshape(v.shape)


def unfold(a, ids):
    """Require one connected, non-winding component, including self images."""
    part = a[ids]
    i, j, shifts = neighbor_list('ijS', part, 1.25*covalent_radii[part.numbers])
    adj = [[] for _ in part]
    for u, v, s in zip(i, j, shifts):
        adj[u].append((v, s))
    offsets = {0: np.zeros(3, int)}
    queue = [0]
    for u in queue:
        for v, s in adj[u]:
            candidate = offsets[u] + s
            if v not in offsets:
                offsets[v] = candidate
                queue.append(v)
            elif np.any(offsets[v] != candidate):
                raise ValueError("Cluster winds across periodic images")
    if len(queue) != len(ids):
        raise ValueError("Disconnected cluster")
    a.positions[ids] += np.array([offsets[k] for k in range(len(ids))]) @ a.cell.array


def prepare(a, cluster=None, fixed=None, fraction=.3, vacuum=12.):
    a = a.copy()
    ids = list(range(len(a))) if cluster is None else sorted(cluster)
    if not ids or len(set(ids)) != len(ids) or min(ids)<0 or max(ids)>=len(a):
        raise ValueError("Invalid cluster indices")
    support = sorted(set(range(len(a))) - set(ids))
    if cluster is not None and not support:
        raise ValueError("Missing support atoms")
    if not 0 <= fraction <= 1 or not vacuum > 0:
        raise ValueError("Invalid fixed fraction or vacuum")
    if any(not isinstance(c, FixAtoms) for c in a.constraints):
        raise ValueError("Only FixAtoms constraints supported")
    locked = {int(i) for c in a.constraints for i in c.get_indices()}
    if support:
        if a.cell.rank != 3 or abs(a.cell.volume) < 1.e-8:
            raise ValueError("Supported clusters require a full cell")
        a.pbc = (True, True, False)
        if fixed is None and fraction:
            h = a.positions[support] @ unit(np.cross(*a.cell[:2]))
            locked.update(i for i,z in zip(support,h) if z <= h.min()+fraction*np.ptp(h))
    else:
        a.pbc = False
        a.set_cell(np.eye(3))
        a.center(vacuum=vacuum)
    locked.update([] if fixed is None else fixed)
    if not locked.issubset(range(len(a))):
        raise ValueError("Invalid fixed indices")
    a.set_constraint(FixAtoms(indices=sorted(locked)) if locked else [])
    a.set_array("role", np.array(["cluster" if i in ids else "support" for i in range(len(a))], dtype="U12"))
    unfold(a, ids)
    return a, ids, sorted(locked)


@dataclass
class Site:
    region: str
    kind: str
    anchors: tuple
    center: np.ndarray
    normal: np.ndarray


def faces(x, alpha):
    rank = np.linalg.matrix_rank(x-x.mean(0), tol=1e-5)
    if rank < 2:
        return
    if rank == 2:
        basis = np.linalg.svd(x-x.mean(0))[2]
        for tri in Delaunay(x @ basis[:2].T).simplices:
            for sign in (-1, 1):
                yield tuple(sorted(map(int,tri))), sign*basis[2], sign
        return
    boundary = {}
    for tet in Delaunay(x).simplices:
        delta = x[tet[1:]] - x[tet[0]]
        if abs(np.linalg.det(delta)) < 1e-9:
            continue
        radius = np.linalg.norm(np.linalg.solve(2*delta, (delta**2).sum(1)))
        if radius > alpha:
            continue
        for k in tet:
            key = tuple(sorted(int(i) for i in tet if i != k))
            if key in boundary:
                del boundary[key]
                continue
            p,q,r = x[list(key)]
            n = unit(np.cross(q-p,r-p))
            boundary[key] = n if n@(p-x[k])>0 else -n
    if not boundary:
        raise ValueError("No alpha surface, increase --alpha")
    for key,n in boundary.items():
        yield key,n,0


def enumerate_sites(a, ids, alpha=None):
    from itertools import combinations
    x = a.positions[ids]
    radii = covalent_radii[a.numbers]
    support = sorted(set(range(len(a))) - set(ids))
    up = unit(np.cross(*a.cell[:2]))
    center = x.mean(0)
    normals = {}
    for tri,n,side in faces(x, alpha or 3.2*np.median(radii[ids])):
        for size in (1,2,3):
            for indices in combinations(tri,size):
                anchors = tuple(ids[i] for i in indices)
                normals.setdefault((anchors,side), []).append(n)
    if not normals:
        if len(ids)>2:
            raise ValueError("Collinear particles with more than two atoms are unsupported")
        for i in ids:
            normals[(i,),1] = [up]
        if len(ids)==2:
            axis = unit(x[1]-x[0])
            n = up - (axis@up)*axis
            if np.linalg.norm(n)>1e-6:
                normals[tuple(ids),1] = [unit(n)]
    sites = []
    def add(region, anchors, p, direction):
        if np.linalg.norm(direction)<1e-7:
            return
        n = unit(direction)
        # Test the approach corridor against the entire slab, including images.
        ray = p + np.arange(1.5,5.1,.5)[:,None]*n
        d = np.linalg.norm(mic(a,ray[:,None,:]-a.positions),axis=2)
        if (d < radii*.91).any():
            return
        if support:
            delta = mic(a, a.positions[support]-p)
            z = delta@up
            local = np.linalg.norm(delta-z[:,None]*up,axis=1)<3.
            if local.any() and (z[local].max() > 1.5*(n@up)-.45 or n@up < -.45):
                return
        sites.append(Site(region, ("top","bridge","hollow")[len(anchors)-1],anchors,p,n))
    for (anchors,_),ns in normals.items():
        if any(np.linalg.norm(a.positions[i]-a.positions[j]) > 1.25*(radii[i]+radii[j])
               for i,j in combinations(anchors,2)):
            continue
        add("cluster",anchors,a.positions[list(anchors)].mean(0),np.sum(ns,axis=0))
    for i in ids if support else []:
        delta = mic(a, a.positions[support]-a.positions[i])
        for j,v in zip(support,delta):
            if np.linalg.norm(v)>1.25*(radii[i]+radii[j]) or v@up >= 0:
                continue
            p = a.positions[i]+v/2
            lateral = p-center - ((p-center)@up)*up
            if np.linalg.norm(lateral)>1e-6:
                axis = unit(v)
                n = up + unit(lateral)
                add("interface",(i,j),p,n-(n@axis)*axis)
    return sites


def select_sites(sites, limit):
    """Greedy farthest-point sampling within each region and coordination."""
    for group in sorted({(s.region,s.kind) for s in sites}):
        pool = [s for s in sites if (s.region,s.kind)==group]
        chosen = []
        while pool and (not limit or len(chosen)<limit):
            k = max(range(len(pool)),key=lambda i:min(
                (np.linalg.norm(pool[i].center-s.center) + .25*np.linalg.norm(pool[i].normal-s.normal)
                 for s in chosen),default=0))
            chosen.append(pool.pop(k))
            yield chosen[-1]
