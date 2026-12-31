"""Two-site atom or group transfer with explicit fragment identities and mapped endpoints."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .transfer_groups import GROUPS, cuts
from ._chem import ADS, GRAPH
from .catpipe_output import _paths, _target
from .geometry import overlaps
from .lasp_output import _block
from .ordering import ELEMENT_ORDER
from .pairing import ReactionPair as TransferPair, _member_validator, _save, _schedule, _screen, _search


@dataclass
class TransferOutput:
    initial: object
    final: object
    sites: list
    pairs: list
    region: object = None


def _templates(db, donor, acceptor, element):
    from ase import Atoms
    if element not in GROUPS or any(isinstance(g,str) or len(g)!=2 for g in (donor,acceptor)):
        raise ValueError("Specify a supported transferred atom or group and two (initial, final) species pairs")
    parts = []
    for name in (*donor,*acceptor):
        if not db.get(name):
            raise ValueError(f"Unknown or empty species {name}")
        parts.append(Atoms([r[3] for r in db[name]],positions=[r[:3] for r in db[name]]))
    ai,af,bi,bf = [Counter(a.get_chemical_symbols()) for a in parts]
    if ai != af+Counter(GROUPS[element]) or bf != bi+Counter(GROUPS[element]):
        raise ValueError(f"Exactly one {element} must move from donor to acceptor")
    return parts


def _enumerate(slab, parts, element, site, height, min_cores, max_distance,
               max_structures, factor, device, region=None):
    from ase.geometry import find_mic
    from ._chem.lasptools import carblocklist2strulist
    # Work in the same orientation as the ARC site finder, preserving input indices.
    if not all(slab.pbc[:2]) or slab.cell.volume < 1.e-10:
        raise ValueError("Transfer requires a periodic surface and a finite vacuum cell")
    slab = slab.copy()
    slab.pbc = (True,True,False)
    if overlaps([slab],factor,device=device)[0]:
        raise ValueError("Bare slab already violates the overlap cutoff; check the relaxed surface")
    slab.pbc = True
    standard, rotation = slab.cell.standard_form()
    if standard[0,0] < 0:
        rotation = -rotation
    surface = carblocklist2strulist([_block(slab,None,0)[0]])[0][0]
    sites = surface.delaunaysites(filt=True,periodic_fallback=True,
                                  anchors={part[0].symbol for part in parts})
    if site is not None:
        sites = site.sites(surface,sites,core=False,add_center=True)
    unique = {}
    for pos in sites:
        xyz = np.array(pos[:3])
        xyz[:2] %= 1.
        unique.setdefault(tuple(xyz.round(8)),xyz)
    if len(unique)<2:
        raise ValueError("Need two distinct surface sites")
    # Fix only the donor in a primitive tile. Its neighbours retain every
    # relative translation in the simulation cell, including across edges.
    anchors = list(unique.values())
    if region is None:
        from ._chem.surface_periodicity import search_region
        region = search_region(slab,"auto",1e-3,site)
    if region.repeats > 1:
        anchors = region.fold_sites(anchors, slab.cell.array)
        unique = {}
        nx, ny = np.rint(1 / region.basis.diagonal()).astype(int)
        for u in range(nx):
            for v in range(ny):
                shift = [u,v] @ region.basis
                for pos in anchors:
                    point = np.array(pos)
                    point[:2] = (point[:2]+shift) % 1.
                    unique.setdefault(tuple(point.round(8)), point)
    points = np.array(list(unique.values())) @ slab.cell.array
    points += height * rotation[2]
    ai,af,bi,bf = parts
    if element in ("H", "O"):
        x = [k for k,a in enumerate(ai) if a.symbol==element]
        core = [k for k,a in enumerate(ai) if a.symbol!=element]
        targets = [k for k,a in enumerate(bi) if a.symbol!=element] or list(range(len(bi)))
    else:
        # Exclude the moved leaves from core distances. In CC the two
        # carbon atoms have identical symbols but only one is transferred.
        centers = _template_centers(parts, element)
        x = sorted({c["x"] for c in centers})
        core = sorted({c["donor"] for c in centers})
        targets = sorted({c["acceptor"]-len(ai) for c in centers})
    if not core:
        raise ValueError("Donor requires a non-transferred core")
    offsets = [a.positions @ rotation for a in parts]
    def nearest(delta, indices):
        rel = offsets[2][targets][None,:,:]-offsets[0][indices][:,None,:]
        v = delta[:,None,None,:]+rel
        return find_mic(v.reshape(-1,3), slab.cell, (True,True,False))[1].reshape(len(delta),-1).min(1)
    def separate(delta, k):
        from ase.data import covalent_radii
        rel = offsets[k+2][None,:,:] - offsets[k][:,None,:]
        radii = covalent_radii[parts[k].numbers][:,None] + covalent_radii[parts[k+2].numbers]
        v = delta[:,None,None,:] + rel
        lengths = find_mic(v.reshape(-1,3), slab.cell, (True,True,False))[1]
        return (lengths.reshape(len(delta),-1) > 1.25*radii.ravel()).all(axis=1)

    candidates = []
    for i,origin in enumerate(points[:len(anchors)]):
        delta = points-origin
        dist = nearest(delta,x)
        valid = (dist < max_distance) & (nearest(delta,core) >= min_cores)
        # A short root distance alone can fuse the fragments at the other
        # endpoint, especially for methyl transfers. Check both before ranking.
        if element not in ("H","O") and valid.any():
            subset = delta[valid]
            valid[valid] = separate(subset,0) & separate(subset,1)
        for j in np.flatnonzero(valid):
            if i != j:
                candidates.append((float(dist[j]),i,int(j)))
    candidates.sort()
    kept = []
    for start in range(0,len(candidates),128):
        batch = []
        for _,i,j in candidates[start:start+128]:
            for k in (0,1):
                a = slab.copy()
                for part,loc in ((k,i),(k+2,j)):
                    added = parts[part].copy()
                    added.positions = points[loc]+offsets[part]
                    a += added
                a.pbc = (True,True,False)
                batch.append(a)
        bad = overlaps(batch,factor,device=device)
        for k in range(0,len(batch),2):
            if bad[k] or bad[k+1]:
                continue
            a,b = batch[k:k+2]
            if site is not None and not site.pair(a,b):
                continue
            a.pbc = b.pbc = True
            _,i,j = candidates[start+k//2]
            kept.append((a,b,(i,j)))
            if len(kept)==max_structures:
                return kept
    if not kept:
        raise ValueError("No non-overlapping transfer candidates within site limits")
    return kept


def transfer(engine, slab, directory, *, donor, acceptor, element, ads=ADS, graph=GRAPH,
             max_structures=50, height=1.8, min_cores=2.5, max_distance=3.5,
             overlap_factor=.7, element_order=ELEMENT_ORDER, geometry_device="auto",
             save_initial=False, save_all=False, save_clean=False, forces=False,
             save_pairs=False, is_region="auto", symprec=1e-3, pair_mode="equivalent", **options):
    """Generate, relax and pair A-X + B -> A + B-X on one slab."""
    from ase.io import read
    from ._chem.vacancy import find_site
    if pair_mode not in ("equivalent","representatives"):
        raise ValueError("pair_mode must be equivalent or representatives")
    if isinstance(slab,(str,Path)):
        slab = read(slab,format="vasp")
    if not options.get("exact_labels",True) or options.get("prefix") is not None:
        raise ValueError("Transfer requires strict labels and automatic endpoint names")
    if type(max_structures) is not int or max_structures < 1 or not all(
            np.isfinite(v) and v>0 for v in (height,min_cores,max_distance,overlap_factor)):
        raise ValueError("Invalid transfer search limits")
    parts = _templates(json.loads(Path(ads).read_text()),donor,acceptor,element)
    names = list(zip(donor,acceptor))
    if sorted(names[0])==sorted(names[1]):
        raise ValueError("Transfer must change the species combination")
    options.pop("prefix",None)
    root = Path(directory)
    for species in names:
        _paths(_target(root,species,None)[1],save_initial,save_all,save_clean,forces)
    if save_pairs and (root/"pairs").exists():
        raise FileExistsError(root/"pairs")
    site = find_site(root)
    from ._chem.surface_periodicity import search_region
    region = search_region(slab,is_region,symprec,site,options.get("fixed_indices",()),
                           options.get("active_indices"))
    candidates = _enumerate(slab,parts,element,site,height,min_cores,max_distance,
                            max_structures,overlap_factor,geometry_device,region)
    from .roles import mark
    for left, right, *_ in candidates:
        for frame in (left, right):
            mark(frame, range(len(slab),len(frame)))
    outputs = []
    for k, key in enumerate(("is_batch", "fs_batch")):
        opts = dict(options)
        if key in getattr(engine, "rxn_batches", {}):
            opts.setdefault("batch_size", engine.rxn_batches[key])
        result = engine.optimize_catpipe([r[k] for r in candidates],root,species=names[k],
            graph=graph,element_order=element_order,geometry_device=geometry_device,
            overlap_factor=overlap_factor,save_initial=save_initial,save_all=save_all,
            save_clean=save_clean,forces=forces,**opts)
        outputs.append(result)
    pairs = _pair(*outputs,parts,len(slab),element,overlap_factor,site,graph,pair_mode)
    for pair in pairs:
        pair.reaction.update(A_is=donor[0],A_fs=donor[1],B_is=acceptor[0],B_fs=acceptor[1])
    if save_pairs:
        _save(root,pairs,ads,graph)
    return TransferOutput(*outputs,[r[2] for r in candidates],pairs,region)


def _groups(out, idx, n, size):
    ids = out.orders[idx].indices(range(n,len(out.frames[idx]))).tolist()
    return ids[:size],ids[size:]


def _graph(atoms, groups):
    """Require two intact, disjoint fragments on the actual relaxed endpoint."""
    import networkx as nx
    from ._chem.transfer_validation import _bonds
    ids = groups[0]+groups[1]
    graph = nx.Graph()
    graph.add_nodes_from((i,{"symbol":atoms[i].symbol}) for i in ids)
    graph.add_edges_from(_bonds(atoms,ids,1.25))
    if {frozenset(c) for c in nx.connected_components(graph)} != set(map(frozenset,groups)):
        return None
    return graph


def _variants(initial, final, ig, fg, element, interchangeable, graphs=None):
    """Match each fragment after removing X. Only X can change its binding partner."""
    import networkx as nx
    left,right = graphs if graphs is not None else (_graph(initial,ig),_graph(final,fg))
    if left is None or right is None:
        return
    def matches(a,b):
        return nx.algorithms.isomorphism.GraphMatcher(
            left.subgraph(a),right.subgraph(b),
            node_match=nx.algorithms.isomorphism.categorical_node_match("symbol",None)
        ).isomorphisms_iter()
    for donor,acceptor in ([ig,ig[::-1]] if interchangeable else [ig]):
        for x,d,moved in cuts(left, donor, element):
            for y,target,received in cuts(right, fg[1], element):
                for ma in matches(set(donor)-moved,fg[0]):
                    for mb in matches(acceptor,set(fg[1])-received):
                        a = next(i for i in acceptor if mb[i]==target)
                        for mx in matches(moved,received):
                            if mx[x] != y:
                                continue
                            perm = np.arange(len(initial))
                            for i,j in {**ma,**mb,**mx}.items():
                                perm[i] = j
                            yield perm,dict(type="transfer",X=element,is_atoms_A=donor,
                                            is_atoms_B=acceptor,fs_atoms_A=sorted(ma),
                                            fs_atoms_B=sorted(set(acceptor)|moved),
                                            transferred_atoms=sorted(moved),
                                            centers=[dict(x=x,donor=d,acceptor=a)])


def _template_centers(parts, element):
    def combine(a,b):
        atoms = a+b
        atoms.positions[len(a):,0] += 30.
        return atoms, [list(range(len(a))), list(range(len(a),len(atoms)))]
    ai,af,bi,bf = parts
    start,ig = combine(ai,bi)
    end,fg = combine(af,bf)
    centers = [r["centers"][0] for _,r in _variants(start,end,ig,fg,element,False)]
    if not centers:
        raise ValueError(f"Templates do not support an intact {element} transfer")
    return centers


def _endpoints(out, n, size, pair_mode):
    """Index each eligible geometry once, without using its generation partner."""
    groups = {}
    def energy(idx):
        return (float(out.results[idx].energy),idx)
    for rep in sorted(out.indices["recog"],key=energy):
        ids = [rep] if pair_mode=="representatives" else sorted(out.members[rep],key=energy)
        members = []
        for idx in ids:
            atoms = out.optimized(idx)
            fragments = _groups(out,idx,n,size)
            bonds = _graph(atoms,fragments)
            if bonds is not None:
                members.append((idx,atoms,fragments,bonds))
        groups[rep] = members
    return groups


def _pair(left,right,parts,n,element,factor,site,graph=GRAPH,pair_mode="equivalent"):
    interchangeable = parts[0]==parts[2]
    initials = _endpoints(left,n,len(parts[0]),pair_mode)
    finals = _endpoints(right,n,len(parts[1]),pair_mode)

    def variants(a,b,ig,fg,ga,gb):
        return _variants(a,b,ig,fg,element,interchangeable,(ga,gb))

    def sources(i,j,v,reaction):
        return sorted(set(left.members[i]) & set(right.members[j]))

    matches = _member_validator(graph, factor)
    def valid_members(i, j, u, v):
        return matches(left, u, i) and matches(right, v, j)

    return _search(initials,finals,variants,factor,site,
                   {i:left.results[i].energy for i in initials},
                   {j:right.results[j].energy for j in finals},sources,valid_members)
