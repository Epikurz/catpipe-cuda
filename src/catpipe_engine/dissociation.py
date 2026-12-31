"""Generate mapped dissociation endpoints from CatPipe adsorption minima."""
from collections import Counter
from time import perf_counter
import json
from pathlib import Path

import numpy as np

from .catpipe_output import CatPipeOutput, _candidate_atoms, _classify, _paths, _target
from .relax_queue import RelaxRequest, relax_stage
from .roles import grouped, mark
from .ordering import AtomOrder, ELEMENT_ORDER, order_atoms
from .lasp_output import _block
from .fs_dedup import FSTolerances, pair_groups
from .pairing import _member_validator, _search, _save


class MissingReactant(ValueError):
    """No molecular match for a selected adsorption structure."""

    def __init__(self, species):
        self.species = species
        super().__init__(f"Unable to locate {species} on the initial slab")


def _inputs(initials):
    """Yield original frame number, ASE structure and energy."""
    if isinstance(initials,CatPipeOutput):
        initials = initials.recognized
    if isinstance(initials,(str,Path)):
        from ase.io import read
        from ._chem.lasptools import readstr
        blocks = readstr(str(initials))
        frames = read(initials,index=":",format="dmol-arc")
        for i,(frame,block) in enumerate(zip(frames,blocks,strict=True)):
            header = block[0].split()
            if len(header)<4 or header[0]!="Energy":
                raise ValueError("Dissociation input must contain optimized IS energies")
            yield i,frame,float(header[3])
    else:
        for i,frame in enumerate(initials):
            energy = frame.info.get("energy")
            if energy is None:
                energy = frame.get_potential_energy()
            yield i,frame,float(energy)


def _generate(frame,reactant,products,db,site,factor,geometry_device="auto",unique_sites=True):
    from ._chem.fs_generator import get_is, placements
    from ._chem.lasptools import carblocklist2strulist
    from .geometry import overlaps

    block,_ = _block(frame,None,0)
    slab = carblocklist2strulist([block])[0][0]
    # CatPipe groups atoms by element in first-occurrence order. Invert that
    # permutation before optimization, including for interleaved elements.
    symbols = frame.get_chemical_symbols()
    order = list(AtomOrder.from_symbols(symbols,tuple(dict.fromkeys(symbols))).new_to_old)
    scope = grouped(frame)
    if scope is not None:
        slab.ads_indices = scope
    ads_is = get_is(slab, reactant, db, ads_indices=scope)
    if not ads_is:
        raise MissingReactant(reactant)
    ads_ids = [order[slab.all.index(atom)] for atom in ads_is]
    template = _candidate_atoms(slab)
    template.pbc = (True, True, False)
    if not np.array_equal(template.numbers, frame.numbers[order]):
        raise ValueError("Generated FS changed the atom order")
    generated = []
    candidates = placements(slab, reactant, *products, db, site,
                            unique_sites=unique_sites, ads_is=ads_is)
    for bond, ids, coords in candidates:
        x = template.copy()
        x.positions[ids] = coords @ slab.D2C
        x.info["broken_bond"] = bond
        if site is None or site.pair(slab, x):
            generated.append(x)

    kept = []
    bad = overlaps(generated, factor, device=geometry_device)
    for x, reject in zip(generated, bad):
        if reject:
            continue
        a = frame.copy()
        a.info.pop("energy",None)
        mark(a, ads_ids)
        a.info["ads_indices"] = ads_ids.copy()
        a.info["broken_bond"] = tuple(order[j] for j in x.info["broken_bond"])
        a.positions[order] = x.get_scaled_positions(wrap=False) @ frame.cell.array
        kept.append(a)
    return kept, len(generated)


@relax_stage
def dissociate(engine, initials, directory, *, reactant, products, ads, graph, prefix=None,
               element_order=ELEMENT_ORDER, max_is=20, energy_window=1., max_fs_num=0,
               save_initial=False, save_all=False, save_clean=False,
               fs_dedup="rmsd", fs_ene_diff=.05, ads_rmsd=.15, ads_max=.30, slab_rmsd=.15,
               pair_mode="equivalent", unique_sites=True, save_pairs=False, forces=False,
               exact_labels=True, geometry_device="auto", dist_dif=.2, ene_diff=.1,
               overlap_factor=.7, _overlap_pairing=False, **options):
    """Generate and relax products, classify minima and pair mapped endpoints."""
    from ._chem.vacancy import find_site
    if type(max_fs_num) is not int or max_fs_num < 0:
        raise ValueError("max_fs_num must be a nonnegative integer")
    if not isinstance(unique_sites, bool):
        raise ValueError("unique_sites must be a boolean")
    if fs_dedup not in ("rmsd","fingerprint"):
        raise ValueError("fs_dedup must be rmsd or fingerprint")
    limits = FSTolerances(fs_ene_diff,ads_rmsd,ads_max,slab_rmsd)
    if pair_mode not in ("equivalent","representatives"):
        raise ValueError("pair_mode must be equivalent or representatives")
    if save_pairs and (Path(directory)/"pairs").exists():
        raise FileExistsError(Path(directory)/"pairs")
    if isinstance(products,str) or len(products)!=2:
        raise ValueError("Expected two product names")
    if type(max_is) is not int or max_is<1 or not all(
            np.isfinite(v) and v>0 for v in (energy_window,dist_dif,ene_diff,overlap_factor)):
        raise ValueError("Invalid IS or filtering controls")
    db = json.loads(Path(ads).read_text())
    for name in (reactant,*products):
        if name not in db:
            raise ValueError(f"Unknown CatPipe species {name}")
    if (Counter(a[3] for a in db[reactant]) !=
            Counter(a[3] for name in products for a in db[name])):
        raise ValueError("Dissociation does not conserve elements")
    if not Path(graph).is_file():
        raise FileNotFoundError(graph)
    default = "_".join(sorted(products))+"_from_"+reactant
    names,base = _target(directory,products,default if prefix is None else prefix)
    _paths(base,save_initial,save_all,save_clean,forces)
    if not isinstance(initials,(CatPipeOutput,str,Path)):
        initials = list(initials)
    start = perf_counter()
    rows = sorted(_inputs(initials),key=lambda x:x[2])
    if not rows or not np.isfinite([row[2] for row in rows]).all():
        raise ValueError("Expected at least one IS with finite energy")
    site = find_site(base.parent)
    frames,parents,counts,orders = [],[],[],[]
    selected_is = {}
    for i,a,energy in rows[:max_is]:
        if energy-rows[0][2]>=energy_window:
            break
        a,order = order_atoms(a,element_order)
        if not counts:
            reference = a
        elif not np.array_equal(a.numbers,reference.numbers) or not np.allclose(a.cell,reference.cell):
            raise ValueError("IS frames require the same cell and composition")
        selected_is[i] = (a,order,energy)
        if max_fs_num and len(frames) >= max_fs_num:
            continue
        group,total = _generate(a,reactant,products,db,site,overlap_factor,geometry_device,unique_sites)
        if max_fs_num:
            group = group[:max(0, max_fs_num-len(frames))]
        counts.append(dict(parent=i,energy=energy,generated=total,initial=len(group)))
        parents.extend([i]*len(group))
        frames.extend(group)
        orders.extend([order]*len(group))
    generation_seconds = perf_counter() - start
    before_opt = perf_counter()
    relax_options = options
    if getattr(engine, "backend", None) == "turbomace":
        relax_options = dict(options, _guard_fs=True)
    reply = yield RelaxRequest(Path(directory).name, frames, orders, relax_options)
    if isinstance(reply, Exception):
        raise reply
    results, relaxation_s = reply
    from .fs_guard import RejectedFS
    rejected = [dict(frame=i, parent=parents[i], bond=frames[i].info.get("broken_bond"),
                     reason=r.reason, steps=r.steps, distance_A=r.distance)
                for i, r in enumerate(results) if isinstance(r, RejectedFS)]
    if rejected:
        base.parent.mkdir(parents=True, exist_ok=True)
        from .pipeline import _write
        _write(base.parent/"fs_rejections.json", rejected)
        if len(rejected) == len(frames):
            raise RuntimeError(f"All {len(frames)} FS candidates rejected; see fs_rejections.json")
    before_classify = perf_counter()
    def match(ids):
        return limits.match(frames,results,ids)

    out = _classify(directory, frames, results, species=names, graph=graph, prefix=base.name,
                    match=match if fs_dedup=="rmsd" else None,
                    parents=parents, exact_labels=exact_labels, geometry_device=geometry_device,
                    dist_dif=dist_dif, ene_diff=ene_diff, overlap_factor=overlap_factor,
                    save_initial=save_initial, save_all=save_all, save_clean=save_clean,
                    forces=forces)
    out.relax_wait_s = before_classify-before_opt-relaxation_s
    out.generation_seconds = generation_seconds
    out.rejections = rejected
    out.orders = orders
    out.reaction = dict(type="dissociate", reactant=reactant, products=tuple(products))
    out.broken_bonds = [a.info.get("broken_bond") for a in frames]
    # Attribute each global representative to its winning source exactly once.
    for stage, ids in (("converged", (i for i,r in enumerate(results) if r.converged)),
                       ("clean", out.indices["clean"]), ("recog", out.indices["recog"])):
        by_parent = Counter(parents[i] for i in ids)
        for info in counts:
            info[stage] = by_parent[info["parent"]]
    out.counts = counts
    before_pair = perf_counter()
    pair_wait = 0.
    if out.indices["recog"]:
        expected = sorted(products)
        if fs_dedup == "rmsd":
            out.pair_groups = pair_groups(out,expected,dist_dif,ene_diff,geometry_device)
        else:
            out.pair_groups = {j:[j] for j in out.indices["recog"] if sorted(out.labels[j])==expected}
        args = (initials, selected_is, out, db, graph, element_order, options,
                overlap_factor, site, pair_mode)
        if _overlap_pairing:
            from .parallel_ts import PairRequest
            started = perf_counter()
            result = yield PairRequest(Path(directory).name, args)
            if isinstance(result, Exception):
                raise result
            out.pairs, duration = result
            pair_wait = max(0., perf_counter() - started - duration)
            out.relax_wait_s += pair_wait
        else:
            out.pairs = _pair(*args)
    if save_pairs:
        _save(Path(directory),out.pairs,ads,graph)
    out.fs_seconds = dict(generation=generation_seconds, relaxation=relaxation_s,
                          classification=before_pair-before_classify, pairing=perf_counter()-before_pair-pair_wait)
    return out


def _bond_graph(atoms, ids):
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from((i,{"symbol":atoms[i].symbol}) for i in ids)
    if len(ids) < 2:
        return g
    from ase.data import covalent_radii
    rows, cols = np.triu_indices(len(ids), 1)
    indices = np.asarray(ids, dtype=int)
    i, j = indices[rows], indices[cols]
    dx = atoms.positions[i] - atoms.positions[j]
    if atoms.cell.orthorhombic and np.all(atoms.cell.diagonal()[atoms.pbc] > 0):
        box = atoms.cell.diagonal()[atoms.pbc]
        dx[:, atoms.pbc] -= np.rint(dx[:, atoms.pbc] / box) * box
        dist = np.linalg.norm(dx, axis=1)
    else:
        from ase.geometry import find_mic
        _, dist = find_mic(dx, atoms.cell, atoms.pbc)
    radii = covalent_radii[atoms.numbers]
    from ._chem.bond_window import HH_LIMIT
    cut = 1.15 * (radii[i] + radii[j])
    cut[(atoms.numbers[i] == 1) & (atoms.numbers[j] == 1)] = HH_LIMIT
    # Preserve ASE's scalar decision at either floating-point boundary.
    for k in np.flatnonzero((abs(dist - .1) < 1e-10) | (abs(dist - cut) < 1e-10)):
        dist[k] = atoms.get_distance(i[k], j[k], mic=True)
    bonded = (.1 < dist) & (dist <= cut)
    g.add_edges_from({tuple(sorted(pair)) for pair in zip(i[bonded].tolist(), j[bonded].tolist())})
    return g


def _cleavages(a, left, right):
    """Map the two disconnected products after cutting one reactant bridge."""
    import networkx as nx
    match = nx.algorithms.isomorphism.categorical_node_match("symbol",None)
    if not nx.is_connected(left) or nx.number_connected_components(right)!=2:
        return
    for i,j in nx.bridges(left):
        cut = left.copy()
        cut.remove_edge(i,j)
        for mapping in nx.algorithms.isomorphism.GraphMatcher(cut,right,node_match=match).isomorphisms_iter():
            perm = np.arange(len(a))
            for x,y in mapping.items():
                perm[x] = y
            yield perm,dict(broken_bond=[i,j],ads_indices=sorted(left))


def _initial_endpoint(a,order,energy,reactant,db,options):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixAtoms
    from .constraints import selection,height_limit
    from ._chem.fs_generator import get_is_index
    from ._chem.lasptools import carblocklist2strulist
    # The frame is already grouped in the requested element order.
    slab = carblocklist2strulist([_block(a,None,0)[0]])[0][0]
    ids = get_is_index(slab,reactant,db,ads_indices=grouped(a))
    if not ids:
        return None
    active = options.get("active_indices")
    height = height_limit(options.get("fix_below"),options.get("max_height_to_fix"),options.get("fix_mode"))
    fixed,_ = selection(a,order.indices(options.get("fixed_indices",())),
                        None if active is None else order.indices(active),height,allow_frozen=True)
    a = a.copy()
    a.set_constraint(FixAtoms(mask=fixed))
    a.calc = SinglePointCalculator(a,energy=energy)
    return a,(ids,[]),_bond_graph(a,ids)


def _pair(initials,selected,out,db,graph,element_order,options,factor,site,mode):
    import networkx as nx
    reactant = out.reaction["reactant"]
    p,q = out.reaction["products"]
    # Loose recognition can keep additional species for inspection, but
    # paths must still have the requested product topology.
    matches = _member_validator(graph, factor)
    finals = {}
    for j,group in out.pair_groups.items():
        members = [j] if mode=="representatives" else [v for rep in group for v in out.members[rep]]
        ends = []
        for v in members:
            ids = out.frames[v].info.get("ads_indices")
            if not ids:
                continue
            b = out.optimized(v)
            bonds = _bond_graph(b,ids)
            if nx.number_connected_components(bonds)==2:
                ends.append((v,b,(ids,[]),bonds))
        if ends:
            finals[j] = ends
    if not finals:
        return []

    starts = {}
    for i,(a,order,energy) in selected.items():
        starts[i] = []
        if isinstance(initials,CatPipeOutput):
            rep = initials.indices["recog"][i]
            ids = [rep] if mode=="representatives" else initials.members[rep]
            for u in ids:
                x,m = order_atoms(initials.optimized(u),element_order)
                endpoint = _initial_endpoint(x,m,initials.results[u].energy,reactant,db,options)
                if endpoint is not None:
                    starts[i].append((u,*endpoint))
        else:
            endpoint = _initial_endpoint(a,order,energy,reactant,db,options)
            if endpoint is not None:
                starts[i].append((i,*endpoint))

    def variants(a,b,ig,fg,ga,gb):
        for perm,meta in _cleavages(a,ga,gb):
            yield perm,dict(meta,type="dissociate",is_name=reactant,fs_name1=p,fs_name2=q)

    def sources(i,j,v,reaction):
        reaction["fs_parent"] = out.parents[v]
        return [i] if any(i in out.source_parents[k] for k in out.pair_groups[j]) else []

    def valid_members(i, j, u, v):
        if isinstance(initials, CatPipeOutput) and not matches(initials, u, initials.indices["recog"][i]):
            return False
        return matches(out, v, out.representatives[v])

    return _search(starts,finals,variants,factor,site,
                   {i:r[2] for i,r in selected.items()},
                   {j:out.results[j].energy for j in finals},sources,valid_members)
