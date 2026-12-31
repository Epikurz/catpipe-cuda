"""In-memory CatPipe selection and optional stage archives for GPU relaxation."""
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .fs_guard import RejectedFS
from .roles import mark, grouped, selected
from .relax_queue import RelaxRequest, relax_stage
from .ordering import ELEMENT_ORDER, order_atoms
from ._chem import GRAPH
from .lasp_output import HEADER, _block, _publish


@dataclass
class CatPipeOutput:
    frames: list
    results: list
    indices: dict
    files: dict
    orders: list = field(default_factory=list)
    parents: list = field(default_factory=list)
    counts: list = field(default_factory=list)
    representatives: list = field(default_factory=list)
    members: dict = field(default_factory=dict)
    source_parents: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    reaction: dict = field(default_factory=dict)
    broken_bonds: list = field(default_factory=list)
    pair_groups: dict = field(default_factory=dict)
    pairs: list = field(default_factory=list)
    generation_seconds: float | None = None
    fs_seconds: dict = field(default_factory=dict)
    relax_wait_s: float = 0.
    rejections: list = field(default_factory=list)

    @property
    def recognized(self):
        """Return optimized ASE Atoms with energy, force and stress attached."""
        return [self.optimized(i) for i in self.indices["recog"]]

    def optimized(self, i):
        """Reconstruct any optimized candidate, including non-representative members."""
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.constraints import FixAtoms
        a,r = self.frames[i],self.results[i]
        if isinstance(r, RejectedFS):
            raise ValueError(f"Rejected FS frame {i}: {r.reason}")
        x = Atoms(numbers=a.numbers,positions=r.positions,cell=a.cell,pbc=a.pbc)
        ids = selected(a)
        if ids is not None:
            mark(x, ids)
        if r.active_indices is not None:
            x.set_constraint(FixAtoms(mask=~np.isin(np.arange(len(x)),r.active_indices)))
        x.calc = SinglePointCalculator(x,energy=r.energy,forces=r.forces,stress=r.stress)
        return x


def _dedup(blocks, eligible, target, dist_dif, ene_diff, geometry_device, match=None, roles=None):
    from ._chem.lasptools import ALLSTR, carblocklist2strulist

    if not eligible:
        return None,[]
    archive = ALLSTR([])
    archive.allstrfile = str(target)
    archive.blocked = [blocks[i] for i in eligible]
    archive.allstr = carblocklist2strulist(archive.blocked)
    if len(archive.allstr)!=len(eligible):
        raise ValueError("CatPipe could not parse every optimized structure")
    if roles is not None:
        for slab, _, idx in archive.allstr:
            if roles[idx] is not None:
                slab.ads_indices = roles[idx]
    if match is None:
        archive.delsame(dist_dif=dist_dif,ene_diff=ene_diff,device=geometry_device)
    else:
        from ._chem.vacancy import find_site
        site = find_site(target.parent)
        ids = [eligible[k] for k,row in enumerate(archive.allstr)
               if site is None or site.accepts(row[0])]
        local = {i:k for k,i in enumerate(eligible)}
        mapping = match(ids)
        archive.representatives = {local[i]:local[j] for i,j in mapping.items()}
        archive.cleanstr = [archive.allstr[local[i]] for i,j in mapping.items() if i == j]
    clean = [eligible[row[2]] for row in archive.cleanstr]
    return archive,clean


def _selection(blocks, eligible, species, graph, target, dist_dif, ene_diff, overlap_factor, *, geometry_device, exact, match=None, frames=None):
    from ._chem.vacancy import find_site, block_atoms

    roles = [grouped(frames[i]) for i in eligible] if frames is not None else None
    archive,clean = _dedup(blocks,eligible,target,dist_dif,ene_diff,geometry_device,match,roles)
    representatives = [None] * len(blocks)
    if not clean:
        return [], [], representatives, {}
    for idx, rep in archive.representatives.items():
        representatives[eligible[idx]] = eligible[rep]
    # Isolated carbon has no label alongside other adsorbates on carbides.
    expected = [name for name in species if name != "C"]
    wanted = Counter(expected)
    # Keep the original block indices from delsame, even after energy sorting.
    archive.allstr = archive.cleanstr
    labels = archive.recog(str(graph),overlap_factor=overlap_factor,device=geometry_device,
                           ads_by_frame=roles)
    rejected = {r["frame"]-1 for r in archive.geometry_rejections}
    site = find_site(target.parent)
    selected = []
    for row,names in zip(archive.allstr,labels,strict=True):
        idx = row[2]
        if idx in rejected:
            continue
        if exact and species.count("C") > sum(a[3] == "C" for a in row[0].all):
            continue
        if roles is not None and roles[idx] is not None:
            matches = Counter(names) == Counter(species) if exact else Counter(species) <= Counter(names)
        elif expected:
            matches = Counter(names) == wanted if exact else set(expected).issubset(names)
        else:
            matches = archive._is_adsorbed_c(row[0]) and (not exact or names == ["C"])
        if matches and (site is None or site.accepts(block_atoms(archive.blocked[idx]))):
            selected.append(eligible[idx])
    return clean, selected, representatives, dict(zip(clean, labels, strict=True))


def _target(directory,species,prefix):
    names = [species] if isinstance(species,str) else list(species)
    if not names or not all(isinstance(s,str) and s for s in names):
        raise ValueError("Specify at least one CatPipe species")
    name = "_".join(sorted(names)) if prefix is None else prefix
    if not name or Path(name).name != name or name in (".",".."):
        raise ValueError("Expected a simple filename prefix")
    return names, Path(directory)/name


def _paths(base,save_initial,save_all,save_clean,forces):
    stages = dict(initial=save_initial,all=save_all,clean=save_clean,recog=True)
    paths = {key:base.parent/f"{base.name}_{key}.dmol-arc" for key in stages}
    for stage,enabled in stages.items():
        if enabled:
            path = paths[stage]
            if path.exists():
                raise FileExistsError(path)
            if forces and stage!="initial" and path.with_suffix(".allfor.arc").exists():
                raise FileExistsError(path.with_suffix(".allfor.arc"))
    return stages,paths


def export_catpipe(directory,frames,results,*,species,element_order=ELEMENT_ORDER,**options):
    """Order already optimized frames and their results as a single operation."""
    ordered, aligned, orders = [], [], []
    for frame, result in zip(frames,results,strict=True):
        a, order = order_atoms(frame,element_order)
        active = result.active_indices
        aligned.append(replace(result, positions=order.vectors(result.positions),
                               forces=order.vectors(result.forces),
                               active_indices=None if active is None else order.indices(active)))
        ordered.append(a)
        orders.append(order)
    out = _classify(directory,ordered,aligned,species=species,**options)
    out.orders = orders
    return out


def _classify(directory,frames,results,*,species,graph=GRAPH,prefix=None,parents=None,match=None,
                   save_initial=False,save_all=False,save_clean=False,forces=False,
                   exact_labels=True,geometry_device="auto",dist_dif=.2,ene_diff=.1,overlap_factor=.7):
    """Classify converged results once. Save only nonempty requested stages."""
    species,base = _target(directory,species,prefix)
    if not all(np.isfinite(x) and x>0 for x in (dist_dif,ene_diff,overlap_factor)):
        raise ValueError("Invalid geometry or deduplication thresholds")
    frames,results = list(frames),list(results)
    pairs = [(None, None) if isinstance(r, RejectedFS) else _block(a,r,i,forces) for i,(a,r) in enumerate(zip(frames,results,strict=True))]
    if parents is not None and len(parents) != len(frames):
        raise ValueError("Expected one parent per candidate")
    if not pairs and parents is None:
        raise ValueError("No input structures")
    if any(not np.array_equal(np.sort(a.numbers),np.sort(frames[0].numbers)) for a in frames):
        raise ValueError("CatPipe deduplication requires a common composition")
    eligible = [i for i,r in enumerate(results) if r.converged]
    stages,paths = _paths(base,save_initial,save_all,save_clean,forces)
    clean, recog, mapping, labels = _selection(
        [s for s,_ in pairs], eligible, species, graph, paths["recog"],
        dist_dif, ene_diff, overlap_factor, geometry_device=geometry_device, exact=exact_labels,match=match,frames=frames)
    out = _export(frames,results,pairs,stages,paths,forces,clean,recog)
    out.representatives = mapping
    out.labels = labels
    out.members = {rep: [] for rep in clean}
    for i, rep in enumerate(mapping):
        if rep is not None:
            out.members[rep].append(i)
    if parents is not None:
        out.parents = list(parents)
        out.source_parents = {r: sorted({parents[i] for i in ids})
                              for r, ids in out.members.items()}
    return out


def _export(frames,results,pairs,stages,paths,forces,clean,recog):
    ids = list(range(len(frames)))
    valid = [i for i in ids if not isinstance(results[i], RejectedFS)]
    indices = dict(initial=ids,all=valid,clean=clean,recog=recog)
    files,content = {},{}
    for stage,enabled in stages.items():
        keep = indices[stage]
        if not enabled or not keep:
            continue
        path = paths[stage]
        files[stage] = path
        content[path] = [[HEADER]] + [
            _block(frames[i],None,i)[0] if stage=="initial" else pairs[i][0] for i in keep]
        if forces and stage!="initial":
            force_path = path.with_suffix(".allfor.arc")
            files[stage+"_forces"] = force_path
            content[force_path] = [pairs[i][1] for i in keep]
    _publish(content)
    return CatPipeOutput(frames,results,indices,files)


def _candidate_atoms(slab):
    from ase import Atoms
    atoms = slab.getall()
    a = Atoms([x[3] for x in atoms],scaled_positions=[x[:3] for x in atoms],
                 cell=slab.vector,pbc=True)
    if hasattr(slab, "ads_indices"):
        mark(a, slab.ads_indices)
    return a


@relax_stage
def optimize_catpipe(engine,structures,directory,*,species,element_order=ELEMENT_ORDER,graph=GRAPH,prefix=None,
                     save_initial=False,save_all=False,save_clean=False,forces=False,
                     exact_labels=True,geometry_device="auto",dist_dif=.2,ene_diff=.1,overlap_factor=.7,**options):
    """Accept ASE/Engine frames or CatPipe ads_generator.ads_stru and gen_dis output."""
    species,base = _target(directory,species,prefix)
    _paths(base,save_initial,save_all,save_clean,forces)
    if not Path(graph).is_file():
        raise FileNotFoundError(graph)
    frames,orders = [],[]
    for a in structures:
        if not hasattr(a,"numbers"):
            a = _candidate_atoms(a)
        frame,order = order_atoms(a,element_order)
        frames.append(frame)
        orders.append(order)
    if not frames:
        raise ValueError("No input structures")
    from time import perf_counter
    start = perf_counter()
    reply = yield RelaxRequest(Path(directory).name, frames, orders, options)
    if isinstance(reply, Exception):
        raise reply
    results, relaxation_s = reply
    wait = perf_counter()-start-relaxation_s
    out = _classify(directory,frames,results,species=species,graph=graph,prefix=base.name,
                          save_initial=save_initial,save_all=save_all,save_clean=save_clean,
                          forces=forces,exact_labels=exact_labels,geometry_device=geometry_device,dist_dif=dist_dif,ene_diff=ene_diff,overlap_factor=overlap_factor)
    out.relax_wait_s = wait
    out.orders = orders
    return out
