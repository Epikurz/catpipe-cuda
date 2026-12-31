"""Local CatPipe classifiers. All atom indices are zero based."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .constraints import _indices
from .ordering import AtomOrder
from ._chem import ADS, GRAPH


def write_arc(path, frames):
    from ase.geometry import cellpar_to_cell
    with Path(path).open("w") as f:
        f.write("!BIOSYM archive 2\nPBC=ON\n")
        for k, (a, energy) in enumerate(frames, 1):
            if not np.allclose(cellpar_to_cell(a.cell.cellpar()), a.cell, atol=1e-6):
                raise ValueError("CatPipe requires a standard ARC-oriented cell")
            f.write(f"     Energy {k:9d} 0.0000 {energy:18.10f}\n!DATE\nPBC")
            f.write("".join(f" {v:14.9f}" for v in a.cell.cellpar())+"\n")
            for j, (s, (x,y,z)) in enumerate(zip(a.get_chemical_symbols(),a.positions),1):
                f.write(f"{s:<3} {x:15.9f} {y:15.9f} {z:15.9f} CORE {j:4d} {s:<2} {s:<2} 0.0000 {j:4d}\n")
            f.write("end\nend\n")


def _ts_bond_limit(a, slab, rules, info):
    """Only the mapped dissociating X–H pair may use the longer TS cutoff."""
    from ._chem.vasptools import TargetBondLimit
    default = 1.60
    pair = rules.reaction.get("broken_bond")
    if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] == pair[1]
            or not all(i in rules.ids for i in pair)
            or sum(a[i].symbol == "H" for i in pair) != 1):
        return default
    from ase.data import covalent_radii
    factor = 1.70
    atoms = frozenset(tuple(slab.all[i]) for i in rules.grouping.indices(pair))
    info["target_bond_factor"] = factor
    info["target_bond_limit_A"] = float(factor * covalent_radii[a.numbers[list(pair)]].sum())
    return TargetBondLimit(atoms, factor, default)


def _heavy_bond_mode(a, reaction, ids, vector, masses):
    """Return sqrt(m)*u only for H-dominated motion with a heavy target bond."""
    bond = reaction.get("broken_bond")
    if (not isinstance(bond, (tuple, list)) or len(bond) != 2 or bond[0] == bond[1]
            or not all(i in ids for i in bond)
            or sorted(a[i].symbol for i in bond) not in (["C","C"], ["C","O"])):
        return None
    if a[int(np.linalg.norm(vector, axis=1).argmax())].symbol != "H":
        return None
    weighted = vector * np.sqrt(np.asarray(masses)[:, None])
    if int(np.linalg.norm(weighted, axis=1).argmax()) in bond:
        return weighted
    return None


def _projection(a, v, ads, surface):
    def project(dx, dv):
        length = np.linalg.norm(dx)
        return abs(float(dx @ dv))/length if length > 1e-10 else 0.
    pair = max((project(a.get_distance(i,j,mic=True,vector=True),v[j]-v[i])
                for i in ads for j in surface), default=0.)
    com = 0.
    if len(ads)>1 and len(surface):
        masses = a.get_masses()
        def difference(values):
            return (np.average(values[ads],axis=0,weights=masses[ads])
                    - np.average(values[surface],axis=0,weights=masses[surface]))
        from ase.geometry import find_mic
        dx = find_mic(a.positions-a.positions[ads[0]],a.cell,a.pbc)[0]
        com = project(difference(dx),difference(v))
    return pair, com


def diffusion_indices(a, ids, spectators=()):
    from ase.neighborlist import NeighborList, natural_cutoffs
    nl = NeighborList(natural_cutoffs(a,mult=1.4),self_interaction=False,bothways=True)
    nl.update(a)
    neighbors = set().union(*(nl.get_neighbors(i)[0].tolist() for i in ids))
    return sorted(set(ids) | (neighbors - set(spectators)))


class CatPipeRules:
    """Use CatPipe species data and classifiers without launching LASP."""
    def __init__(self, initial, final, config, reaction, *, site_root=None, mass_weighted_screen=False):
        self.mass_weighted_screen = mass_weighted_screen
        from ._chem.fs_generator import get_is_index
        from ._chem.lasptools import all2struct, readstr
        from .transfer_groups import GROUPS, identify
        from ._chem.transfer_validation import oxygen_metadata, oxygen_settings
        from ._chem.vacancy import SITE_FILE

        cfg = Path(config).resolve()
        data = json.loads(cfg.read_text())
        self.kind = reaction["type"]
        self.settings = oxygen_settings(data,reaction) if self.kind=="transfer" and reaction.get("X")!="H" else {}
        self.factor = reaction.get("overlap_factor", .7)
        # Resolve identity once for IS matching, mode classification and both descents.
        from .roles import selected
        reaction = dict(reaction)
        if self.kind in ("dissociate", "diffuse", "transfer"):
            ids = (list(reaction["is_atoms_A"]) + list(reaction["is_atoms_B"])
                   if self.kind == "transfer" and "is_atoms_A" in reaction and "is_atoms_B" in reaction
                   else reaction.get("ads_indices"))
            # A diffusion segment may move only one fragment of the marked parent.
            # Spectators still belong to that parent, but never to the moving group.
            spectators = set()
            if self.kind == "diffuse":
                spectators = set(_indices(reaction.get("spectator_indices", ()),
                                          len(initial), "spectator atoms").tolist())
                if spectators:
                    reaction["spectator_indices"] = sorted(spectators)
            if ids is not None:
                ids = sorted(_indices(ids, len(initial), "reaction atoms").tolist())
                if spectators.intersection(ids):
                    raise ValueError("Moving atoms and spectator atoms overlap")
            for endpoint in (initial, final):
                marked = selected(endpoint)
                if marked is None:
                    continue
                if ids is None:
                    ids = sorted(set(marked) - spectators)
                if set(marked) != set(ids) | spectators:
                    raise ValueError("Conflicting adsorbate indices in reaction and endpoints")
            if spectators and ids is None:
                raise ValueError("Spectators require a marked endpoint or moving atom indices")
            if ids is not None and self.kind != "transfer":
                reaction["ads_indices"] = ids
        self.reaction = reaction
        self.ads = json.loads((cfg.parent/data.get("adsjson",ADS)).read_text())
        self.graph = str(cfg.parent/data.get("graphjson", "ads_graph.json" if (cfg.parent/"ads_graph.json").exists() else GRAPH))
        root = Path(site_root or cfg.parent).resolve()
        self.site = next((p/SITE_FILE for p in (root,*root.parents) if (p/SITE_FILE).is_file()),None)
        self.ends = [initial.copy(),final.copy()]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"uncm.arc"
            write_arc(path, [(a,0.) for a in self.ends])
            if self.kind=="diffuse" and "ads_indices" in reaction:
                from collections import Counter
                self.name = reaction["is_name"]
                self.ids = sorted(_indices(reaction["ads_indices"],len(initial),"adsorbate").tolist())
                if not self.ids or Counter(initial[i].symbol for i in self.ids)!=Counter(
                        row[3] for row in self.ads[self.name]):
                    raise ValueError("Diffusing atoms do not match species")
                self.limit = -10
            elif self.kind in ("dissociate","diffuse"):
                self.name = reaction["is_name"]
                from .roles import grouped
                scope = grouped(initial,reaction.get("ads_indices"))
                ids = get_is_index(all2struct(str(path))[0][0],self.name,self.ads,ads_indices=scope)
                if not ids:
                    raise ValueError("CatPipe could not identify initial adsorbate")
                # ARC parser groups by first occurrence. External indices remain in ARC order.
                symbols = initial.get_chemical_symbols()
                self.grouping = AtomOrder.from_symbols(symbols,tuple(dict.fromkeys(symbols)))
                self.ids = sorted(self.grouping.indices(ids,inverse=True).tolist())
                if self.kind == "dissociate":
                    self.products = reaction["fs_name1"],reaction["fs_name2"]
                    self.limit = -400 if "H" in self.products else -100
                else:
                    self.limit = -10
            elif self.kind == "transfer" and reaction["X"] in GROUPS:
                groups = {key:list(reaction[key]) for key in ("is_atoms_A","is_atoms_B")}
                self.donor,self.acceptor = groups.values()
                if not self.donor or not self.acceptor:
                    raise ValueError("Transfer requires donor and acceptor indices")
                self.ids = sorted(_indices(self.donor+self.acceptor,len(initial),"transfer").tolist())
                self.limit = -400
                if reaction["X"] != "H":
                    self.limit = self.settings["o_transfer_freq_min"]
                    if reaction["X"] == "O":
                        self.metadata = oxygen_metadata(*readstr(str(path)),groups,self.settings)
                    else:
                        mapped = identify(initial, final, self.donor, self.acceptor,
                                          self.settings["o_transfer_bond_factor"], reaction["X"])
                        self.metadata = dict(**groups, **mapped, active_atoms=self.ids,
                                             symbols=initial.get_chemical_symbols())
            else:
                raise ValueError("Expected dissociate, diffuse or supported transfer")

    def indices(self, a):
        if self.kind != "diffuse":
            return self.ids
        return diffusion_indices(a, self.ids, self.reaction.get("spectator_indices", ()))

    def classify(self, a, vib):
        from ._chem.anal_freq import anal_mode, get_bond
        from ._chem.lasptools import all2struct
        from ._chem.arc_geometry import ts_geometry_issues
        from ._chem.transfer_validation import classify_hydrogen_mode, classify_oxygen_mode

        freq, v = float(vib.frequencies_cm1[0]), vib.mode()
        info = dict(quality="bad",frequency_cm1=freq,good_below_cm1=self.limit,
                    dominant_atom=int(np.linalg.norm(v,axis=1).argmax()))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ts, vector = root/"input.arc",root/"vector.out"
            if self.site:
                (root/self.site.name).write_bytes(self.site.read_bytes())
            write_arc(root/"uncm.arc",[(x,0.) for x in self.ends])
            write_arc(ts,[(a,0.)])
            issues = ts_geometry_issues(str(ts),factor=self.factor)
            if issues:
                return dict(info,reason="geometry",issues=issues)
            if freq >= -10:
                return dict(info,reason="no_imaginary")
            if self.kind == "dissociate":
                if freq >= self.limit:
                    return dict(info,reason="weak_mode")
                slab = all2struct(str(ts))[0][0]
                limit = _ts_bond_limit(a, slab, self, info)
                scope = self.grouping.indices(self.ids).tolist() if "ads_indices" in self.reaction else None

                def evaluate_mode(displacement):
                    with vector.open("w") as f:
                        f.write(f" ******mode 1 ******\n{freq} cm**-1\n")
                        np.savetxt(f,self.grouping.vectors(displacement))
                    return anal_mode(str(ts),str(vector),self.name,*self.products,self.ads,
                                     self.graph,bmax=limit,freq_min=self.limit,overlap_factor=self.factor,ads_indices=scope)

                quality = evaluate_mode(v)
                # A moving methyl fragment can have its largest displacement on H.
                # Use kinetic participation only for classification, never as a Dimer axis.
                if self.mass_weighted_screen and quality != "good":
                    weighted = _heavy_bond_mode(a, self.reaction, self.ids, v, vib.masses)
                    if weighted is not None:
                        info["mass_dominant_atom"] = int(np.linalg.norm(weighted,axis=1).argmax())
                        if evaluate_mode(weighted) == "good":
                            info.update(cartesian_quality=quality, mass_assisted=True)
                            quality = "good"
                bonds = get_bond(slab,self.name,*self.products,self.ads,bmax=limit,ads_indices=scope)
                info["bonds"] = []
                for i,j,axis,length in bonds:
                    i,j = self.grouping.indices([i,j],inverse=True).tolist()
                    dots = [float(v[k] @ axis[0])/max(length*np.linalg.norm(v[k]),1e-15) for k in (i,j)]
                    info["bonds"].append(dict(pair=[i,j],distance_A=float(length),
                                              cosines=dots,product=float(np.prod(dots))))
                if info.get("mass_assisted") and not any(
                        set(b["pair"]) == set(self.reaction["broken_bond"]) and b["product"] < -.6
                        for b in info["bonds"]):
                    quality = info["cartesian_quality"]
                    info["mass_assisted"] = False
            elif self.kind == "diffuse":
                surface = sorted(set(vib.active_indices.tolist())-set(self.ids))
                pair,com = _projection(a,v,self.ids,surface)
                best = max(pair,com)
                info.update(surface=surface,pair_projection=pair,com_projection=com)
                quality = "good" if best>=.5 else "medium" if best>=.3 else "bad"
            elif self.reaction["X"] == "H":
                quality = classify_hydrogen_mode(a,v,freq,self.donor,self.acceptor)
            else:
                modes = [(vib.mode(i),float(f)) for i,f in enumerate(vib.frequencies_cm1)]
                quality,_,info["oxygen" if self.reaction["X"]=="O" else "transfer"] = classify_oxygen_mode(a,modes,self.metadata,self.settings)
        return dict(info,quality=quality)
