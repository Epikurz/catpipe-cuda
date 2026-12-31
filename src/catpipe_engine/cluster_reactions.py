"""Role-aware adsorption and mapped diatomic dissociation on particles."""
import json

import networkx as nx
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import covalent_radii

from ._chem import ADS, GRAPH
from .cluster_sites import mic, unit, unfold


def molecule(name):
    rows = json.loads(ADS.read_text())[name]
    graph = json.loads(GRAPH.read_text())[name]["graph"]
    target = nx.Graph()
    for node in graph["nodes"]:
        target.add_node(tuple(node["id"]), symbol=node["id"][-1])
    for edge in graph.get("links",graph.get("edges",[])):
        target.add_edge(tuple(edge["source"]), tuple(edge["target"]))
    atoms = Atoms([row[3] for row in rows], positions=[row[:3] for row in rows])
    if sorted(atoms.get_chemical_symbols()) != sorted(nx.get_node_attributes(target,"symbol").values()):
        raise ValueError("Mismatch between ads and ads_graph")
    return atoms, target


def place(base, mol, site, angle):
    z = site.normal
    ref = base.positions[site.anchors[0]] - site.center
    if np.linalg.norm(np.cross(z,ref)) < 1e-6:
        ref = np.eye(3)[np.argmin(abs(z))]
    y = unit(np.cross(z,ref))
    x = np.cross(y,z)
    t = np.deg2rad(angle)
    axes = np.array([x*np.cos(t)+y*np.sin(t), y*np.cos(t)-x*np.sin(t), z])
    origin = mol.positions[:,2].argmin()
    height = (covalent_radii[mol.numbers[origin]] +
              np.mean(covalent_radii[base.numbers[list(site.anchors)]]))
    height *= {1:.92,2:.77,3:.66}[len(site.anchors)]
    return site.center + height*z + (mol.positions-mol.positions[origin]) @ axes


def contacts(a, n):
    r = covalent_radii[a.numbers]
    d = mic(a, a.positions[n:,None,:]-a.positions[:n])
    return np.linalg.norm(d,axis=-1)/(r[n:,None]+r[:n])


def state(a, n, target):
    """Recognize only the tracked adsorbate atoms, independent of substrate elements."""
    d = contacts(a,n)
    bound = d < 1.25
    if d.min()<.55:
        return "overlap"
    if not bound.any():
        return "desorbed"
    graph = nx.Graph()
    for i in range(n,len(a)):
        graph.add_node(i,symbol=a[i].symbol)
        for j in range(n,i):
            limit = 1.22*sum(covalent_radii[a.numbers[[i,j]]])
            if a[i].symbol==a[j].symbol=="H":
                limit = .80
            if a.get_distance(i,j,mic=True)<=limit:
                graph.add_edge(i,j)
    if not graph.number_of_edges() and len(graph)==2 and bound.any(1).all():
        return "products"
    if not nx.is_isomorphic(graph,target,node_match=nx.algorithms.isomorphism.categorical_node_match("symbol","")):
        return "changed"
    return "intact"


def relax(engine, frames, fixed, opts):
    for start in range(0,len(frames),opts.batch_size):
        batch = frames[start:start+opts.batch_size]
        results = engine.optimize(batch, fixed_indices=fixed, steps=opts.steps, fmax=opts.fmax)
        for a,r in zip(batch,results):
            a = a.copy()
            a.positions[:] = r.positions
            a.calc = SinglePointCalculator(a,energy=float(r.energy),forces=np.asarray(r.forces))
            a.info.update(converged=bool(r.converged),fmax=float(r.fmax))
            yield a


def contact_region(a,n):
    roles = set(a.arrays["role"][:n][(contacts(a,n)<1.25).any(0)])
    return "interface" if len(roles)>1 else str(next(iter(roles),"none"))


def assess(a, ids, n, graph):
    status = "unconverged"
    if a.info["converged"]:
        try:
            unfold(a[:n],ids)
        except ValueError:
            status = "fragmented_or_periodic"
        else:
            status = state(a,n,graph)
    region = contact_region(a,n)
    a.info.update(state=status,region=str(region))
    return dict(state=status,region=str(region),energy_eV=a.get_potential_energy(),fmax=a.info["fmax"])


def distinct(frames,n):
    seen = []
    for a in sorted(frames,key=lambda a:a.get_potential_energy()):
        e = a.get_potential_energy()
        d = np.linalg.norm(mic(a,a.positions[n:,None,:]-a.positions[:n]),axis=2)
        groups = list(zip(a.arrays["role"][:n],a.numbers[:n]))
        fp = np.concatenate([np.sort(d[:,[k for k,g in enumerate(groups) if g==group]],axis=1)
                             for group in sorted(set(groups))],axis=1)
        if any(abs(e-e0)<.01 and abs(fp-fp0).max()<.10 for e0,fp0 in seen):
            continue
        seen.append((e,fp))
        yield a


def product_seeds(a, n, sites, count):
    """Move either atom to an adjacent exposed site. Keep original atom order."""
    for i,j in ((n,n+1),(n+1,n)):
        candidates = []
        for k,s in enumerate(sites):
            pos = place(a[:n],a[[i]],s,0)[0]
            v = mic(a,pos-a.positions[i])
            delta = mic(a,a.positions[i]+v-a.positions[j])
            if not 2.2 <= np.linalg.norm(delta) <= 4.5 or np.linalg.norm(v)>4.5:
                continue
            b = a.copy()
            b.positions[i] += v
            if contacts(b,n).min()<.63:
                continue
            if any(np.linalg.norm(mic(a,a.positions[i]+t*v-a.positions[:n]),axis=1).min()<1.
                   for t in (.25,.5,.75)):
                continue
            b.info = dict(parent=a.info["seed"],moved=i,destination=k)
            candidates.append((np.linalg.norm(v),b))
        for _,b in sorted(candidates,key=lambda item:item[0])[:count]:
            yield b


class ParticleRules:
    """Local two-atom mode screen. Verify both downhill products by atom identity."""
    def __init__(self,n,graph,cluster,allow_support=False):
        self.allow_support = allow_support
        self.ids = [n,n+1]
        self.graph = graph
        self.cluster = cluster

    def indices(self,a):
        return self.ids

    def classify(self,a,vib):
        i,j = self.ids
        freq = float(vib.frequencies_cm1[0])
        limit = -400 if "H" in (a[i].symbol,a[j].symbol) else -100
        v = vib.mode()[self.ids]
        bond = a.get_distance(i,j,mic=True,vector=True)
        dist = float(np.linalg.norm(bond))
        stretch = float(abs((v[1]-v[0])@bond)/(max(dist*np.linalg.norm(v),1e-10)*np.sqrt(2)))
        ratio = dist / sum(covalent_radii[a.numbers[self.ids]])
        good = freq<limit and .85<ratio<1.8 and stretch>.5
        return dict(quality="good" if good else "bad",frequency_cm1=freq,good_below_cm1=limit,
                    stretch=stretch,bond_A=dist)

    def verify(self,c,rules,energy):
        ends = [c.plus,c.minus]
        if any(e is None or not e.relaxation.converged or not e.relaxation.energy<energy for e in ends):
            return dict(verified=False,reason="invalid_downhill")
        n = self.ids[0]
        try:
            for e in ends:
                unfold(e.structure[:n],self.cluster)
        except ValueError:
            return dict(verified=False,reason="cluster_changed")
        if not self.allow_support and any(not (contacts(e.structure,n)[:,self.cluster]<1.25).any()
                                          for e in ends):
            return dict(verified=False,reason="support_only")
        states = [state(e.structure,n,self.graph) for e in ends]
        ok = sorted(states)==["intact","products"]
        if not ok:
            return dict(verified=False,matched=False,states=states,reason="species")
        left,right = (ends if states[0]=="intact" else ends[::-1])
        ei,ef = left.relaxation.energy,right.relaxation.energy
        return dict(verified=True,matched=c.connected and c.initial is left,states=states,
                    initial_sign=left.sign,broken_bond=self.ids,bond_matched=True,
                    initial_region=contact_region(left.structure,n),
                    final_region=contact_region(right.structure,n),
                    energies=dict(initial_eV=ei,ts_eV=energy,final_eV=ef,
                                  barrier_eV=energy-ei,reverse_barrier_eV=energy-ef,
                                  reaction_eV=ef-ei))
