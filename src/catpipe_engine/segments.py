"""Classify a relaxed NEB segment in the original endpoint atom numbering."""
from collections import Counter

import numpy as np

from ._chem.transfer_validation import _bonds, oxygen_overrides


def _graph(a, ids, factor):
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from((i, {"symbol":a[i].symbol}) for i in ids)
    g.add_edges_from(_bonds(a,ids,factor))
    return g


def _name(graph, db, preferred, factor):
    import networkx as nx
    from ase import Atoms
    symbols = Counter(nx.get_node_attributes(graph,"symbol").values())
    match = nx.algorithms.isomorphism.categorical_node_match("symbol",None)
    candidates = []
    for name, rows in db.items():
        if name.endswith("_tilt") or Counter(row[3] for row in rows)!=symbols:
            continue
        a = Atoms([r[3] for r in rows],positions=[r[:3] for r in rows])
        if nx.is_isomorphic(graph,_graph(a,list(range(len(a))),factor),node_match=match):
            if name in preferred:
                return name
            candidates.append(name)
    return candidates[0] if len(candidates)==1 else None


def _contacts(a, group, slab):
    from ase.data import covalent_radii
    radii = covalent_radii[a.numbers]
    return sorted([i,j] for i in group for j,d in zip(slab,a.get_distances(i,slab,mic=True))
                  if d <= 1.2*(radii[i]+radii[j]))


def infer_segment(initial, final, rules):
    """Return a segment reaction and evidence, or a diagnostic unknown."""
    import networkx as nx
    from ase.geometry import find_mic

    ids = sorted(map(int,rules.ids))
    parent = rules.reaction
    factor = 1.15
    if parent["type"]=="transfer":
        factor = rules.settings["o_transfer_bond_factor"] if parent["X"]=="O" else 1.25
    left,right = (_graph(a,ids,factor) for a in (initial,final))
    def edges(g):
        return {tuple(sorted(e)) for e in g.edges}
    lost = sorted(edges(left)-edges(right))
    gained = sorted(edges(right)-edges(left))
    evidence = dict(lost=lost,gained=gained,bond_factor=factor)
    common = dict(overlap_factor=rules.factor)

    def unknown(reason):
        return {"type":"unknown"},dict(evidence,reason=reason)

    def name(g):
        return _name(g,rules.ads,[parent.get(k) for k in ("is_name","fs_name1","fs_name2")],factor)

    if len(lost)==1 and not gained:
        if not nx.is_connected(left) or nx.number_connected_components(right)!=2:
            return unknown("not_single_fragment_cleavage")
        reactant = name(left)
        products = [name(right.subgraph(group)) for group in nx.connected_components(right)]
        if not reactant or not all(products):
            return unknown("ambiguous_species")
        if parent["type"]=="dissociate":
            expected = [parent["fs_name1"],parent["fs_name2"]]
            if reactant!=parent["is_name"] or sorted(expected)!=sorted(products):
                return unknown("different_products")
            products = expected
        return dict(common,type="dissociate",is_name=reactant,fs_name1=products[0],
                    fs_name2=products[1],broken_bond=list(lost[0]),ads_indices=ids),evidence

    if len(lost)==len(gained)==1:
        shared = set(lost[0]) & set(gained[0])
        if len(shared)!=1:
            return unknown("unrelated_bonds")
        x = shared.pop()
        d = next(i for i in lost[0] if i!=x)
        a = next(i for i in gained[0] if i!=x)
        donor = nx.node_connected_component(left,x)
        acceptor = nx.node_connected_component(left,a)
        if (initial[x].symbol not in ("H","O") or donor & acceptor or
                len(donor)+len(acceptor)!=len(ids) or left.degree(x)!=1 or right.degree(x)!=1):
            return unknown("unsupported_transfer")
        return dict(common,type="transfer",X=initial[x].symbol,is_atoms_A=sorted(donor),
                    is_atoms_B=sorted(acceptor),centers=[dict(x=x,donor=d,acceptor=a)],
                    **oxygen_overrides(parent)),evidence

    if lost or gained:
        return unknown("unsupported_bond_changes")

    slab = sorted(set(range(len(initial)))-set(ids))
    if not slab:
        return unknown("no_surface")
    evidence["fragments"] = []
    moving = []
    delta = find_mic(final.positions-initial.positions,initial.cell,initial.pbc)[0]
    for group in nx.connected_components(left):
        group = sorted(group)
        before,after = (_contacts(a,group,slab) for a in (initial,final))
        neighbors = sorted({j for _,j in before+after})
        if not before or not after:
            return unknown("no_surface_contact")
        shift = np.average(delta[group],axis=0,weights=initial.get_masses()[group])
        distance = float(np.linalg.norm(shift-delta[neighbors].mean(axis=0)))
        evidence["fragments"].append(dict(indices=group,contacts_before=before,
                                          contacts_after=after,relative_move_A=distance))
        if before!=after and distance>=.15:
            moving.append(group)
    if len(moving)!=1:
        return unknown("multiple_mobile_fragments" if moving else "no_clear_site_change")
    group = moving[0]
    species = name(left.subgraph(group))
    if not species:
        return unknown("ambiguous_species")
    return dict(common,type="diffuse",is_name=species,ads_indices=group,
                spectator_indices=sorted(set(ids)-set(group))),evidence
