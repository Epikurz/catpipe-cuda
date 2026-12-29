"""Single attachment transfers. Atom indices always refer to the initial endpoint."""
from collections import Counter

# The first atom is the attachment atom. Only these connected motifs are supported.
GROUPS = {"H": "H", "O": "O", "C": "C", "OH": "OH", "NH": "NH",
          "NH2": "NHH", "CH3": "CHHH", "CHO": "CHO"}


def cuts(graph, nodes, name):
    """Yield a rooted pendant group and its external neighbour after one cut."""
    symbols = GROUPS[name]
    sub = graph.subgraph(nodes)
    for x in nodes:
        if sub.nodes[x]["symbol"] != symbols[0] or sub.degree(x) != len(symbols):
            continue
        for partner in sub[x]:
            leaves = set(sub[x]) - {partner}
            if any(sub.degree(i) != 1 for i in leaves):
                continue
            if Counter(sub.nodes[i]["symbol"] for i in leaves) == Counter(symbols[1:]):
                yield x, partner, leaves | {x}


def identify(initial, final, donor, acceptor, factor, expected=None):
    """Recover the center independently of saved metadata from mapped endpoints."""
    import networkx as nx
    from ._chem.transfer_validation import _bonds
    ids = sorted(donor + acceptor)
    if (not donor or not acceptor or len(set(ids)) != len(ids)
            or initial.get_chemical_symbols() != final.get_chemical_symbols()):
        raise ValueError("Invalid transfer groups or endpoint order")
    left, right = (_bonds(a, ids, factor) for a in (initial, final))
    lost, gained = left-right, right-left
    if len(lost) != 1 or len(gained) != 1:
        raise ValueError("Transfer requires exactly one broken and one formed bond")
    old, new = map(set, (next(iter(lost)), next(iter(gained))))
    if len(old & new) != 1:
        raise ValueError("Transfer requires a common attachment atom")
    x, = old & new
    d, = old-new
    a, = new-old
    graph = nx.Graph()
    graph.add_nodes_from((i, dict(symbol=initial[i].symbol)) for i in ids)
    graph.add_edges_from(left)
    if (a not in acceptor or x not in donor or d not in donor or
            nx.node_connected_component(graph,x) != set(donor) or
            nx.node_connected_component(graph,a) != set(acceptor)):
        raise ValueError("Transfer center does not connect donor and acceptor")
    for name in GROUPS:
        if expected is not None and expected != name:
            continue
        for root, partner, moved in cuts(graph, donor, name):
            if (root,partner) == (x,d):
                return dict(X=name, transferred_atoms=sorted(moved),
                            fs_atoms_A=sorted(set(donor)-moved), fs_atoms_B=sorted(set(acceptor)|moved),
                            centers=[dict(x=x, donor=d, acceptor=a)])
    raise ValueError("Unsupported or mismatched transferred group")
