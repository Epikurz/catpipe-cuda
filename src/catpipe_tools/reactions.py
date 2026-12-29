"""Enumerate A <=> B + C by cutting one edge of an element-labelled graph.

This is a connectivity model, not a chemical feasibility or TS prediction model.
Both fragments must match complete connected species graphs in the library.
"""

from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
import json
import math
from numbers import Real
import re

from ase.data import atomic_numbers
import networkx as nx


def parse_formula(formula):
    """Parse an entire neutral formula, including repeated groups and brackets.

    Charges, isotope prefixes and species-name suffixes must never be silently
    skipped. Named species can provide a separate ``formula`` in their entry.
    """
    if not isinstance(formula, str) or not formula:
        raise ValueError("formula must be a nonempty string")
    tokens = re.findall(r"[A-Z][a-z]?|[1-9][0-9]*|[()[\]]", formula)
    if "".join(tokens) != formula:
        raise ValueError(f"unsupported formula syntax: {formula!r}")
    pos = 0

    def group(closing=None):
        nonlocal pos
        counts = Counter()
        while pos < len(tokens) and tokens[pos] != closing:
            token = tokens[pos]
            pos += 1
            if token in ("(", "["):
                sub = group(")" if token == "(" else "]")
            elif token in atomic_numbers and token != "X":
                sub = Counter({token: 1})
            else:
                raise ValueError(f"invalid element or group in formula {formula!r}: {token}")
            multiplier = 1
            if pos < len(tokens) and tokens[pos].isdigit():
                multiplier = int(tokens[pos])
                pos += 1
            counts.update({element: count * multiplier for element, count in sub.items()})
        if not counts or (closing is not None and pos == len(tokens)):
            raise ValueError(f"empty or unclosed group in formula {formula!r}")
        if closing is not None:
            pos += 1
        return counts

    return dict(group())


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_ads_graph(filepath):
    with open(filepath, encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=_unique_object)


def is_element_conserved(species_list):
    """Return unique formula-conserved pairs, allowing B == C."""
    names = sorted(set(species_list))
    compositions = {name: Counter(parse_formula(name)) for name in names}
    return [
        {"is_name": a, "fs_candidates": [b, c]}
        for a in names for b, c in combinations_with_replacement(names, 2)
        if compositions[a] == compositions[b] + compositions[c]
    ]


def _node_id(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("node IDs must be [x, y, z, element]")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
           for v in value[:3]):
        raise ValueError("node coordinates must be finite numbers")
    if not isinstance(value[3], str) or value[3] not in atomic_numbers or value[3] == "X":
        raise ValueError(f"invalid node element: {value[3]!r}")
    return tuple(value)


def graph_to_nx(graph_data):
    """Validate and convert a connected, simple, unweighted ads_graph graph.

    Keep array indices as node labels so optional atom maps address the input.
    Chemical attributes beyond element identity are rejected rather than lost.
    """
    if not isinstance(graph_data, dict):
        raise ValueError("graph must be an object")
    if graph_data.get("directed", False) is not False or graph_data.get("multigraph", False) is not False:
        raise ValueError("only undirected simple graphs are supported")
    nodes = graph_data.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("graph must contain a nonempty nodes list")
    graph = nx.Graph()
    indices = {}
    for index, node in enumerate(nodes):
        if not isinstance(node, dict) or "id" not in node:
            raise ValueError(f"node {index} must contain an id")
        if set(node) - {"id"}:
            raise ValueError("node attributes beyond id are unsupported in the connectivity model")
        identity = _node_id(node["id"])
        if identity in indices:
            raise ValueError(f"duplicate node ID: {identity!r}")
        indices[identity] = index
        graph.add_node(index, element=identity[3])
    for link in node_link_edges(graph_data):
        if not isinstance(link, dict) or not {"source", "target"} <= link.keys():
            raise ValueError("each edge must contain source and target")
        if set(link) - {"source", "target"}:
            raise ValueError("edge attributes (including bond orders) are unsupported in the connectivity model")
        source, target = _node_id(link["source"]), _node_id(link["target"])
        if source not in indices or target not in indices:
            raise ValueError("edge endpoint does not refer to an existing node")
        u, v = indices[source], indices[target]
        if u == v:
            raise ValueError("self-loops are not supported")
        if graph.has_edge(u, v):
            raise ValueError("duplicate edges are not supported")
        graph.add_edge(u, v)
    if not nx.is_connected(graph):
        raise ValueError("species graph must be connected")
    return graph, nx.get_node_attributes(graph, "element")


def _composition(graph):
    return Counter(nx.get_node_attributes(graph, "element").values())


def _signature(graph):
    return (tuple(sorted(_composition(graph).items())), graph.number_of_edges())


def _matcher(left, right):
    return nx.isomorphism.GraphMatcher(
        left, right, node_match=lambda a, b: a["element"] == b["element"])


def _edge_splits(graph):
    # Exactly the bridges can split a connected graph into two components.
    for u, v in sorted(tuple(sorted(edge)) for edge in nx.bridges(graph)):
        cut = graph.copy()
        cut.remove_edge(u, v)
        parts = list(nx.connected_components(cut))
        yield (u, v), cut.subgraph(parts[0]), cut.subgraph(parts[1])


def _matching_split(a, b, c):
    for _, left, right in _edge_splits(a):
        for first, second in ((left, right), (right, left)):
            if _matcher(first, b).is_isomorphic() and _matcher(second, c).is_isomorphic():
                return set(first), set(second)
    return None


def can_form_by_edge(a_graph, b_graph, c_graph):
    """Whether exactly one broken edge leaves complete graphs B and C."""
    a, b, c = (graph_to_nx(data)[0] for data in (a_graph, b_graph, c_graph))
    return _matching_split(a, b, c) is not None


def find_common_nodes(a_graph, b_graph, c_graph):
    """Return parent IDs of a verified B/C split, checking both complements."""
    a, b, c = (graph_to_nx(data)[0] for data in (a_graph, b_graph, c_graph))
    parts = _matching_split(a, b, c)
    if parts is None:
        return [], []
    return tuple([tuple(a_graph["nodes"][i]["id"]) for i in sorted(part)] for part in parts)


def determine_fs_order(a_graph, b_graph, c_graph):
    """Legacy geometry helper; not used to decide reaction existence/order."""
    b_part, c_part = find_common_nodes(a_graph, b_graph, c_graph)
    if not b_part or not c_part:
        return None, None
    return (0, 1) if min(n[2] for n in b_part) < min(n[2] for n in c_part) else (1, 0)


def _validated_species(name, entry):
    if not isinstance(name, str) or not name or not isinstance(entry, dict) or "graph" not in entry:
        raise ValueError("each named species must contain a graph")
    graph = graph_to_nx(entry["graph"])[0]
    composition = _composition(graph)
    if parse_formula(entry.get("formula", name)) != composition:
        raise ValueError("formula element counts do not match graph nodes")
    if "component" in entry:
        component = entry["component"]
        if not isinstance(component, dict) or any(
            element not in atomic_numbers or element == "X" or isinstance(count, bool)
            or not isinstance(count, int) or count < 0
            for element, count in component.items()
        ):
            raise ValueError("component must contain element symbols and nonnegative integer counts")
        if {element: count for element, count in component.items() if count} != composition:
            raise ValueError("component element counts do not match graph nodes")
    return graph


def generate_all_reactions(ads_graph_path, species_list=None, *, include_mappings=False):
    """Enumerate unique A -> B + C relations within the selected species library.

    Products and results are sorted by name, independent of node/edge/JSON order
    and coordinates. B == C is allowed. Unknown selections and malformed input
    raise ValueError. An entry's optional ``formula`` permits named isomers.

    ``include_mappings`` adds every matching broken-edge partition, with one
    isomorphism per fragment (not all symmetry-equivalent atom permutations).
    Maps are lists: product node index -> parent node index, in input order.
    """
    data = load_ads_graph(ads_graph_path)
    if not isinstance(data, dict):
        raise ValueError("ads_graph must be an object keyed by species name")
    graphs = {}
    for name, entry in data.items():
        try:
            graphs[name] = _validated_species(name, entry)
        except ValueError as exc:
            raise ValueError(f"species {name!r}: {exc}") from exc
    if species_list is None:
        names = sorted(graphs)
    else:
        if isinstance(species_list, (str, bytes)):
            raise ValueError("species_list must be a sequence of species names")
        names = sorted(set(species_list))
        unknown = set(names) - graphs.keys()
        if unknown:
            raise ValueError(f"unknown species in selection: {sorted(unknown)!r}")
    index = defaultdict(list)
    for name in names:
        index[_signature(graphs[name])].append(name)

    reactions = {}
    for parent in names:
        for bond, left, right in _edge_splits(graphs[parent]):
            matches = []
            for fragment in (left, right):
                found = []
                for name in index[_signature(fragment)]:
                    matcher = _matcher(fragment, graphs[name])
                    mapping = next(matcher.isomorphisms_iter(), None)
                    if mapping is not None:
                        # GraphMatcher maps parent indices to species indices.
                        inverse = {v: k for k, v in mapping.items()}
                        found.append((name, [inverse[i] for i in range(len(inverse))]))
                matches.append(found)
            for (b, b_map), (c, c_map) in product(*matches):
                if b > c:
                    b, c, b_map, c_map = c, b, c_map, b_map
                key = (parent, b, c)
                reaction = reactions.setdefault(key, {
                    "is_name": parent, "fs_name1": b, "fs_name2": c})
                if include_mappings:
                    reaction.setdefault("channels", []).append({
                        "broken_bond": list(bond), "fs1_to_is": b_map, "fs2_to_is": c_map})
    return [reactions[key] for key in sorted(reactions)]


def node_link_edges(data):
    """Read explicit connectivity; malformed/ambiguous graphs must not lose bonds."""
    present = [key for key in ("links", "edges") if key in data]
    if not present:
        raise ValueError("node-link graph must contain 'links' or 'edges'")
    if any(not isinstance(data[key], list) for key in present):
        raise ValueError("node-link 'links'/'edges' must be lists")
    if len(present) == 2 and data["links"] != data["edges"]:
        raise ValueError("node-link graph has conflicting 'links' and 'edges'")
    return data[present[0]]


def duplicate_species(entries):
    """Group by element-preserving graph isomorphism, ignoring coordinates."""
    groups = defaultdict(list)
    for name, entry in entries.items():
        graph = graph_to_nx(entry["graph"])[0]
        key = tuple(sorted(_composition(graph).items())), graph.number_of_edges()
        bucket = groups[key]
        for reference, names in bucket:
            if _matcher(graph, reference).is_isomorphic():
                names.append(name)
                break
        else:
            bucket.append((graph, [name]))
    return [names for groupset in groups.values() for _, names in groupset if len(names)>1]


def check_library(entries):
    duplicates = duplicate_species(entries)
    if duplicates:
        raise ValueError("同一键图存在多个名称，请合并为同名构型：" +
                         "，".join(" / ".join(group) for group in duplicates))
