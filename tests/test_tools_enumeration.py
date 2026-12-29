"""Single-edge reaction enumeration: exactness, invariance, and input errors."""

from collections import Counter
import copy
from itertools import combinations_with_replacement, product
import json
import random

import networkx as nx
import pytest

from catpipe_tools import reactions
from catpipe_tools.plans import DATA as CHEM_DATA


DATA = CHEM_DATA / "ads_graph.json"


def entry(elements, bonds, formula=None):
    ids = [[i, 0, i, element] for i, element in enumerate(elements)]
    result = {"graph": {
        "nodes": [{"id": identity} for identity in ids],
        "links": [{"source": ids[a], "target": ids[b]} for a, b in bonds],
    }, "component": dict(Counter(elements))}
    if formula is not None:
        result["formula"] = formula
    return result


def write_model(tmp_path, model):
    path = tmp_path / "ads_graph.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    return path


def relation_keys(result):
    return {(r["is_name"], tuple(sorted((r["fs_name1"], r["fs_name2"])))) for r in result}


def independent_graphs(model):
    # Deliberately do not use the production reader or formula parser.
    graphs = {}
    for name, value in model.items():
        data = value["graph"]
        graph = nx.Graph()
        for node in data["nodes"]:
            graph.add_node(tuple(node["id"]), element=node["id"][3])
        for bond in data.get("links", data.get("edges", [])):
            graph.add_edge(tuple(bond["source"]), tuple(bond["target"]))
        graphs[name] = nx.convert_node_labels_to_integers(graph)
    return graphs


def independent_join_oracle(model):
    """Build all B+C unions, add every possible interfragment edge, match A.

    This constructs parents instead of using the production bridge/cut/index
    algorithm. Full graph isomorphism enforces all internal and external edges.
    """
    graphs = independent_graphs(model)
    counts = {name: Counter(nx.get_node_attributes(g, "element").values())
              for name, g in graphs.items()}
    result = set()
    for b, c in combinations_with_replacement(sorted(graphs), 2):
        joined = nx.disjoint_union(graphs[b], graphs[c])
        parents = [name for name, graph in graphs.items()
                   if counts[name] == counts[b] + counts[c]
                   and graph.number_of_edges() == joined.number_of_edges() + 1]
        for a in parents:
            for u, v in product(range(len(graphs[b])), range(len(graphs[b]), len(joined))):
                joined.add_edge(u, v)
                matched = nx.is_isomorphic(
                    graphs[a], joined, node_match=lambda x, y: x["element"] == y["element"])
                joined.remove_edge(u, v)
                if matched:
                    result.add((a, (b, c)))
                    break
    return result


@pytest.fixture(scope="module")
def repository_expected():
    return independent_join_oracle(json.loads(DATA.read_text()))


def test_repository_library_matches_independent_join_oracle(repository_expected):
    generated = reactions.generate_all_reactions(DATA)
    assert len(repository_expected) == len(generated) == 240
    assert relation_keys(generated) == repository_expected
    assert all(set(r) == {"is_name", "fs_name1", "fs_name2"} for r in generated)


@pytest.mark.parametrize("parent,b,c", [
    ("C2H4", "CH2", "CH2"), ("C2H6", "CH3", "CH3"), ("CC", "C", "C"),
    ("CH2CCH2C", "CH2C", "CH2C"), ("CHCH", "CH", "CH"),
    ("CH2CH2CH", "CH2", "CH2CH"), ("CH2CHCH2O", "CH2CH", "CH2O"),
    ("CH2CHCHO", "CH2CH", "CHO"), ("CH3CH2CH2", "C2H4", "CH3"),
    ("CH3CH2CH3", "CH3", "CH3CH2"), ("CH3CH2O", "CH2O", "CH3"),
    ("CH3CH2OH", "CH2OH", "CH3"), ("CH3CH2OH", "CH3CH2", "OH"),
])
def test_previously_missing_relations(parent, b, c):
    result = reactions.generate_all_reactions(DATA, [parent, b, c])
    assert (parent, tuple(sorted((b, c)))) in relation_keys(result)


@pytest.mark.parametrize("seed", [7, 42, 91])
def test_node_edge_species_order_and_coordinates_do_not_change_relations(tmp_path, seed):
    expected = reactions.generate_all_reactions(DATA)
    model = json.loads(DATA.read_text())
    rng = random.Random(seed)
    items = list(model.items())
    rng.shuffle(items)
    for _, value in items:
        graph = value["graph"]
        rng.shuffle(graph["nodes"])
        rng.shuffle(graph["links"])
        # Change all coordinates consistently, including edge endpoints.
        for identity in ([n["id"] for n in graph["nodes"]]
                         + [e[key] for e in graph["links"] for key in ("source", "target")]):
            identity[:3] = [-v + 1.25 for v in identity[:3]]
        for bond in graph["links"]:
            bond["source"], bond["target"] = bond["target"], bond["source"]
    assert reactions.generate_all_reactions(write_model(tmp_path, dict(items))) == expected


def test_connected_graph_atlas_including_rings_and_isomers(tmp_path):
    model = {}
    for i, graph in enumerate(nx.graph_atlas_g()):
        if not 1 <= len(graph) <= 5 or not nx.is_connected(graph):
            continue
        elements = ["C" if n % 2 else "O" for n in graph]
        counts = Counter(elements)
        formula = "".join(f"{e}{n}" for e, n in sorted(counts.items()))
        model[f"graph_{i}"] = entry(elements, list(graph.edges), formula)
    generated = reactions.generate_all_reactions(write_model(tmp_path, model))
    assert generated
    assert relation_keys(generated) == independent_join_oracle(model)


def test_identical_products_and_multiple_broken_bonds_are_not_lost(tmp_path):
    model = {"CCC": entry("CCC", [(0, 1), (1, 2)]),
             "CC": entry("CC", [(0, 1)]), "C": entry("C", [])}
    generated = reactions.generate_all_reactions(write_model(tmp_path, model), include_mappings=True)
    by_parent = {r["is_name"]: r for r in generated}
    assert by_parent["CC"]["fs_name1"] == by_parent["CC"]["fs_name2"] == "C"
    assert len(by_parent["CCC"]["channels"]) == 2


def test_all_saved_channels_reconstruct_parent_exactly():
    graphs = independent_graphs(json.loads(DATA.read_text()))
    generated = reactions.generate_all_reactions(DATA, include_mappings=True)
    for relation in generated:
        parent = graphs[relation["is_name"]]
        assert relation["channels"]
        for channel in relation["channels"]:
            rebuilt = nx.Graph()
            for key, map_key in (("fs_name1", "fs1_to_is"), ("fs_name2", "fs2_to_is")):
                graph = graphs[relation[key]]
                mapping = channel[map_key]
                assert len(mapping) == len(graph) == len(set(mapping))
                assert not set(mapping).intersection(rebuilt)
                for node in graph:
                    rebuilt.add_node(mapping[node], **graph.nodes[node])
                rebuilt.add_edges_from((mapping[u], mapping[v]) for u, v in graph.edges)
            bond = channel["broken_bond"]
            assert not rebuilt.has_edge(*bond)
            rebuilt.add_edge(*bond)
            assert dict(rebuilt.nodes(data=True)) == dict(parent.nodes(data=True))
            assert {frozenset(e) for e in rebuilt.edges} == {frozenset(e) for e in parent.edges}


def test_helpers_validate_both_fragments_not_just_subgraph():
    parent = entry("CCCO", [(0, 1), (1, 2), (2, 3)])["graph"]
    c = entry("C", [])["graph"]
    valid = entry("CCO", [(0, 1), (1, 2)])["graph"]
    invalid = entry("CCO", [(0, 2), (1, 2)])["graph"]
    assert reactions.can_form_by_edge(parent, valid, c)
    assert not reactions.can_form_by_edge(parent, invalid, c)
    assert reactions.find_common_nodes(parent, invalid, c) == ([], [])
    b_ids, c_ids = reactions.find_common_nodes(parent, valid, c)
    assert len(b_ids) == 3 and len(c_ids) == 1
    assert not set(b_ids).intersection(c_ids)


@pytest.mark.parametrize("formula,expected", [
    ("CH3CH2OH", {"C": 2, "H": 6, "O": 1}),
    ("(CH2)2O", {"C": 2, "H": 4, "O": 1}),
    ("Ca(OH)2", {"Ca": 1, "O": 2, "H": 2}),
    ("[Fe(CN)6]", {"Fe": 1, "C": 6, "N": 6}),
])
def test_formula_parser(formula, expected):
    assert reactions.parse_formula(formula) == expected


@pytest.mark.parametrize("formula", ["", None, "13CO", "NH4+", "CH3OH_siteA", "H0", "H01",
                                      "X", "Qq", "C(OH", "C)H", "()", "C[]", "C[OH)"])
def test_formula_parser_does_not_skip_invalid_tokens(formula):
    with pytest.raises(ValueError):
        reactions.parse_formula(formula)


def test_formula_conservation_allows_same_products():
    assert reactions.is_element_conserved(["H2", "H"]) == [
        {"is_name": "H2", "fs_candidates": ["H", "H"]}]


@pytest.mark.parametrize("problem", [
    "empty", "duplicate_id", "unknown_endpoint", "self_loop", "duplicate_edge", "disconnected",
    "directed", "multigraph", "bond_order", "charge", "invalid_element", "nonfinite_coordinate",
    "missing_endpoint", "missing_edges", "bad_nodes", "bad_id",
])
def test_malformed_graphs_fail_with_species_context(tmp_path, problem):
    model = {"CO": entry("CO", [(0, 1)])}
    graph = model["CO"]["graph"]
    if problem == "empty":
        graph["nodes"] = []
    elif problem == "duplicate_id":
        graph["nodes"].append(copy.deepcopy(graph["nodes"][0]))
    elif problem == "unknown_endpoint":
        graph["links"][0]["source"] = [999, 0, 0, "C"]
    elif problem == "self_loop":
        graph["links"][0]["target"] = graph["links"][0]["source"]
    elif problem == "duplicate_edge":
        graph["links"].append(copy.deepcopy(graph["links"][0]))
    elif problem == "disconnected":
        graph["links"] = []
    elif problem in ("directed", "multigraph"):
        graph[problem] = True
    elif problem == "bond_order":
        graph["links"][0]["order"] = 2
    elif problem == "charge":
        graph["nodes"][0]["charge"] = 1
    elif problem == "invalid_element":
        graph["nodes"][0]["id"][3] = "Qq"
    elif problem == "nonfinite_coordinate":
        graph["nodes"][0]["id"][0] = float("nan")
    elif problem == "missing_endpoint":
        graph["links"][0].pop("source")
    elif problem == "missing_edges":
        graph.pop("links")
    elif problem == "bad_nodes":
        graph["nodes"] = None
    elif problem == "bad_id":
        graph["nodes"][0]["id"] = [0, 0, "C"]
    with pytest.raises(ValueError, match="species 'CO'"):
        reactions.generate_all_reactions(write_model(tmp_path, model))


@pytest.mark.parametrize("problem", ["formula", "component", "negative", "float", "boolean", "suffix"])
def test_library_compositions_must_agree(tmp_path, problem):
    model = {"CO": entry("CO", [(0, 1)])}
    if problem == "formula":
        model["CO"]["formula"] = "CO2"
    elif problem == "component":
        model["CO"]["component"] = {"C": 2}
    elif problem in ("negative", "float", "boolean"):
        model["CO"]["component"]["C"] = {"negative": -1, "float": 1.0, "boolean": True}[problem]
    else:
        model["CO_siteA"] = model.pop("CO")
    with pytest.raises(ValueError, match="species 'CO"):
        reactions.generate_all_reactions(write_model(tmp_path, model))


def test_aliases_require_explicit_formula_and_all_matching_aliases_are_kept(tmp_path):
    model = {"CO": entry("CO", [(0, 1)]), "C": entry("C", []),
             "C_siteA": entry("C", [], "C"), "O": entry("O", [])}
    path = write_model(tmp_path, model)
    assert relation_keys(reactions.generate_all_reactions(path)) == {
        ("CO", ("C", "O")), ("CO", ("C_siteA", "O"))}
    assert len(reactions.generate_all_reactions(path, ["CO", "C", "O", "C"])) == 1
    assert reactions.generate_all_reactions(path, []) == []
    with pytest.raises(ValueError, match="unknown species"):
        reactions.generate_all_reactions(path, ["CO", "TYPO"])
    with pytest.raises(ValueError, match="sequence"):
        reactions.generate_all_reactions(path, "CO")


def test_duplicate_json_species_names_are_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"C": {}, "C": {}}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        reactions.generate_all_reactions(path)
