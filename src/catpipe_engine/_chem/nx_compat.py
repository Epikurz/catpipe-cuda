from inspect import signature
import networkx as nx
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

def node_link_graph(data):
    """Use the installed reader's interface, including the 3.4 API transition."""
    edges = node_link_edges(data)
    key = "links" if "links" in data else "edges"
    reader = nx.readwrite.json_graph.node_link_graph
    parameters = signature(reader).parameters
    if "edges" in parameters:
        return reader(data, edges=key)
    if "link" in parameters:
        return reader(data, link=key)
    # Older readers have no edge-key argument and expect the legacy JSON key.
    normalized = dict(data)
    normalized["links"] = edges
    return reader(normalized)
