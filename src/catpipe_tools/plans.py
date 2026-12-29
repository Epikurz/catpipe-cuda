"""Generate and partition CC network plans without modifying their inputs."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

from .reactions import generate_all_reactions, load_ads_graph

DATA = Path(__file__).resolve().parents[1] / "catpipe_engine" / "_chem"
SECTIONS = ("dissociate", "transfer", "diffuse", "migration", "reactions")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def sides(kind, row):
    if kind == "transfer":
        return [row["A_is"], row["B_is"]], [row["A_fs"], row["B_fs"]]
    left = [row["is_name"]]
    if kind in ("diffuse", "migration"):
        return left, left.copy()
    return left, [row["fs_name1"], row["fs_name2"]]


def split(plan, parts=1):
    """Minimum number of balanced shards with unique reactant multisets."""
    if parts < 1:
        raise ValueError("parts must be positive")
    groups = defaultdict(list)
    for kind in SECTIONS:
        for row in plan.get(kind, []):
            left, _ = sides(kind, row)
            groups[tuple(sorted(left))].append((kind, row))
    if not groups:
        raise ValueError("Empty reaction list")
    count = max(parts, max(map(len, groups.values())))
    if count > sum(map(len, groups.values())):
        raise ValueError("More parts than reactions")
    base = {k: v for k, v in plan.items() if k not in SECTIONS}
    shards = [dict(base) for _ in range(count)]
    loads = [0] * count
    for rows in sorted(groups.values(), key=len, reverse=True):
        # Freeze the destination order before placing a group.
        for i, (kind, row) in zip(sorted(range(count), key=loads.__getitem__), rows):
            kind = {"migration": "diffuse", "reactions": "dissociate"}.get(kind, kind)
            shards[i].setdefault(kind, []).append(row)
            loads[i] += 1
    return shards


def enumerate_plan(ads, graph, species=None, kinds=("dissociate",), elements=("H", "O"),
                   mappings=False, template=None, both=False):
    coordinates, graphs = load_ads_graph(ads), load_ads_graph(graph)
    names = set(graphs) if species is None else set(species)
    if not names or names - graphs.keys() or names - coordinates.keys():
        raise ValueError(f"Empty selection or missing species: {sorted(names - (graphs.keys() & coordinates.keys()))}")
    base = {k: v for k, v in (template or {}).items() if k not in SECTIONS + ("adsorption", "comments")}
    # X may be an internal transferred atom even if it is not a selected endpoint.
    extra = set(elements) & graphs.keys() if "transfer" in kinds else set()
    cuts = generate_all_reactions(graph, sorted(names | extra), include_mappings=mappings)
    for name in sorted(names):
        atoms = coordinates[name]
        if not isinstance(atoms, list) or any(
                not isinstance(a, list) or len(a) != 4 or not isinstance(a[3], str)
                or not all(type(x) in (int, float) and math.isfinite(x) for x in a[:3])
                for a in atoms):
            raise ValueError(f"{name}: invalid ads geometry")
        if Counter(a[3] for a in atoms) != Counter(
                node["id"][3] for node in graphs[name]["graph"]["nodes"]):
            raise ValueError(f"{name}: ads and ads_graph compositions differ")
    if "dissociate" in kinds:
        base["dissociate"] = [c for c in cuts if {c["is_name"],c["fs_name1"],c["fs_name2"]} <= names]
    if "transfer" in kinds:
        # Match complementary cuts A -> A' + X and B' -> B + X.
        transfers = []
        for element in sorted(set(elements)):
            donors = set()
            for cut in cuts:
                a, (b, c) = sides("dissociate", cut)
                fragment = c if b == element else b
                if element in (b, c) and fragment in names and a[0] in names:
                    donors.add((a[0], fragment))
            for first, second in combinations(sorted(donors), 2):
                orientations = [(first, second)]
                if both:
                    orientations.append((second, first))
                for (a, af), (bf, b) in orientations:
                    if sorted([a, b]) != sorted([af, bf]):
                        transfers.append(dict(A_is=a, A_fs=af, B_is=b, B_fs=bf, X=element))
        base["transfer"] = transfers
    if "diffuse" in kinds:
        base["diffuse"] = [dict(is_name=n) for n in sorted(names)]
    variants = {key for entry in graphs.values() for key in entry.get("conformers", [])}
    return base, sorted(coordinates.keys() - graphs.keys() - variants)
