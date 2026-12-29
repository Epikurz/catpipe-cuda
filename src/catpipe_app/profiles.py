"""Read a run snapshot and search pathways without starting another calculation."""
import hashlib
import json

from catpipe_tools.analysis import build
from catpipe_tools.routes import search
from .tool_menu import species_list


def _counts(rows):
    return {key: sum(item.get(key, 0) or 0 for item in rows)
            for key in ("candidates", "converged", "recognized")}


def analyze(root, quality, queries, depth):
    if not 1 <= depth <= 16:
        raise ValueError("路径深度应在 1 到 16 之间")
    lines = [line.strip() for line in queries.splitlines() if line.strip()]
    if len(lines) > 12:
        raise ValueError("一次最多分析 12 组进料和产物")
    parsed = []
    for line in lines:
        if line.count("=") != 1 or len(line) > 256:
            raise ValueError("每行填写一条路径，例如 CO+4H=CH4+O")
        feed, goal = map(species_list, line.split("="))
        if max(len(feed), len(goal)) > 32:
            raise ValueError("进料和目标各限 32 个物种实例")
        parsed.append((line, feed, goal))

    if not (root/"summary.json").is_file():
        raise ValueError("请选择包含 summary.json 的计算结果目录")
    graph, sources, species, inventory, issues, _ = build([root], quality)
    raw = (root/"summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sources[0]["snapshot_sha256"]:
        raise ValueError("任务进度发生变化，请重新分析")
    snapshot = json.loads(raw)
    scope = json.loads((root/"tasks.json").read_bytes())["tasks"]
    kinds = {task["name"]: task["type"] for task in scope}
    jobs = [job for job in snapshot.get("jobs", []) if job.get("complete") and job["name"] in kinds]
    coads = []
    for job in jobs:
        name = job["name"]
        kind = kinds[name]
        if kind not in {"dissociate", "transfer"} or name in {".", ".."} or "/" in name or "\\" in name:
            continue
        detail = root/kind/name/"summary.json"
        if detail.is_file() and job["state"] != "blocked":
            data = json.loads(detail.read_bytes())
            for side in (("initial", "final") if kind == "transfer" else ("final",)):
                if isinstance(data.get(side), dict):
                    coads.append(data[side])
    paths = []
    for line, feed, goal in parsed:
        missing = sorted(set(feed + goal) - set(graph["species_eV"]))
        if missing:
            paths.append(dict(query=line, paths=[], missing=missing))
        else:
            paths.append(dict(query=line, **search(graph, feed, goal, depth, 5000)))
    stats = dict(single=_counts(species.values()), coads=_counts(coads),
                 seconds=snapshot.get("elapsed_s"), completed=len(jobs),
                 tasks=len(scope),
                 attempts=sum(j.get("attempts", 0) or 0 for j in jobs),
                 groups=sum(j.get("verified_groups", 0) or 0 for j in jobs),
                 verified=sum(j.get("state") in {"verified", "strict_verified"} or bool(j.get("verified_groups")) for j in jobs),
                 records=sum(bool(hit["verified"]) for hit in inventory))
    return dict(root=str(root), quality=quality, paths=paths, stats=stats,
                reactions=graph["reactions"], issues=issues)
