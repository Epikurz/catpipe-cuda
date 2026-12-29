"""Read campaign checkpoints and incrementally follow the append-only event log."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time


class Events:
    """Keep one launch in memory. Never consume an unfinished JSON line."""

    def __init__(self):
        self.identity = None
        self.offset = 0
        self.previous_slow = []
        self.reset()

    def reset(self):
        self.start = {}
        self.last = {}
        self.memory = {}
        self.current = None
        self.rates = defaultdict(list)
        self.species_seconds = []
        self.ignored = 0
        self.slow = []
        self.outcomes = Counter()
        self.retries = 0

    def update(self, path):
        if not path.is_file():
            return
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if self.identity != identity or stat.st_size < self.offset:
                self.previous_slow.clear()
                self.reset()
                self.offset = 0
                self.identity = identity
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or "event" not in event:
                        raise ValueError
                except (ValueError, UnicodeError):
                    self.ignored += 1
                    continue
                if not isinstance(event.get("event"), str):
                    self.ignored += 1
                    continue
                try:
                    self.accept(event)
                except (KeyError, TypeError, ValueError):
                    self.ignored += 1

    def accept(self, e):
        kind = e["event"]
        if kind == "start":
            self.previous_slow.extend(self.slow)
            self.reset()
            self.start = e
        self.last = e
        if "peak_reserved_MiB" in e:
            self.memory = {k: e.get(k) for k in ("name", "time", "peak_reserved_MiB", "retained_MiB")}
        if kind == "pair_end":
            self.outcomes[e["status"]] += 1
        if kind == "retry":
            self.retries += 1
        if kind == "species" and not e.get("cached") and e.get("seconds"):
            self.species_seconds.append(e["seconds"])
        if kind == "reaction":
            self.current = dict(name=e["name"], start=e["elapsed_s"], pairs=0, candidates=None,
                                phase="endpoints", attempts={}, retries=0, inflight=set(),
                                good_groups=0, verified_groups=0, strict_verified_groups=0, first_pair=None, samples=[])
        if kind in ("end", "surface_error"):
            self.current = None
        cur = self.current
        if not cur or e.get("reaction", e.get("name")) != cur["name"]:
            return
        if kind in ("final", "migration_pairs"):
            cur["candidates"] = e.get("pairs", e.get("count"))
        elif kind == "pair_start":
            cur["phase"] = "search"
            cur["inflight"].add(e["priority"])
            if cur["first_pair"] is None:
                cur["first_pair"] = e["elapsed_s"]
        elif kind == "retry":
            cur["retries"] += 1
        elif kind == "pair_end":
            cur["inflight"].discard(e["priority"])
            cur["attempts"][e["priority"]] = e["status"]
            cur["pairs"] = len(cur["attempts"])
            if not cur["inflight"] and cur["first_pair"] is not None:
                cur["samples"].append((cur["pairs"], e["elapsed_s"] - cur["first_pair"]))
        elif kind == "saddle":
            for key in ("good_groups", "verified_groups", "strict_verified_groups"):
                cur[key] = e.get(key, cur[key])
        elif kind == "reaction_end":
            if cur["samples"] and e.get("state") != "failed":
                n, elapsed = cur["samples"][-1]
                if n >= 5 and elapsed > 0:
                    rates = self.rates[e.get("type")]
                    alert = slowdown(rates, elapsed / n)
                    if alert:
                        self.slow.append(dict(name=cur["name"], time=e.get("time"),
                                              peak_reserved_MiB=e.get("peak_reserved_MiB"), **alert))
                    rates.append(elapsed / n)
            self.current = None


def slowdown(history, seconds):
    if len(history) < 3:
        return None
    baseline = median(history[-10:])
    if seconds >= 2 * baseline:
        return dict(seconds_per_pair=round(seconds, 3), baseline=round(baseline, 3),
                    factor=round(seconds / baseline, 2))
    return None


def live(events, tasks, plan):
    cur = events.current
    if not cur:
        return None
    row = next((x for x in tasks if x["name"] == cur["name"]), {})
    raw = row.get("raw", {})
    limit = raw.get("max_pairs", raw.get("desw_max", plan.get("max_pairs", plan.get("desw_max", 50))))
    limit = min(cur["candidates"], limit) if cur["candidates"] is not None else limit
    source = raw if any(k in raw for k in ("verified_target", "good_target")) else plan
    target = "verified" if source.get("verified_target") is not None else "good"
    info = {k: cur[k] for k in ("name", "phase", "pairs", "candidates", "good_groups",
                                "verified_groups", "strict_verified_groups", "retries")}
    info.update(limit=limit, target_kind=target, target=source.get(target + "_target", 3),
                inflight=sorted(cur["inflight"]), outcomes=dict(Counter(cur["attempts"].values())),
                elapsed_s=round(events.last["elapsed_s"] - cur["start"], 2))
    if cur["samples"]:
        n, elapsed = cur["samples"][-1]
        begin, base = next(((k, t) for k, t in reversed(cur["samples"]) if n - k >= 10), (0, 0))
        rate = (elapsed - base) / (n - begin)
        info["seconds_per_pair"] = round(rate, 3)
        if n - begin >= 5:
            info["slowdown"] = slowdown(events.rates[row.get("type")], rate)
    return info


def issues(summary, events):
    rows = []
    def add(name, state, reason):
        category = state
        if state in ("error", "failed", "species_error"):
            text = reason.lower()
            if "out of memory" in text:
                category = "out_of_memory"
            elif "cuda" in text:
                category = "cuda_error"
        elif state == "blocked":
            category = reason.split(" (")[0]
        elif state == "filtered":
            category = "energy_filtered"
        elif state in ("exhausted", "medium", "no_pairs") and reason in ("budget", "queue_exhausted"):
            category = reason
        elif state == "good":
            category = "good_only"
        rows.append(dict(name=name, state=state, category=category, reason=reason))
    if events.last.get("event") == "surface_error":
        add("surface", "error", events.last.get("error", "surface_error"))
    for name, record in summary.get("species", {}).items():
        if record.get("state") in ("empty", "error"):
            add(name, "species_" + record["state"], record.get("error") or "no_recognized_structure")
    for job in summary.get("jobs", []):
        state = job["state"]
        if state in ("accepted", "running", "verified"):
            continue
        reason = job.get("error") or job.get("reason") or job.get("stop_reason") or state
        if job.get("missing"):
            reason += " (" + ", ".join(job["missing"]) + ")"
        add(job["name"], state, reason)
    return rows


def estimate(jobs, current):
    history = [row for row in jobs if row.get("attempts") and row.get("seconds", 0) > 0
               and row["state"] != "failed"]
    pending = [row for row in jobs if row["state"] in ("accepted", "running")]
    if not pending:
        return 0
    if len(history) < 3:
        return None
    durations = defaultdict(list)
    for row in history:
        durations[row["type"]].append(row["seconds"])
    fallback = mean(row["seconds"] for row in history[-20:])
    remaining = 0
    for row in pending:
        samples = durations[row["type"]]
        duration = mean(samples[-20:]) if len(samples) >= 3 else fallback
        if current and row["name"] == current["name"]:
            duration = max(0, duration - current["elapsed_s"])
        remaining += duration
    return round(remaining) if remaining > 0 else None


def gpu_snapshot():
    def number(value):
        return int(value) if value.isdigit() else None

    fields = "index,name,memory.used,memory.total,utilization.gpu"
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=4)
        if proc.returncode:
            return {"error": (proc.stderr or proc.stdout or "nvidia-smi failed").strip()[:240]}
        devices = []
        for index, name, used, total, utilization in csv.reader(proc.stdout.splitlines(), skipinitialspace=True):
            devices.append(dict(index=index, name=name, used_MiB=number(used), total_MiB=number(total),
                                utilization_pct=number(utilization)))
        return {"devices": devices} if devices else {"error": "No GPU reported"}
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return {"error": str(exc)}


def report(root, *, events=None, gpu=False):
    root = Path(root)
    def read(filename):
        path = root / filename
        return json.loads(path.read_text()) if path.exists() else {}
    if not (root / "tasks.json").is_file():
        raise FileNotFoundError(f"No network tasks.json in {root}")
    tasks, summary, plan = read("tasks.json"), read("summary.json"), read("plan.json")
    events = events or Events()
    events.update(root / "pipeline.jsonl")
    last = events.last
    # A resumed run may still have the previous session's checkpoint.
    if events.start and last.get("event") in ("start", "surface", "surface_error"):
        summary = {}
    jobs = summary.get("jobs", [])
    counts = Counter(row["state"] for row in jobs)
    done = sum(bool(row.get("complete")) or row["state"] in ("blocked", "filtered")
               for row in jobs)
    current = live(events, tasks["tasks"], plan)
    stage = events.start.get("stage", summary.get("stage", "starting"))
    ended = last.get("event") in ("end", "surface_error")
    age = None
    if last.get("time"):
        try:
            age = max(0, int(time.time() - datetime.fromisoformat(last["time"]).timestamp()))
        except (TypeError, ValueError):
            pass
    alerts = []
    if events.ignored:
        alerts.append(f"Ignored {events.ignored} malformed log records")
    if not ended and age is not None and age > 300:
        alerts.append(f"No new events for {age}s. Check the process and log.")
    if current and current.get("slowdown"):
        alerts.append(f"Recent pair time is {current['slowdown']['factor']}x the median")
    eta = None
    species = len(summary.get("species", {}))
    if last and not ended and not events.ignored and (age is None or age <= 300):
        if stage == "search" and jobs:
            eta = estimate(jobs, current)
        elif stage == "prepare" and len(events.species_seconds) >= 3:
            eta = round(mean(events.species_seconds[-20:]) * (len(tasks["species"]) - species))
    records = issues(summary, events)
    info = dict(output=str(root), stage=stage, species=species, species_total=len(tasks["species"]),
                completed=done, reactions=len(tasks["tasks"]), states=dict(counts),
                errors=max(summary.get("errors", 0), int(last.get("event") == "surface_error")),
                last_event=last.get("event"), last_time=last.get("time"), last_age_s=age,
                elapsed_s=last.get("elapsed_s", summary.get("elapsed_s")), ended=ended,
                eta_s=eta, current=current, device=events.start.get("device"),
                memory=events.memory, alerts=alerts, slow_reactions=events.slow,
                previous_slow_reactions=events.previous_slow,
                session_outcomes=dict(events.outcomes), session_retries=events.retries,
                issues=records, issue_counts=dict(Counter(x["category"] for x in records)))
    info["strict_verified_reactions"] = sum(bool(row.get("strict_verified_groups")) for row in jobs)
    info["strict_review"] = dict(Counter(row["strict_review"] for row in jobs if "strict_review" in row))
    if gpu:
        info["host_gpu"] = gpu_snapshot()
        for card in info["host_gpu"].get("devices", []):
            if card["total_MiB"] and (card["used_MiB"] or 0) >= .90 * card["total_MiB"]:
                alerts.append(f"Host GPU {card['index']} memory usage >= 90%")
    return info


def duration(seconds):
    if seconds is None:
        return "--"
    h, rest = divmod(int(seconds), 3600)
    return f"{h:02d}:{rest // 60:02d}:{rest % 60:02d}"


def render(info, details=False):
    def counts(items):
        return "  ".join(f"{k}={v}" for k, v in sorted(items.items()))
    lines = [f"{info['stage']}   species {info['species']}/{info['species_total']}   "
             f"completed {info['completed']}/{info['reactions']}   errors {info['errors']}",
             counts(info["states"]) + f"   strict_verified={info['strict_verified_reactions']}",
             f"Session {duration(info['elapsed_s'])}   ETA {duration(info['eta_s'])}   "
             f"last {info['last_event']} {info['last_time']}"]
    if info["strict_review"]:
        lines.append("Strict review of verified reactions   " + counts(info["strict_review"]))
    cur = info["current"]
    if cur:
        lines.append(f"{cur['name']}   {cur['phase']}   pairs {cur['pairs']}/{cur['limit']}   "
                     f"active {len(cur['inflight'])}   retries {cur['retries']}   "
                     f"{cur['target_kind']} {cur[cur['target_kind'] + '_groups']}/{cur['target']}")
        if cur["strict_verified_groups"]:
            lines.append(f"Strict Verified groups {cur['strict_verified_groups']}")
        if cur["outcomes"]:
            lines.append(f"{cur.get('seconds_per_pair', '--')} s/pair   " + counts(cur["outcomes"]))
    mem = info["memory"]
    if mem:
        lines.append(f"Last allocator sample ({mem['name']})   peak {mem['peak_reserved_MiB']} MiB   "
                     f"retained {mem['retained_MiB']} MiB")
    gpu = info.get("host_gpu", {})
    if "error" in gpu:
        lines.append("GPU query unavailable   " + gpu["error"])
    for card in gpu.get("devices", []):
        lines.append("Host GPU {index} {name}   {used_MiB}/{total_MiB} MiB   "
                     "{utilization_pct}% utilization".format(**card))
    if info["issue_counts"]:
        lines.append("Review   " + counts(info["issue_counts"]))
    if info["slow_reactions"]:
        lines.append(f"Slow reactions this session   {len(info['slow_reactions'])}")
    if info["previous_slow_reactions"]:
        lines.append(f"Slow reactions before restart   {len(info['previous_slow_reactions'])}")
    lines.extend("Warning   " + message for message in info["alerts"])
    if details:
        if info["session_outcomes"]:
            lines.append(f"Session retries {info['session_retries']}   " + counts(info["session_outcomes"]))
        lines.extend("{state}   {name}   {reason}".format(**row) for row in info["issues"])
        for key, label in (("slow_reactions", "slow"), ("previous_slow_reactions", "previous slow")):
            for row in info[key]:
                lines.append(f"{label}   {row['name']}   {row['seconds_per_pair']} s/pair   "
                             f"{row['factor']}x   peak {row['peak_reserved_MiB']} MiB")
    return "\n".join(line for line in lines if line)


def show(root, args):
    if args.watch is not None and not 1 <= args.watch <= 86400:
        raise ValueError("--watch must be between 1 and 86400 seconds")
    events = Events()
    try:
        while True:
            info = report(root, events=events, gpu=args.gpu)
            if args.watch and not args.json and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(json.dumps(info, ensure_ascii=False) if args.json else render(info, args.details),
                  flush=True)
            if not args.watch or info["ended"]:
                return
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return
