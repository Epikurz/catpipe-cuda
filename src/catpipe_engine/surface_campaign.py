"""Resolve per-slab constraints and reuse the single-network workflow."""
from dataclasses import dataclass
from pathlib import Path
from contextlib import contextmanager
import hashlib
import math
import numpy as np

from .campaign import normalize, run_network
from .campaign_results import table
from .campaign_state import digest, read, signature, trim_cuda
from .constraints import selection, height_limit
from .pipeline import _write


@dataclass
class SurfaceJob:
    name: str
    slab: Path
    atoms: object
    plan: dict
    preview: dict


def resolve_surface(name, slab, atoms, plan, rule):
    mode = rule.get("fix_mode", "percent")
    value = rule.get("fixbelow", .30 if mode == "percent" else None)
    if mode == "off":
        value = 0
    elif (mode not in ("absolute", "relative", "percent") or
          type(value) not in (float, int) or not math.isfinite(value) or
          (mode == "percent" and not 0 < value < 1) or
          (mode == "relative" and value < 0)):
        raise ValueError(f"{name}: invalid fixation {mode} {value}")
    # Absolute heights may be zero or negative in translated cells.
    limit = (height_limit(value, None, mode) if mode == "percent" else
             None if mode == "off" else (mode, value))
    bare = atoms.copy()
    bare.set_constraint()
    auto, _ = selection(bare, fix_below=limit, allow_frozen=True)
    fixed, _ = selection(atoms, fix_below=limit)
    ids = np.flatnonzero(fixed).tolist()
    n = len(atoms)
    k = int(auto.sum())
    z = np.sort(atoms.positions[:, 2])
    split = bool(0 < k < n and abs(z[k] - z[k-1]) < 1e-6)
    resolved = dict(plan, fixed_indices=ids, active_indices=None, fixbelow=None)
    resolved.pop("fix_mode", None)
    preview = dict(name=name, file=str(slab), atoms=n, mode=mode, value=value,
                   auto=k, fixed=len(ids), active=n-len(ids), fraction=len(ids)/n,
                   split_layer=split, indices=ids)
    return SurfaceJob(name, slab, atoms, resolved, preview)


def additive(old, new):
    """Only admit additional tasks with unchanged preparation and search settings."""
    sections = {"adsorption", "dissociate", "transfer", "diffuse", "migration"}
    def describe(plan):
        species, tasks = normalize(plan)
        return ({k:v for k,v in plan.items() if k not in sections}, set(species),
                {t["name"]:t for t in tasks},
                {t["left"][0] for t in tasks if t["type"] == "diffuse"})
    settings, species, tasks, mobile = describe(old)
    other, expanded, added, full = describe(new)
    return (settings == other and species <= expanded and
            all(added.get(k) == v for k,v in tasks.items()) and
            (other.get("is_region") == "full" or not ((full-mobile) & species)))


@contextmanager
def locked(folder, name=None):
    """Advisory locks are released by the OS on process termination."""
    import fcntl
    key = hashlib.sha256(name.casefold().encode()).hexdigest() if name else "summary"
    with (folder/(key+".lock")).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if name else 0))
        except BlockingIOError as exc:
            raise ValueError(f"Campaign busy: {folder}") from exc
        yield


def _extend(engine, job, folder, *, check_only=False):
    old = read(folder/"signature.json")
    new = signature(engine, job.slab, job.plan)
    if old == new:
        return
    if (not old or dict(old, plan=job.plan) != new or
            not additive(old["plan"], job.plan)):
        raise ValueError(f"{job.name}: inputs changed, use a new workpath")
    if check_only:
        return
    species, tasks = normalize(job.plan)
    _write(folder/"tasks.json", dict(species=species, tasks=tasks))
    _write(folder/"plan.json", job.plan)
    _write(folder/"signature.json", new)


def _report(root, statuses):
    ads, reactions = [], []
    for name, state in statuses.items():
        if state["state"] not in ("done", "partial"):
            continue
        result = read(root/name/"summary.json")
        if not result:
            continue
        for key, info in result["species"].items():
            ads.append(dict(surface=name, species=key, state=info["state"], total_eV=info.get("energy")))
        tasks = {t["name"]:t for t in read(root/name/"tasks.json")["tasks"]}
        for row in result.get("jobs", []):
            ts = row.get("best_verified_eV")
            ref = None
            if row["type"] == "dissociate":
                ref = result["species"][tasks[row["name"]]["left"][0]]["energy"]
            barrier = ts-ref if ts is not None and ref is not None else None
            reactions.append(dict(row, surface=name, reference_barrier_eV=barrier))
    table(root/"adsorption.csv", ads, "surface species state total_eV")
    table(root/"reactions.csv", reactions,
          "surface name state verified_groups best_verified_eV reference_barrier_eV reason")


def run_surfaces(engine, jobs, root, *, stage="search", resume=False, auto_batch=False):
    """Run selected surfaces serially, retaining the model and individual checkpoints."""
    root = Path(root)
    if stage not in ("prepare", "filter", "search", "analyze") or not jobs:
        raise ValueError("Missing surfaces or invalid stage")
    if len(set(j.name.casefold() for j in jobs)) != len(jobs):
        raise ValueError("Duplicate surface name")
    for job in jobs:
        if (not job.name or job.name.startswith(".") or "/" in job.name or
                "\\" in job.name or (root/job.name).is_symlink()):
            raise ValueError("Invalid surface name")
    root.mkdir(parents=True, exist_ok=True)
    locks = root/".surface-locks"
    status_file = root/"campaign_status.json"
    if not status_file.exists() and any(p != locks for p in root.iterdir()):
        raise ValueError(f"Use an empty campaign directory: {root}")
    locks.mkdir(exist_ok=True)
    with locked(locks):
        statuses = read(status_file) or {}
        for job in jobs:
            folder = root/job.name
            if folder.exists() and not (resume or stage == "analyze"):
                raise FileExistsError(f"{folder} exists, use resume")
            if folder.exists() and job.name not in statuses:
                raise ValueError(f"Not a managed surface: {folder}")
            if stage == "analyze":
                if (not (folder/"summary.json").is_file() or read(folder/"plan.json") != job.plan
                        or read(folder/"signature.json")["slab"] != digest(job.slab)):
                    raise ValueError(f"No matching network in {folder}")
            elif folder.exists():
                _extend(engine, job, folder, check_only=True)
                if stage == "prepare" and (read(folder/"summary.json") or {}).get("jobs"):
                    raise ValueError("Preparation complete. Resume with filter or search")
        _write(status_file, statuses)

    def record(info, *, export=False):
        with locked(locks):
            current = read(status_file) or {}
            current[info["name"]] = info
            _write(status_file, current)
            if export:
                _report(root, current)

    results = []
    for i, job in enumerate(jobs, 1):
        folder = root/job.name
        with locked(locks, job.name):
            existing = folder.exists()
            if existing and not (resume or stage == "analyze"):
                raise FileExistsError(f"{folder} exists, use resume")
            if "sha256" in job.preview and job.preview["sha256"] != digest(job.slab):
                raise ValueError(f"Slab changed after preview: {job.name}")
            print(f"[{i}/{len(jobs)}] {job.name}  {stage}  {folder}", flush=True)
            info = dict(job.preview, stage=stage, state="running")
            record(info)
            try:
                if stage != "analyze" and existing:
                    _extend(engine, job, folder)
                if stage != "analyze" and auto_batch:
                    from .frequency import _auto_batch
                    engine.batch_size = _auto_batch(engine, job.atoms, 8)
                summary = run_network(engine, job.slab, folder, job.plan,
                                      stage=stage, resume=existing)
                info.update(state="partial" if summary["errors"] else "done",
                            errors=summary["errors"], states=summary.get("states", {}))
            except KeyboardInterrupt:
                info.update(state="interrupted")
                raise
            except Exception as exc:
                info.update(state="failed", error=str(exc))
                print(f"{job.name}: {exc}", flush=True)
            finally:
                record(info, export=i == len(jobs) or info["state"] != "done")
                if engine is not None:
                    trim_cuda(engine)
            results.append(info)
            print(job.name, info["state"], flush=True)
    return results
