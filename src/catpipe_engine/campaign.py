"""Shared surface and species preparation for a CatPipe reaction network."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from traceback import format_exc
from pathlib import Path
from time import perf_counter

from ._chem import ADS, GRAPH
from .transfer_groups import GROUPS
from .pipeline import _write
from .relax_queue import relax_stage
from .parallel_ts import schedule
from .dissociation import MissingReactant
from .campaign_results import rebuild, table
from .ts_rules import write_arc
from .workflow import TARGET_KEYS, search_summary, search_targets, _counts, _slab_constraints


@lru_cache(maxsize=4)
def _check_graphs(text):
    from catpipe_tools.reactions import check_library
    check_library(json.loads(text))


def normalize(plan):
    if not isinstance(plan, dict) or "reactions" in plan:
        raise ValueError("Expected a CatPipe network. Use catpipe-pipeline for a reactions list")
    for field in ("batch_is", "batch_fs", "overlap_pairing"):
        if type(plan.get(field, False)) is not bool:
            raise ValueError(f"{field} must be boolean")
    width = plan.get("parallel_reactions", 1)
    if type(width) is not int or not 1 <= width <= 128:
        raise ValueError("parallel_reactions must be an integer from 1 to 128")
    if type(plan.get("surface_vacancies", True)) is not bool:
        raise ValueError("surface_vacancies must be boolean")
    if type(plan.get("with_D3", True)) is not bool:
        raise ValueError("with_D3 must be boolean")
    if plan.get("is_region", "auto") not in ("auto", "full", [[0, 1], [0, 1]]) and plan.get("transfer"):
        raise ValueError("Transfer requires is_region=auto or full")
    if plan.get("vacancy_site") is not None:
        raise ValueError("Localized vacancy campaigns are not supported")
    screen([], {"ads": {}}, plan)
    _check_graphs(GRAPH.read_text())
    db = json.loads(ADS.read_text())
    species = set()
    tasks = {}

    def composition(names):
        for name in names:
            if not isinstance(name, str) or not db.get(name) or Path(name).name != name:
                raise ValueError(f"Unknown species {name!r}")
            species.add(name)
        return Counter(atom[3] for name in names for atom in db[name])

    for item in plan.get("adsorption", []):
        composition([item if isinstance(item, str) else item["is_name"]])
    for kind in ("dissociate", "transfer", "diffuse", "migration"):
        for raw in plan.get(kind, []):
            typ = "diffuse" if kind == "migration" else kind
            if typ == "dissociate":
                left = [raw["is_name"]]
                right = [raw["fs_name1"], raw["fs_name2"]]
            elif typ == "transfer":
                left = [raw["A_is"], raw["B_is"]]
                right = [raw["A_fs"], raw["B_fs"]]
                if (raw["X"] not in GROUPS or
                        composition(left[:1]) != composition(right[:1]) + Counter(GROUPS[raw["X"]]) or
                        sorted(left) == sorted(right)):
                    raise ValueError(f"Invalid transfer {raw}")
            else:
                left = right = [raw["is_name"]]
            if composition(left) != composition(right):
                raise ValueError(f"Unbalanced reaction {raw}")
            name = "_".join(left) + ("_mig" if typ == "diffuse" else "_to_" + "_".join(right))
            task = dict(name=name, type=typ, left=left, right=right, raw=raw)
            if tasks.setdefault(name, task) != task:
                raise ValueError(f"Conflicting tasks for {name}")
    if not species:
        raise ValueError("No network species")
    for task in tasks.values():
        opts = options(plan, task)
        if (any(type(opts[k]) is not int or opts[k] < 1
                for k in ("min_pairs", "max_pairs", "ts_slots"))
                or opts["min_pairs"] > opts["max_pairs"]):
            raise ValueError(f"Invalid search budget for {task['name']}")
    return sorted(species), list(tasks.values())


def controls(plan):
    return dict(fmax=plan.get("ftol_opt", .05), steps=plan.get("steps", 500),
                fix_below=plan.get("fixbelow"), fix_mode=plan.get("fix_mode", "absolute"),
                fixed_indices=plan.get("fixed_indices", ()), active_indices=plan.get("active_indices"))


def relax_surface(engine, source, root, plan):
    from .surface import prepare_surface
    return prepare_surface(engine, source, root, controls(plan), plan.get("surface_vacancies", True))


@relax_stage
def prepare_one(engine, slab, root, name, plan):
    from ._chem.is_generator import ads_generator
    root.mkdir(parents=True)
    options = controls(plan)
    fixed, active = options["fixed_indices"], options["active_indices"]
    factor = plan.get("overlap_factor", .7)
    gen = ads_generator(str(slab), name, str(ADS), str(root),
                        mask=plan.get("is_region", "auto"), symprec=plan.get("symprec", .001),
                        fixed_indices=fixed, active_indices=active, overlap_factor=factor)
    if not gen.ads_stru:
        return None, dict(state="empty", energy=None, candidates=0, recognized=0)
    options["fixed_indices"], options["active_indices"] = _slab_constraints(gen, fixed, active)
    if "is_batch" in plan.get("performance", {}):
        options["batch_size"] = plan["performance"]["is_batch"]
    out = yield from engine.optimize_catpipe(gen.ads_stru, root, species=name, graph=GRAPH, _defer_relax=True,
                                  save_all=plan.get("save_all", False), overlap_factor=factor,
                                  dist_dif=plan.get("d_dif", .2), ene_diff=plan.get("e_dif", .1),
                                  **options)
    best = min(out.indices["recog"], key=lambda i: out.results[i].energy, default=None)
    energy = out.results[best].energy if best is not None else None
    if energy is not None:
        write_arc(root/"best.arc", [(out.optimized(best), energy)])
    return out, dict(state="ready" if best is not None else "empty", energy=energy,
                     best=best, **_counts(out))


def screen(tasks, db, plan):
    mode = plan.get("energy_filter", "absolute")
    cutoff = plan.get("deltaE", 2.)
    if (mode not in ("absolute", "endothermic", "off") or isinstance(cutoff, bool)
            or not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff) or cutoff < 0):
        raise ValueError("Invalid energy filter or deltaE")
    ads = db["ads"]
    rows = []
    for task in tasks:
        left, right = task["left"], task["right"]
        missing = sorted(name for name in set(left+right) if ads.get(name) is None)
        delta = None
        if missing:
            state = "blocked"
        else:
            delta = (sum(ads[x] for x in right) - sum(ads[x] for x in left)
                     - (len(right)-len(left))*db["surface"]["pristine"])
            skip = mode != "off" and (abs(delta) if mode == "absolute" else delta) > cutoff
            state = "filtered" if skip and task["type"] != "diffuse" else "accepted"
        rows.append(dict(name=task["name"], type=task["type"], state=state, missing=missing,
                         reason="missing_species_energy" if missing else (
                             "outside_energy_window" if state == "filtered" else None),
                         delta_eV=delta, mode=mode, cutoff_eV=cutoff))
    return rows


def options(plan, task):
    raw = task["raw"]
    cfg = {**plan, **raw}
    def budget(key, legacy, default):
        return raw.get(key, raw.get(legacy, plan.get(key, plan.get(legacy, default))))

    limit = budget("max_pairs", "desw_max", 50)
    ts = {**plan.get("ts_options", {}), **raw.get("ts_options", {})}
    if "ftol_desw" in cfg:
        ts.setdefault("neb_fmax", cfg["ftol_desw"])
    minimum = budget("min_pairs", "desw_min", 1)
    source = raw if any(k in raw for k in TARGET_KEYS) else plan
    targets = search_targets(**{k: source[k] for k in TARGET_KEYS if k in source},
                             default=3, ts_options=ts)
    if type(limit) is not int or (minimum is not None and type(minimum) is not int):
        raise ValueError("Pair budgets must be integers")
    return dict(**controls(plan), max_pairs=limit, min_pairs=min(minimum, limit) if minimum is not None else 1,
                **targets, ts_profile=cfg.get("ts_profile", "adaptive"),
                ts_options=ts,
                ts_slots=cfg.get("ts_slots", 3), ts_window=cfg.get("ts_window"),
                save_all=cfg.get("save_all", False), save_pairs=cfg.get("save_pairs", False),
                overlap_factor=plan.get("overlap_factor", .7))


def search(engine, prepared, folder, task, pool, plan, emit):
    key = task["left"][0]
    opts = options(plan, task)
    parallel = plan.get("parallel_reactions", 1)>1
    if parallel:
        opts.update(ts_window=1)
    outputs = dict(movie_frames=plan.get("movie_frames", 32), amplitude=plan.get("amplitude", .25))
    raw = task["raw"]
    if task["type"] == "diffuse":
        from .migration import diffuse
        return diffuse(engine, prepared, folder, key, pool[key], raw, opts, outputs, emit, _defer=parallel)
    if task["type"] == "transfer":
        from .pipeline import _transfer
        region = plan.get("is_region", "auto")
        if opts["active_indices"] is not None:
            from ase.io import read
            n = len(read(prepared, format="vasp"))
            db = json.loads(ADS.read_text())
            added = sum(len(db[name]) for name in task["left"])
            opts["active_indices"] = [*opts["active_indices"], *range(n, n+added)]
        if region == [[0, 1], [0, 1]]:
            region = "full"
        return _transfer(engine, prepared, folder, donor=(key, task["right"][0]),
                         acceptor=(task["left"][1], task["right"][1]), element=raw["X"],
                         max_structures=raw.get("max_structures", plan.get("max_structures", 50)),
                         is_region=region, emit=emit, outputs=outputs, _defer=parallel, **opts)
    cfg = {**plan, **raw}
    fs = dict(max_is=cfg.get("max_is", cfg.get("max_opt", 20)), energy_window=cfg.get("en_window", 1.),
              max_fs_num=cfg.get("max_fs_num", 0),
              dist_dif=plan.get("d_dif", .2), ene_diff=plan.get("e_dif", .1))
    if "fs_batch" in plan.get("performance", {}):
        fs["batch_size"] = plan["performance"]["fs_batch"]
    fs.update(plan.get("fs_options", {}))
    fs.update(task["raw"].get("fs_options", {}))
    if parallel and plan.get("batch_fs"):
        opts["_batch_fs"] = True
    elif parallel and len(plan.get("dissociate", [])) > 1 and plan.get("overlap_pairing", True):
        opts["_overlap_pairing"] = True
    result = engine.run_dissociation(prepared, folder, reactant=key, products=task["right"],
                                   prepared_initial=pool[key], emit=emit, outputs=outputs,
                                   fs_options=fs, _defer=parallel, **opts)
    return result if parallel else result.report


def index_results(root):
    import warnings
    from catpipe_tools.catalog import sync
    try:
        sync(root/"catpipe.db", [root])
    except Exception as exc:
        warnings.warn(f"Database not refreshed: {exc}. Rebuild with catpipe db import {root} --db {root}/catpipe.db")


def run_network(engine, slab, directory, plan, *, stage="search", resume=False):
    """Scope TS batch limits to this campaign, even when the engine is reused."""
    settings = plan.get("performance", {}) if isinstance(plan, dict) else {}
    report = getattr(engine, "_auto_report", None)
    if report:
        settings = {**report["selected"], **settings}
        settings.pop("parallel_reactions", None)
    if not settings or stage == "analyze":
        return _network(engine, slab, directory, plan, stage=stage, resume=resume)
    if getattr(engine, "backend", None) not in ("turbomace", "hpnn2"):
        raise ValueError("Per-stage performance settings require TurboMACE or HPNN2")
    previous = getattr(engine, "rxn_batches", None)
    engine.rxn_batches = settings
    try:
        return _network(engine, slab, directory, plan, stage=stage, resume=resume)
    finally:
        if previous is None:
            del engine.rxn_batches
        else:
            engine.rxn_batches = previous


def _network(engine, slab, directory, plan, *, stage, resume):
    """Resume at completed surface, species and reaction boundaries."""
    from .campaign_state import Events, digest, load_pool, preserve, read, save_pool, signature, trim_cuda
    if stage not in ("prepare", "filter", "search", "analyze"):
        raise ValueError("Unknown stage")
    species, tasks = normalize(plan)
    root = Path(directory)
    if stage == "analyze":
        summary = read(root/"summary.json")
        if not summary or read(root/"plan.json") != plan:
            raise ValueError("Analysis requires an existing matching campaign")
        rebuild(root, summary)
        _write(root/"blocked.json", [r for r in summary.get("jobs", []) if r["state"] == "blocked"])
        _write(root/"summary.json", summary)
        index_results(root)
        return summary
    from .backends import validate_stage
    validate_stage(getattr(engine, "backend", "hpnn"), stage)
    stamp = signature(engine, slab, plan)
    if resume:
        previous = read(root/"summary.json")
        if previous and previous.get("jobs") and stage == "prepare":
            raise ValueError("Preparation already complete. Resume with filter or search")
        if read(root/"signature.json") != stamp:
            raise ValueError("Campaign inputs changed or missing signature. Check surface method and version or use a fresh output directory")
    else:
        root.mkdir(parents=True)
        _write(root/"plan.json", plan)
        _write(root/"tasks.json", dict(species=species, tasks=tasks))
        _write(root/"signature.json", stamp)
    emit = Events(root)
    emit("start", stage=stage, resume=resume, species=len(species), reactions=len(tasks),
         backend=getattr(engine, "backend", "hpnn"), device=str(engine.device), batch=engine.batch_size, model=str(engine.model_path))
    report = getattr(engine, "_auto_report", None)
    if report:
        _write(root/"autotune.json", report)
        plan = dict(plan, performance=engine.rxn_batches,
                    parallel_reactions=report["selected"].get("parallel_reactions", plan.get("parallel_reactions", 1)))
    surface_dir = root/"surface"
    prepared = surface_dir/"surface.vasp"
    surface = read(surface_dir/"status.json")
    if not surface:
        preserve(surface_dir)
        try:
            surface = relax_surface(engine, slab, surface_dir, plan)
        except Exception as exc:
            emit("surface_error", error=str(exc))
            (root/"error.log").write_text(format_exc())
            raise
        surface["checksum"] = digest(prepared)
        if (surface_dir/"surface.arc").exists():
            surface["arc_checksum"] = digest(surface_dir/"surface.arc")
        _write(surface_dir/"status.json", surface)
    elif surface["checksum"] != digest(prepared):
        raise ValueError("Relaxed surface changed")
    if "arc_checksum" in surface and digest(surface_dir/"surface.arc") != surface["arc_checksum"]:
        raise ValueError("Surface archive changed")
    if "fixed_indices" in surface:
        plan = dict(plan, fixed_indices=surface["fixed_indices"], active_indices=None, fixbelow=None)
    emit("surface", energy=surface["energy"], fmax=surface.get("fmax"),
         steps=surface.get("steps"), fixed=len(surface.get("fixed_indices", [])),
         vacancies=len(surface.get("vacancies", [])),
         failed_vacancies=len(surface.get("failed_vacancies", [])))
    pool, records = {}, {}
    mobile = {t["left"][0] for t in tasks if t["type"] == "diffuse"}
    summary = dict(surface=surface, species=records, reactions=len(tasks), errors=0, stage=stage)

    def checkpoint():
        summary["elapsed_s"] = perf_counter()-emit.start
        summary["states"] = dict(Counter(r["state"] for r in summary.get("jobs", [])))
        _write(root/"summary.json", summary)

    width = plan.get("parallel_reactions", 1)
    batch_is = width > 1 and plan.get("batch_is", False)

    def species_job(pos, name):
        folder = root/"species"/name
        row = read(folder/"status.json")
        cached = bool(row and row["state"] in ("ready", "empty"))
        t = perf_counter()
        try:
            if cached:
                if row["state"] == "ready":
                    pool[name] = load_pool(folder, row["checksum"])
            else:
                preserve(folder)
                settings = dict(plan, is_region="full") if name in mobile else plan
                if batch_is:
                    pool[name], row = yield from prepare_one(engine, prepared, folder, name, settings,
                                                             _defer_relax=True)
                else:
                    pool[name], row = prepare_one(engine, prepared, folder, name, settings)
                if row["state"] == "ready":
                    row["checksum"] = save_pool(folder, pool[name])
                wait = pool[name].relax_wait_s if batch_is and pool[name] is not None else 0.
                row.update(seconds=perf_counter()-t-wait)
                _write(folder/"status.json", row)
        except Exception as exc:
            folder.mkdir(exist_ok=True)
            (folder/"error.log").write_text(format_exc())
            row = dict(state="error", energy=None, error=str(exc), seconds=perf_counter()-t)
            _write(folder/"status.json", row)
            summary["errors"] += 1
        if not cached:
            row.update(trim_cuda(engine))
        records[name] = row
        emit("species", name=name, progress=f"{pos}/{len(species)}", cached=cached, **row)
        checkpoint()
    schedule(engine, (species_job(pos, name) for pos, name in enumerate(species, 1)),
             width if batch_is else 1, emit, stage="is")
    db = dict(surface=dict(pristine=surface["energy"]),
              ads={k:v["energy"] for k,v in records.items()}, barrier={})
    if stage != "prepare":
        rows = summary["jobs"] = screen(tasks, db, plan)
        (root/"screening").mkdir(exist_ok=True)
        _write(root/"screening/reactions.json", rows)
        for state in ("accepted", "blocked", "filtered"):
            _write(root/f"screening/{state}.json", [r for r in rows if r["state"] == state])
        table(root/"screening/reaction_energy.csv", rows, "name type state delta_eV cutoff_eV mode missing reason")
        for task, row in zip(tasks, rows, strict=True):
            emit("screen", **row)
            folder = root/task["type"]/task["name"]
            done = read(folder/"status.json")
            inputs = {s:records[s].get("checksum") for s in task["left"] + task["right"]}
            row["inputs"] = inputs
            archived = ((folder/"summary.json").is_file() and (folder/"good/index.json").is_file()
                        and (folder/"verified/index.json").is_file())
            if (row["state"] == "accepted" and done and done.get("complete")
                    and done.get("inputs") == inputs and (archived or done["state"] == "blocked")):
                row.update(done)
                emit("reused", name=row["name"])
        checkpoint()
        if stage == "search":

            def reaction(pos, task, row):
                name = task["name"]
                folder = root/task["type"]/name
                folder.parent.mkdir(exist_ok=True)
                preserve(folder)
                t = perf_counter()
                row["state"] = "running"
                emit("reaction", name=name, progress=f"{pos}/{len(tasks)}")
                checkpoint()
                def event(kind, **data):
                    emit(kind, reaction=name, **data)
                wait = 0.
                try:
                    report = search(engine, prepared, folder, task, pool, plan, event)
                    if width > 1:
                        result = yield from report
                        report = result.report if task["type"] == "dissociate" else result
                        wait = report.get("parallel_wait_s", 0.) + report.get("fs_wait_s", 0.)
                    counts = report["counts"]
                    state = ("verified" if counts["verified"] else "good" if counts["good"]
                             else "exhausted" if report["status"] == "failed" else report["status"])
                    row.update(state=state, counts=counts, complete=True,
                               pairs=report.get("pair_count", 0), attempts=len(report["attempts"]), **search_summary(report))
                except MissingReactant as exc:
                    folder.mkdir(exist_ok=True)
                    row.update(state="blocked", missing=[exc.species], complete=True,
                               reason="unmatched_molecular_initial", pairs=0, attempts=0)
                    _write(folder/"summary.json", row)
                except Exception as exc:
                    folder.mkdir(exist_ok=True)
                    (folder/"error.log").write_text(format_exc())
                    row.update(state="failed", error=str(exc), complete=False)
                    summary["errors"] += 1
                row.update(trim_cuda(engine))
                row["seconds"] = perf_counter()-t-wait
                _write(folder/"status.json", row)
                emit("reaction_end", **row)
                checkpoint()

            cursors = (reaction(pos, task, row)
                       for pos, (task, row) in enumerate(zip(tasks, rows, strict=True), 1)
                       if row["state"] == "accepted")
            schedule(engine, cursors, width, emit)
    blocked = [r for r in summary.get("jobs", []) if r["state"] == "blocked"]
    _write(root/"blocked.json", blocked)
    rebuild(root, summary)
    checkpoint()
    index_results(root)
    emit("end", errors=summary["errors"], stage=stage)
    return summary


def launch(args, plan):
    """Shared entry point for catpipe-network and CatPipe-format catpipe-pipeline."""
    from .backends import HPNN_BACKENDS, create_engine, resolve_backend
    normalize(plan)
    engine = None
    if args.stage != "analyze":
        kind = resolve_backend(args.model, getattr(args, "backend", "auto"))
        options = {"solver_cache_size": 1} if kind in HPNN_BACKENDS else {}
        engine = create_engine(args.model, backend=kind, device=args.device, batch_size=args.batch_size,
                               d3_backend=getattr(args, "d3_backend", "auto"),
                               stage=args.stage or "search", d3=plan.get("with_D3", True), **options)
    result = run_network(engine, args.slab, args.output, plan,
                         stage=args.stage or "search", resume=args.resume)
    if result["errors"]:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "slab", "plan", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    from .backends import add_backend_args
    add_backend_args(parser)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", choices=["prepare", "filter", "search", "analyze"], default="search")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    launch(args, json.loads(args.plan.read_text()))


if __name__ == "__main__":
    main()
