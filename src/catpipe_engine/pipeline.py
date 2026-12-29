"""Run several reactions on one slab and one resident engine."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from ._chem import ADS, GRAPH
from .verification import write_indexes
from catpipe_tools.quality import grade
from .parallel_ts import cooperative
from .workflow import TARGET_KEYS, search_summary, search_targets, DissociationRun, _counts, _json_default, _search, _ts_window, ts_controls


def _write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, default=_json_default, indent=2, allow_nan=False,
                              ensure_ascii=False)+"\n")
    tmp.replace(path)


@cooperative
def _transfer(engine, slab, root, *, donor, acceptor, element, emit, outputs,
              max_pairs=3, min_pairs=1, good_target=None, verified_target=None, ts_profile="default",
              ts_options=None, ts_window=None, ts_slots=3, save_details=False,
              ads=ADS, graph=GRAPH, steps=200, fmax=.03, **options):
    start = perf_counter()
    ts_window = _ts_window(ts_profile, ts_window)
    targets = search_targets(good_target, verified_target, ts_options=ts_options)
    if not 1 <= min_pairs <= max_pairs or min(ts_window, ts_slots) < 1:
        raise ValueError("Invalid pair limits or TS controls")
    controls = ts_controls(ts_profile, ts_options)
    root.mkdir()
    config = root/"config.json"
    _write(config, dict(adsjson=str(Path(ads).resolve()), graphjson=str(Path(graph).resolve())))
    out = engine.transfer(slab, root, donor=donor, acceptor=acceptor, element=element,
                          ads=ads, graph=graph, steps=steps, fmax=fmax, **options)
    report = dict(donor=donor, acceptor=acceptor, element=element, initial=_counts(out.initial),
                  final=_counts(out.final), min_pairs=min_pairs, max_pairs=max_pairs,
                  **targets, ts_window=ts_window, ts_slots=ts_slots, ts_options=controls,
                  attempts=[], transfer_hits=[], seconds={"endpoints_and_pairing":perf_counter()-start})
    emit("initial", **report["initial"])
    emit("final", pairs=len(out.pairs), **report["final"])
    run = DissociationRun(report, out.initial, out)
    t = perf_counter()
    report["status"] = yield from _search(engine, run, root, config, max_pairs, controls, save_details,
                               emit=emit, outputs=outputs)
    report["seconds"]["search"] = perf_counter()-t-report.get("parallel_wait_s", 0.)
    report["total_s"] = perf_counter()-start-report.get("parallel_wait_s", 0.)
    report["counts"] = write_indexes(root, report["transfer_hits"])
    _write(root/"summary.json", report)
    return report


def _index(root, rows):
    fields = ["reaction", "key", "verified", "strict_verified", "strict_status", "quality", "ts_eV", "initial_eV", "final_eV",
              "barrier_eV", "reverse_barrier_eV", "reaction_eV", "directory"]
    with (root/"saddles.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=fields)
        table.writeheader()
        for row in rows:
            folder = root/row["directory"]
            path = folder/"good/index.json"
            if not path.exists():
                continue
            for hit in json.loads(path.read_text()):
                v = hit["verification"]
                sub = grade(hit)["quality"]
                table.writerow(dict(reaction=row["name"], key=hit["key"], **grade(hit),
                                    **v.get("energies", {"ts_eV":hit["ts_eV"]}),
                                    directory=str((folder/sub/hit["key"]).relative_to(root))))


def run_pipeline(engine, slab, directory, reactions, *, defaults=None, movie_frames=32,
                 amplitude=.25, continue_on_error=True):
    """Run independent dissociation/transfer jobs in order. Never reuse an output directory."""
    slab, root = Path(slab).resolve(), Path(directory)
    if not slab.is_file():
        raise FileNotFoundError(slab)
    reactions = list(reactions)
    if not reactions or not all(isinstance(x, dict) for x in reactions):
        raise ValueError("Supply a nonempty list of reaction objects")
    if type(movie_frames) is not int or movie_frames < 4 or not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Expected >=4 movie frames and positive amplitude")
    outputs = dict(movie_frames=movie_frames, amplitude=amplitude)
    defaults = dict(defaults or {})
    root.mkdir(parents=True)
    _write(root/"plan.json", dict(defaults=defaults, reactions=reactions, **outputs,
                                  continue_on_error=continue_on_error))
    _write(root/"run.json", dict(slab=slab, batch_size=getattr(engine,"batch_size",None),
                                 device=str(getattr(engine,"device","unknown")),
                                 d3=getattr(engine,"dispersion",None) is not None,
                                 model=getattr(engine,"model_path",None)))
    start = perf_counter()
    rows = []
    with (root/"pipeline.jsonl").open("w", buffering=1) as log:
        for i, task in enumerate(reactions, 1):
            opts = dict(save_all=True)
            opts.update(defaults)
            if any(k in task for k in TARGET_KEYS):
                for k in TARGET_KEYS:
                    opts.pop(k, None)
            opts.update(task)
            kind = opts.pop("type", "dissociate")
            name = opts.pop("name", opts.get("reactant", kind))
            folder = root/f"reaction_{i:03d}"
            row = dict(name=name, type=kind, directory=folder.name)
            rows.append(row)
            def emit(event, **data):
                record = dict(seconds=round(perf_counter()-start, 4), job=i, name=name,
                              event=event, **data)
                line = json.dumps(record, default=_json_default, ensure_ascii=False)
                print(line, file=log)
                print(line, flush=True)
            t = perf_counter()
            emit("start", directory=folder.name)
            try:
                for k in ("ts_options", "fs_options"):
                    if k in task:
                        opts[k] = {**defaults.get(k, {}), **task[k]}
                if kind == "dissociate":
                    report = engine.run_dissociation(slab, folder, emit=emit, outputs=outputs, **opts).report
                elif kind == "transfer":
                    report = _transfer(engine, slab, folder, emit=emit, outputs=outputs, **opts)
                else:
                    raise ValueError(f"Unknown reaction type {kind}")
                row.update(status=report["status"], counts=report["counts"],
                           pairs=report.get("pair_count", 0), attempts=len(report["attempts"]), **search_summary(report))
            except Exception as error:
                row.update(status="error", error=str(error))
                folder.mkdir(exist_ok=True)
                (folder/"error.log").write_text(traceback.format_exc())
                if not continue_on_error:
                    raise
            finally:
                row["elapsed_s"] = perf_counter()-t
                emit("end", **{k:v for k,v in row.items() if k != "name"})
                totals = {k:sum(r.get("counts", {}).get(k, 0) for r in rows)
                          for k in ("good", "verified", "strict_verified", "matched")}
                summary = dict(jobs=rows, counts=totals, errors=sum(r["status"]=="error" for r in rows),
                               elapsed_s=perf_counter()-start)
                _write(root/"summary.json", summary)
                _index(root, rows)
    return summary


def main():
    from .backends import create_engine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("slab", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    from .backends import add_backend_args
    add_backend_args(parser)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume a CatPipe network plan")
    parser.add_argument("--stage", choices=["prepare", "filter", "search", "analyze"])
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if "reactions" not in plan:
        from .campaign import launch
        if args.d3 and plan.get("with_D3") is False:
            parser.error("--d3 conflicts with with_D3=false")
        return launch(args, plan)
    if args.resume or args.stage:
        parser.error("--resume and --stage require a CatPipe network plan")
    if args.output.exists():
        parser.error("Output directory already exists")
    engine = create_engine(args.model, backend=args.backend, stage="search", d3_backend=args.d3_backend, device=args.device, batch_size=args.batch_size, d3=args.d3)
    engine.model_path = args.model.resolve()
    result = run_pipeline(engine, args.slab, args.output, **plan)
    if result["errors"]:
        raise SystemExit(2)
    if not result["counts"]["good"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
