"""Offline database commands and independent retry checkpoints."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from catpipe_tools import catalog
from . import project


def commands(sub):
    db = sub.add_parser("db", help="index and query network results")
    actions = db.add_subparsers(dest="action", required=True)
    for action in ("import", "list", "query", "export"):
        cmd = actions.add_parser(action)
        cmd.add_argument("--db", type=Path, default=Path("catpipe.db"))
        if action == "import":
            cmd.add_argument("roots", type=Path, nargs="+")
        if action in ("query", "export"):
            cmd.add_argument("--quality", choices=catalog.LEVELS, default="verified")
            cmd.add_argument("--reaction")
            cmd.add_argument("--run", type=int)
        if action == "export":
            cmd.add_argument("-o", "--output", type=Path, required=True)
    cmd = sub.add_parser("retry", help="prepare a new checkpoint for unverified reactions")
    cmd.add_argument("root", type=Path)
    cmd.add_argument("--db", type=Path, help="exclude reactions verified in compatible runs")
    cmd.add_argument("--reaction", action="append")
    cmd.add_argument("--state", action="append")
    cmd.add_argument("--reason", help="filter by stop_reason")
    cmd.add_argument("--max-pairs", type=int)
    cmd.add_argument("--verified-target", type=int)
    cmd.add_argument("--full-check", action="store_true")
    cmd.add_argument("--model", type=Path)
    mode = cmd.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("-o", "--output", type=Path)


def select(summary, signature, args):
    done = set()
    if args.db:
        if not args.db.is_file():
            raise FileNotFoundError(args.db)
        domain = catalog.scope(signature, summary["surface"])
        with catalog.database(args.db) as conn:
            if not any(r["scope"] == domain for r in catalog.runs(conn)):
                raise ValueError("Database has no compatible surface and calculator")
            done = {r["reaction"] for r in catalog.winners(conn, domain=domain)}
    jobs = summary.get("jobs", [])
    unknown = set(args.reaction or ()) - {j["name"] for j in jobs}
    if unknown:
        raise ValueError(f"Unknown reactions: {sorted(unknown)}")
    return [j["name"] for j in jobs
            if j["name"] not in done and (j.get("complete") or j["state"] == "failed")
            and j["state"] not in ("blocked", "filtered", "verified", "accepted", "pending", "running")
            and (not args.reaction or j["name"] in args.reaction)
            and (not args.state or j["state"] in args.state)
            and (not args.reason or j.get("stop_reason") == args.reason)]


def retry(args):
    from catpipe_engine.campaign_state import digest, ADS, GRAPH
    root = args.root.resolve()
    signature = catalog.read(root/"signature.json")
    summary = catalog.read(root/"summary.json")
    plan = catalog.read(root/"plan.json")
    if signature["plan"] != plan:
        raise ValueError("Plan differs from checkpoint")
    names = select(summary, signature, args)
    if not names:
        print("[]")
        return
    _, original = project.validate_plan(plan)
    for kind in ("dissociate", "transfer", "diffuse", "migration", "adsorption"):
        plan.pop(kind, None)
    plan["retry_of"] = str(root)
    for task in original:
        if task["name"] in names:
            plan.setdefault(task["type"], []).append(task["raw"])
    for cfg in [plan, *(t["raw"] for t in original if t["name"] in names)]:
        if args.max_pairs is not None:
            cfg["max_pairs"] = args.max_pairs
        if args.verified_target is not None:
            cfg.pop("good_target", None)
            cfg["verified_target"] = args.verified_target
        if args.full_check:
            cfg.setdefault("ts_options", {})["full_check"] = True
    species, tasks = project.validate_plan(plan)
    if {t["name"] for t in tasks} != set(names):
        raise ValueError("Reaction names differ from checkpoint")
    print(json.dumps(names, indent=2))
    if args.dry_run:
        return
    if signature["ads"] != digest(ADS) or signature["graph"] != digest(GRAPH):
        raise ValueError("Chemistry libraries differ from checkpoint")
    if args.model and signature["model"] != digest(args.model):
        raise ValueError("Model differs from checkpoint")
    out = args.output.resolve()
    if out.exists() or root in out.parents:
        raise ValueError("Choose a new directory outside the source run")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        base = Path(tmp)/"project"
        run = base/"run"
        surface = summary["surface"]
        for folder, row in [(Path("surface"), surface), *(
                (Path("species")/catalog.component(n), summary["species"][n]) for n in species)]:
            if folder.parts[0] == "species" and row["state"] != "ready":
                continue
            if catalog.read(root/folder/"status.json") != row:
                raise ValueError(f"Checkpoint mismatch at {folder}")
            dest = run/folder
            dest.mkdir(parents=True)
            for f in (root/folder).iterdir():
                if f.name in ("surface.vasp", "surface.arc", "input.vasp", "status.json",
                               "pool.npz", "best.arc") or f.name.endswith("_recog.dmol-arc"):
                    shutil.copyfile(f, dest/f.name)
            if digest(dest/("surface.vasp" if row is surface else "pool.npz")) != row["checksum"]:
                raise ValueError(f"Checksum mismatch at {folder}")
        if "arc_checksum" in surface and digest(run/"surface/surface.arc") != surface["arc_checksum"]:
            raise ValueError("Surface ARC differs from checkpoint")
        shutil.copyfile(run/"surface/surface.vasp", base/"surface.vasp")
        model = str(args.model.resolve()) if args.model else "model.pth"
        (base/"catpipe.toml").write_text(f'[calculator]\nmodel = {json.dumps(model, ensure_ascii=False)}\n')
        for file, data in [(base/"reactions.json", plan), (run/"plan.json", plan),
                           (run/"tasks.json", dict(species=species, tasks=tasks)),
                           (run/"retry.json", dict(parent=str(root), signature=signature, reactions=names)),
                           (run/"signature.json", dict(signature, plan=plan, slab=surface["checksum"]))]:
            file.write_text(catalog.encode(data)+"\n")
        project.load(base/"catpipe.toml", require_model=bool(args.model))
        base.rename(out)
    print(f'Prepared {out}. Continue with catpipe resume -c "{out}/catpipe.toml"')


def dispatch(args):
    if args.command == "retry":
        return retry(args)
    if args.action == "import":
        result = catalog.sync(args.db, args.roots)
    else:
        with catalog.database(args.db) as conn:
            if args.action == "list":
                result = catalog.runs(conn)
            else:
                result = catalog.winners(conn, args.quality, name=args.reaction, run=args.run)
                if args.action == "export":
                    catalog.export(conn, result, args.output, args.quality)
                    result = {"exported": len(result)}
    print(json.dumps(result, indent=2))
