"""Run a CatPipe project or invoke a standalone calculation."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
import sqlite3
from . import records, library_cli

from . import __version__, doctor, project, status

TOOLS = {
    "cluster": "cluster_cli", "predict": "cli", "relax": "relax_cli", "opt": "catpipe_cli", "freq": "freq_cli",
    "dimer": "dimer_cli", "neb": "neb_cli", "connect": "connectivity_cli",
    "auto-ts": "auto_ts_cli", "replay": "pair_archive", "dissociate": "workflow_cli",
    "network": "campaign", "pipeline": "pipeline", "tools": "catpipe_tools.__main__",
}


def delegate(name, args):
    module = TOOLS[name]
    if name != "tools":
        module = "catpipe_engine." + module
    previous = sys.argv
    try:
        sys.argv = ["catpipe " + name, *args]
        return import_module(module).main()
    finally:
        sys.argv = previous


def single_point(p):
    """Exercise the configured engine and D3 without creating a campaign."""
    import numpy as np
    from catpipe_engine.backends import create_engine

    options = {"head": p.dpa3_head} if p.backend == "dpa3" else {}
    engine = create_engine(p.model, backend=p.backend, device=p.device, batch_size=1, **options,
                           d3_backend=p.d3_backend, d3_damping=p.d3_damping, d3=p.plan.get("with_D3", True))
    pred = engine.calculate(p.atoms)
    forces = np.asarray(pred.forces)
    if (forces.shape != (len(p.atoms), 3) or not np.isfinite(forces).all()
            or not np.isfinite(pred.energy)):
        raise ValueError("Invalid single-point energy or forces")
    fmax = np.linalg.norm(forces, axis=1).max()
    print(f"Single point passed. Energy {pred.energy:.8f} eV, max force {fmax:.6f} eV/A")


def execute(p, stage, resume):
    from catpipe_engine.campaign import run_network
    if resume:
        if not (p.output / "signature.json").is_file():
            raise ValueError(f"No checkpoint in {p.output}")
        if json.loads((p.output / "plan.json").read_text()) != p.plan:
            raise ValueError("Plan differs from checkpoint, restore settings or choose new output")
    elif p.output.exists():
        raise FileExistsError(f"{p.output} already exists, use resume or choose new output")
    batch = p.batch_size
    engine = project.campaign_engine(p, stage)
    if batch == "auto" and p.backend == "hpnn2" and stage != "analyze":
        from .tune import automatic
        automatic(p, engine, stage)
    elif batch == "auto" and p.backend == "hpnn":
        from catpipe_engine.frequency import _auto_batch
        engine.batch_size = _auto_batch(engine, p.atoms, 8)
    return run_network(engine, p.slab, p.output, p.plan, stage=stage, resume=resume)


def commands():
    parser = argparse.ArgumentParser(prog="catpipe", description=__doc__,
                                     epilog="Standalone commands: " + ", ".join(TOOLS))
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = parser.add_subparsers(dest="command", required=True)
    gui = sub.add_parser("gui", help="local project workbench and structure viewer")
    gui.add_argument("roots", type=Path, nargs="*", help="campaign outputs or verified export directories")
    gui.add_argument("--port", type=int, default=8765)
    gui.add_argument("--no-browser", action="store_true")
    sub.add_parser("wizard", help="prepare a new project step by step, then open the menu")
    menu = sub.add_parser("menu", help="interactive project setup and reaction editor")
    menu.add_argument("-c", "--config", type=Path)
    from . import surfaces
    surfaces.commands(sub)
    doctor.add_options(sub.add_parser("doctor", help="diagnose dependencies, CUDA and packaged data"))
    init = sub.add_parser("init", help="create project templates without overwriting inputs")
    init.add_argument("directory", type=Path, nargs="?", default=Path("."))
    init.add_argument("--template", choices=project.TEMPLATES, default=project.DEFAULT_TEMPLATE)
    init.add_argument("--preset", choices=project.PRESETS, default="standard")
    init.add_argument("--model", type=Path, help="reference an existing trusted model file")
    surface = init.add_mutually_exclusive_group()
    surface.add_argument("--surface", type=Path, help="reference an existing input slab")
    surface.add_argument("--example-surface", action="store_true", help="copy the bcc Fe(100) 2x2 example")
    for name, text in (("check", "validate inputs and optionally run a single point"),
                       ("run", "start a new network"), ("resume", "continue a network"),
                       ("status", "show checkpoint counters"), ("analyze", "rebuild result tables")):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument("-c", "--config", type=Path, default=Path("catpipe.toml"))
        if name in ("run", "resume"):
            cmd.add_argument("--stage", choices=("prepare", "filter", "search"), default="search")
        if name in ("status", "analyze"):
            cmd.add_argument("--output", type=Path, help="use an existing run without TOML")
        if name == "status":
            cmd.add_argument("--json", action="store_true", help="JSON or one JSON object per refresh")
            cmd.add_argument("--watch", nargs="?", type=float, const=5, metavar="SECONDS",
                             help="refresh until end or Ctrl+C (default 5 s)")
            cmd.add_argument("--gpu", action="store_true", help="query host GPUs via nvidia-smi")
            cmd.add_argument("--details", action="store_true", help="list issues and slow reactions")
        if name == "check":
            cmd.add_argument("--single-point", action="store_true", help="load the trusted model and evaluate the slab on CUDA")
            cmd.add_argument("--no-model", action="store_true", help="skip model file existence check")
            cmd.add_argument("--show-plan", action="store_true", help="print only the resolved JSON plan")
    tune = sub.add_parser("tune", help="benchmark HPNN2 or TurboMACE RXN batches on the selected GPU")
    tune.add_argument("-c", "--config", type=Path, default=Path("catpipe.toml"))
    tune.add_argument("--max-batch", type=int, default=256, help="trial frame limit (default 256)")
    tune.add_argument("--max-paths", type=int, default=32, help="parallel reaction limit (default 32)")
    tune.add_argument("--repeats", type=int, default=2, help="timed runs after warm-up (default 2)")
    records.commands(sub)
    library_cli.commands(sub)
    return parser


def dispatch(args):
    if args.command == "surfaces":
        from . import surfaces
        return surfaces.dispatch(args)
    if args.command in ("ads", "parallel"):
        return library_cli.dispatch(args)
    if args.command == "gui":
        from .gui import serve
        return serve(args.roots, args.port, not args.no_browser)
    if args.command in ("menu", "wizard"):
        from .menu import run
        return run(getattr(args, "config", None), main, start=args.command == "wizard")
    if args.command in ("db", "retry"):
        return records.dispatch(args)
    if args.command == "doctor":
        if doctor.run(args):
            raise SystemExit(1)
        return
    if args.command == "init":
        project.init(args.directory, template=args.template, preset=args.preset, model=args.model,
                     slab=args.surface, example_surface=args.example_surface)
        print(f"Created {args.directory.resolve()} ({args.template}, {args.preset}).")
        if not args.surface and not (args.directory / "surface.vasp").is_file():
            print("Supply surface.vasp or edit surface.structure.")
        if not args.model and not (args.directory / "model.pth").is_file():
            print("Supply a trusted model.pth or edit calculator.model.")
        print("Run catpipe check in the project directory.")
        return
    path = args.config.resolve()
    if args.command in ("status", "analyze"):
        root = args.output or project.output_path(path, project.config(path))
        if args.command == "status":
            return status.show(root, args)
        from catpipe_engine.campaign import run_network
        plan = json.loads((root / "plan.json").read_text())
        result = run_network(None, None, root, plan, stage="analyze")
    else:
        if args.command == "check" and args.single_point and (args.no_model or args.show_plan):
            raise ValueError("--single-point cannot be combined with --no-model or --show-plan")
        p = project.load(path, require_model=not getattr(args, "no_model", False))
        if args.command == "check" and args.show_plan:
            print(json.dumps(p.plan, indent=2, allow_nan=False))
            return
        print(f"{len(p.atoms)} atoms, {len(p.species)} species, {len(p.tasks)} reactions, "
              f"backend={p.backend}, device={p.device}, batch={p.batch_size}, output={p.output}")
        if args.command == "check":
            if args.single_point:
                single_point(p)
            else:
                print("Inputs valid. Model execution and CUDA were not tested.")
            return
        if args.command == "tune":
            from . import tune
            return tune.run(p, args)
        result = execute(p, args.stage, args.command == "resume")
    if result["errors"]:
        raise SystemExit(2)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv and sys.stdin.isatty():
        argv = ["menu"]
    if argv and argv[0] in TOOLS:
        return delegate(argv[0], argv[1:])
    parser = commands()
    args = parser.parse_args(argv)
    try:
        dispatch(args)
    except (sqlite3.Error, ValueError, OSError, ImportError, RuntimeError, TypeError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
