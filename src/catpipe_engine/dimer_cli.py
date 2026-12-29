"""Fixed-cell Dimer search with an optional in-memory frequency check."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import cli_engine, add_d3_backend
from .motion import METHODS
from .freq_cli import save_result


def main():
    from ase.io import read, write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("mode", type=Path, help="Cartesian MODECAR, one xyz row per atom")
    parser.add_argument("output", type=Path, help="new directory")
    parser.add_argument("--calculator-backend", dest="backend", choices=("auto", "hpnn", "turbomace", "eqv2"), default="auto")
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    add_d3_backend(parser)
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--format")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--skin", type=float, default=.3)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--backend", dest="dimer_backend", choices=["auto", "native", "python"], default="auto")
    parser.add_argument("--fast-rotation", action="store_true", help="accelerate intermediate CUDA rotations")
    parser.add_argument("--verify", action="store_true", help="require exactly one imaginary mode")
    parser.add_argument("--delta", type=float, default=.01, help="frequency displacement in Angstrom")
    parser.add_argument("--imaginary-threshold", type=float, default=0., help="cm^-1")
    parser.add_argument("--batch-size", type=lambda v: v if v == "auto" else int(v),
                        default="auto", help="frequency batch size")
    parser.add_argument("--optimizer", choices=METHODS, default="lbfgs")
    controls = dict(dt=.1, dtmax=.12, damping=.1, dr=.005, rot_max=4, fn_min=.01, fn_max=1., steps=300, fmax=.03,
                    maxstep=.1, alpha=50., memory=10)
    for name, value in controls.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    add_constraint_args(parser)
    args = parser.parse_args()
    if args.fast_rotation and (args.dimer_backend == "python" or args.no_graph):
        parser.error("--fast-rotation requires native CUDA graphs")
    if args.dimer_backend == "native" and args.no_graph:
        parser.error("Native Dimer requires CUDA Graph")
    folder = args.output
    if folder.exists():
        parser.error("Output directory already exists")
    fmt = args.format or ("dmol-arc" if args.input.suffix.lower() == ".arc" else None)
    a = read(args.input, format=fmt, index=args.index)
    engine = cli_engine(args, parser, search=True)
    start = perf_counter()
    r = engine.dimer(a, args.mode, backend=args.dimer_backend, optimizer=args.optimizer, fast_rotation=args.fast_rotation,
                     **constraint_args(args),
                     **{name: getattr(args, name) for name in controls})
    info = dict(native_queue=engine.last_dimer, dimer_seconds=perf_counter()-start, status=r.status, converged=r.converged,
                active_indices=r.active_indices.tolist(), options=vars(args),
                **r.history[-1])
    folder.mkdir(parents=True)
    write(folder/"center.extxyz", r.structure, write_results=False)
    np.savetxt(folder/"NEWMODECAR", r.mode)
    np.savetxt(folder/"forces.txt", r.forces)
    (folder/"history.json").write_text(json.dumps(r.history, indent=2))
    if args.verify and r.converged:
        vib = engine.frequency(r.structure, batch_size=args.batch_size, displacement=args.delta,
                               imaginary_threshold=args.imaginary_threshold)
        check = save_result(vib, folder/"frequency")
        info.update(imaginary_cm1=check["imaginary_cm1"],
                    first_order=len(check["imaginary_cm1"]) == 1)
    (folder/"summary.json").write_text(json.dumps(info, default=str, indent=2, allow_nan=False))
    print(r.status, r.steps, "steps,", r.evaluations, "force evaluations, fmax", r.fmax)
    if "first_order" in info:
        print("Imaginary modes (cm^-1)", info["imaginary_cm1"])
    if not r.converged or info.get("first_order") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
