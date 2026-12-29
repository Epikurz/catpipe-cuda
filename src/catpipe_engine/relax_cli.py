"""Fixed-cell ARC or extended XYZ relaxation."""
import argparse
import json
from pathlib import Path
import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import add_backend_args, cli_engine
from .lasp_output import write_arc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_backend_args(parser)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--fmax", type=float, default=.03)
    parser.add_argument("--criterion", choices=("norm", "component"), default="norm")
    parser.add_argument("--alpha", type=float, default=12.)
    parser.add_argument("--maxstep", type=float, default=.15)
    parser.add_argument("--memory", type=int, default=24)
    parser.add_argument("--forces",action="store_true",help="also write allfor.arc beside the output ARC")
    add_constraint_args(parser)
    args = parser.parse_args()
    report = args.output.with_suffix(".json")
    force_path = args.output.with_name("allfor.arc") if args.forces else None
    if args.forces and (args.output.suffix.lower() in (".xyz",".extxyz")
                        or force_path.exists() or args.output==force_path):
        parser.error("--forces requires ARC output and an unused allfor.arc")
    if args.output == report or report.exists() or args.output.exists():
        parser.error("Choose a new output path with an unused .json sidecar")
    try:
        from ase.io import read, write
        from ase.constraints import FixAtoms
    except ImportError:
        parser.error("Install catpipe-cuda[arc] for ARC support")
    fmt = "extxyz" if args.input.suffix.lower() in (".extxyz", ".xyz") else "dmol-arc"
    frames = read(args.input, index=":", format=fmt)
    if not frames or not all(np.all(a.pbc) for a in frames):
        parser.error("Expected periodic structures")
    engine = cli_engine(args, parser)
    results = engine.optimize(frames, **constraint_args(args), steps=args.steps,
                              fmax=args.fmax, criterion=args.criterion, alpha=args.alpha,
                              memory=args.memory, maxstep=args.maxstep)
    if args.output.suffix.lower() in (".extxyz", ".xyz"):
        output = []
        for a, r in zip(frames, results, strict=True):
            out = a.copy()
            out.positions[:] = r.positions
            out.set_constraint(FixAtoms(mask=~np.isin(np.arange(len(a)), r.active_indices)))
            out.info["energy"] = r.energy
            output.append(out)
        write(args.output, output, format="extxyz", write_results=False)
    else:
        write_arc(args.output, frames, results, force_path)
    rows = [dict(frame=i, energy=r.energy, fmax=r.fmax, steps=r.steps,
                 active_indices=r.active_indices.tolist(),
                 evaluations=r.evaluations, converged=r.converged) for i, r in enumerate(results)]
    with report.open("x") as file:
        json.dump(dict(options=vars(args), runs=engine.last_optimization, frames=rows),
                  file, default=str, indent=2, allow_nan=False)
    count = sum(r.converged for r in results)
    print(f"{count}/{len(results)} converged. Wrote {args.output} and {report}")
    return 0 if count == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
