"""Follow a TS mode to two relaxed endpoints on one GPU."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import cli_engine, add_backend_args
from .dimer import _result_structure
from .freq_cli import save_result


def main():
    from ase.io import read, write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("ts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--references", type=Path, help="two frames in IS, FS order")
    parser.add_argument("--mode", type=Path, help="MODECAR, skips frequency calculation")
    add_backend_args(parser)
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--match-indices", type=int, nargs="+")
    controls = dict(displacement=.15, tolerance=.2, min_drop=0., ts_fmax=.05, fmax=.02,
                    steps=600, maxstep=.15, batch_size=2, delta=.01, imaginary_threshold=10.)
    for key, default in controls.items():
        parser.add_argument("--"+key.replace("_","-"), type=type(default), default=default)
    parser.add_argument("--nfree", type=int, choices=[2,4], default=2)
    add_constraint_args(parser)
    args = parser.parse_args()
    folder = args.output
    if folder.exists():
        parser.error("Output directory already exists")

    def load(path):
        return read(path, index=":", format="dmol-arc" if path.suffix.lower()==".arc" else None)

    frames = load(args.ts)
    refs = load(args.references) if args.references else [None, None]
    if len(frames) != 1 or len(refs) != 2:
        parser.error("Expected one TS and, if supplied, exactly two reference frames")
    ts = frames[0]
    engine = cli_engine(args, parser, search=True)
    start = perf_counter()
    r = engine.connectivity(ts, args.mode, initial=refs[0], final=refs[1], nfree=args.nfree,
                            **constraint_args(args),
                            match_indices=args.match_indices, **{k:getattr(args,k) for k in controls})
    info = dict(options=vars(args), seconds=perf_counter()-start, status=r.status,
                connected=r.connected, ts_energy_eV=r.energy, ts_fmax=r.fmax,
                active_indices=r.active_indices.tolist(), match_indices=r.match_indices.tolist(),
                distances=r.distances, barrier_eV=r.barrier, reverse_barrier_eV=r.reverse_barrier,
                frequency_checked=r.frequency is not None)
    folder.mkdir(parents=True)
    if r.frequency is not None:
        report = save_result(r.frequency, folder/"frequency", export=r.mode is not None)
        info["imaginary_cm1"] = report["imaginary_cm1"]
    if r.mode is not None:
        np.savetxt(folder/"MODECAR", r.mode)
        for label, side in (("plus", r.plus), ("minus", r.minus)):
            opt = side.relaxation
            info[label] = dict(energy_eV=opt.energy, drop_eV=side.drop, fmax=opt.fmax,
                               steps=opt.steps, evaluations=opt.evaluations, converged=opt.converged)
            write(folder/(label+".extxyz"), side.structure, write_results=False)
        if r.connected:
            info["initial_sign"] = r.initial.sign
            mask = ~np.isin(np.arange(len(ts)), r.active_indices)
            center = _result_structure(ts, ts.positions, mask)
            write(folder/"IS_TS_FS.extxyz", [r.initial.structure, center, r.final.structure],
                  write_results=False)
    (folder/"summary.json").write_text(json.dumps(info, default=str, indent=2, allow_nan=False))
    print(r.status, "TS energy (eV)", r.energy)
    if r.connected:
        print("Forward / reverse barrier (eV)", r.barrier, r.reverse_barrier)
    elif r.status != "distinct":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
