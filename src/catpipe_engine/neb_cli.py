"""Native fixed-cell CUDA CI-NEB on a multi-frame path."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import cli_engine, add_backend_args
from .adaptive import add_adaptive_args
from .freq_cli import save_result


def main():
    from ase.io import read, write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("path", type=Path, help="two endpoints or a full band in order")
    parser.add_argument("output", type=Path)
    parser.add_argument("--format")
    add_backend_args(parser)
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--n-images", type=int, help="internal images for two endpoints only")
    parser.add_argument("--no-mic", action="store_true")
    parser.add_argument("--no-climb", action="store_true")
    parser.add_argument("--verify", action="store_true", help="check converged climbing image")
    parser.add_argument("--delta", type=float, default=.01)
    parser.add_argument("--imaginary-threshold", type=float, default=0.)
    parser.add_argument("--batch-size", type=lambda v: v if v=="auto" else int(v), default="auto")
    parser.add_argument("--optimizer", choices=("fire","quickmin","sd","damped"), default="damped")
    parser.add_argument("--interpolation", choices=("linear","auto","idpp"), default="linear")
    mapping = parser.add_mutually_exclusive_group()
    mapping.add_argument("--mapping", choices=("identity","validate","hungarian"), default="identity")
    mapping.add_argument("--atom-map", type=int, nargs="+", help="final indices in initial order")
    parser.add_argument("--protected-indices", type=int, nargs="+", default=[])
    controls = dict(max_images=15,spacing=.55,idpp_steps=300, idpp_fmax=.05, idpp_spring=1., min_distance=.6,
                    steps=600, fmax=.03, spring=5., climb_after=20, check_interval=4,
                    neighbor_capacity=64, dt=.1, dtmax=.12, maxstep=.1, damping=.3)
    for name, default in controls.items():
        parser.add_argument("--"+name.replace("_","-"), type=type(default), default=default)
    adaptive = add_adaptive_args(parser,False)
    add_constraint_args(parser)
    args = parser.parse_args()
    folder = args.output
    if folder.exists():
        parser.error("Output directory already exists")
    if args.verify and args.no_climb:
        parser.error("--verify requires climbing")
    fmt = args.format or ("dmol-arc" if args.path.suffix.lower()==".arc" else None)
    images = read(args.path, index=":", format=fmt)
    if len(images)<2:
        parser.error("Expected at least two frames")
    engine = cli_engine(args, parser, search=True)
    start = perf_counter()
    r = engine.neb(*(images if len(images)==2 else [images]), n_images=args.n_images,
                   mic=not args.no_mic, climb=not args.no_climb, **constraint_args(args), batch_size=args.batch_size,
                   interpolation=args.interpolation, mapping=args.atom_map or args.mapping,
                   protected_indices=args.protected_indices, optimizer=args.optimizer, **{k:getattr(args,k) for k in [*controls,*adaptive]})
    info = dict(options=vars(args), seconds=perf_counter()-start, native=engine.last_neb,
                preparation=r.preparation.report,insertions=r.insertions,profile=r.profile,
                total_steps=r.total_steps,segments=[],
                steps=r.steps, fmax=r.fmax, status=r.status, converged=r.converged,
                peak_index=r.peak_index, climbing_index=r.climbing_index,
                barrier_eV=r.barrier, reverse_barrier_eV=r.reverse_barrier,
                energies_eV=r.energies.tolist(), active_indices=r.active_indices.tolist())
    folder.mkdir(parents=True)
    write(folder/"initial_band.extxyz", r.preparation.images, write_results=False)
    write(folder/"band.extxyz", r.images, write_results=False)
    np.savez(folder/"band.npz", energies=r.energies, forces=r.forces, neb_forces=r.neb_forces,
             tangents=r.tangents, positions=np.stack([a.positions for a in r.images]))
    (folder/"history.json").write_text(json.dumps(r.history, indent=2))
    for i,part in enumerate(r.segments):
        sub = folder/f"segment_{i:02d}"
        sub.mkdir()
        write(sub/"band.extxyz",part.images,write_results=False)
        (sub/"history.json").write_text(json.dumps(part.history,indent=2))
        entry = dict(index=i,status=part.status,steps=part.steps,profile=part.profile,
                     insertions=part.insertions,energies_eV=part.energies.tolist(),
                     barrier_eV=part.barrier,reverse_barrier_eV=part.reverse_barrier,
                     fmax=part.fmax,climbing_index=part.climbing_index)
        if part.mode is not None:
            center = part.images[part.climbing_index]
            write(sub/"climbing.extxyz",center,write_results=False)
            np.savetxt(sub/"MODECAR",part.mode)
            if args.verify and part.converged:
                vib = engine.frequency(center,batch_size=args.batch_size,displacement=args.delta,
                                       imaginary_threshold=args.imaginary_threshold)
                entry["imaginary_cm1"] = save_result(vib,sub/"frequency")["imaginary_cm1"]
                entry["first_order"] = len(entry["imaginary_cm1"])==1
        info["segments"].append(entry)
    if r.mode is not None and not r.segments:
        image = r.images[r.climbing_index]
        write(folder/"climbing.extxyz", image, write_results=False)
        np.savetxt(folder/"MODECAR", r.mode)
        if args.verify and r.converged:
            vib = engine.frequency(image, batch_size=args.batch_size, displacement=args.delta,
                                   imaginary_threshold=args.imaginary_threshold)
            check = save_result(vib, folder/"frequency")
            info.update(imaginary_cm1=check["imaginary_cm1"],
                        first_order=len(check["imaginary_cm1"]) == 1)
    (folder/"summary.json").write_text(json.dumps(info, default=str, indent=2, allow_nan=False))
    if r.preparation.report.get("converged") is False:
        print("IDPP reached its step limit. NEB used the last collision-checked band.")
    print(r.status, r.steps, "steps, fmax", r.fmax, "climbing index", r.climbing_index)
    if args.split_peaks and r.profile["valleys"]:
        if not r.segments or any(x["status"]!="converged" or x.get("first_order") is False
                                 or x["profile"]["valleys"] for x in info["segments"]):
            raise SystemExit(1)
        return
    if not r.converged or info.get("first_order") is False:
        raise SystemExit(1)
    print("Forward / reverse barrier (eV)", r.barrier, r.reverse_barrier)


if __name__ == "__main__":
    main()
