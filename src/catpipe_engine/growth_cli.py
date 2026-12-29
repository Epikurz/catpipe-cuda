"""Constrained adsorption/desorption scans and fixed-window thermodynamic integration."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import HPNN_BACKENDS, create_engine


def save_result(result, atoms, folder, metadata, bond=None):
    from ase.io import write
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder/"growth.npz", **vars(result))
    info = result.summary()
    info.update(metadata, fixed_indices=np.flatnonzero(result.fixed).tolist(),
                start_A=float(result.target[0]), converged_barrier_assessed=False)
    if bond is not None:
        from ase.geometry import find_mic
        v = result.frames[:,:,bond[0]]-result.frames[:,:,bond[1]]
        lengths = find_mic(v.reshape(-1,3), atoms.cell, atoms.pbc)[1]
        info["sampled_bond_range_A"] = [float(lengths.min()), float(lengths.max())]
    column = "TI_eV" if result.windows else (
        "integral_eV" if result.coordinate == "distance" else "work_eV")
    for i, frames in enumerate(result.frames):
        np.savetxt(folder/f"profile_{i}.csv",
                   np.column_stack((result.profile_q, result.profile_gradient[i], result.profile[i])),
                   delimiter=",", comments="", header="q_A,gradient_eV_A,"+column)
        np.savetxt(folder/f"steps_{i}.csv",
                   np.column_stack((result.target, result.error[i], result.energy[i], result.gradient[i])),
                   delimiter=",", comments="", header="target_A,error_A,energy_eV,gradient_eV_A")
        with (folder/f"trajectory_{i}.extxyz").open("w") as handle:
            frame = atoms.copy()
            frame.info = {}
            for j, x in zip(result.frame_steps, frames, strict=True):
                frame.positions[:] = x
                frame.info.update(step=int(j), q_A=float(result.target[j]),
                                  potential_eV=float(result.energy[i,j]))
                write(handle, frame, format="extxyz")
    (folder/"summary.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    return info


def main():
    from ase.io import read
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    parser.add_argument("--format")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calculator-backend", choices=HPNN_BACKENDS, default="hpnn")
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--bond", nargs=2, type=int, help="monitor two zero-based atoms")
    parser.add_argument("--backend", choices=["reference", "cuda"], default="cuda")
    parser.add_argument("--coordinate", choices=["height", "vertical", "distance"], default="height")
    parser.add_argument("--group", nargs="+", type=int, required=True, help="zero-based adsorbate atoms")
    parser.add_argument("--reference", nargs="+", type=int, required=True, help="zero-based surface atoms")
    parser.add_argument("--end", type=float, required=True, help="final coordinate (Å)")
    parser.add_argument("--steps", type=int, required=True, help="steps per ramp")
    parser.add_argument("--windows", type=int, default=0, help="0 = continuous, >=2 = window TI")
    parser.add_argument("--equil", type=int, default=200, help="equilibration steps per window")
    parser.add_argument("--samples", type=int, default=1000, help="production samples per window")
    parser.add_argument("--temperature", type=float, default=300., help="K")
    parser.add_argument("--dt", type=float, default=.5, help="fs")
    parser.add_argument("--friction", type=float, default=.02, help="1/fs")
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stride", type=int, default=50, help="trajectory output stride")
    add_constraint_args(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    fmt = args.format or ("dmol-arc" if args.input.suffix.lower() in (".arc", ".dmol-arc") else None)
    atoms = read(args.input, index=args.index, format=fmt)
    if args.bond is not None and (min(args.bond)<0 or max(args.bond)>=len(atoms)
                                  or args.bond[0]==args.bond[1]):
        parser.error("Invalid bond indices")

    calculator_backend = vars(args).pop("calculator_backend")
    engine = create_engine(args.model, backend=calculator_backend, device=args.device, d3=args.d3)
    opts = vars(args).copy()
    for key in ("model","input","output","format","index","device","d3","bond"):
        opts.pop(key)
    opts.update(constraint_args(args))
    start = perf_counter()
    result = engine.slow_growth(atoms, **opts)
    meta = dict(seconds=perf_counter()-start, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                arguments={k: str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()})
    meta["calculator_backend"] = calculator_backend
    info = save_result(result, atoms, args.output, meta, args.bond)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
