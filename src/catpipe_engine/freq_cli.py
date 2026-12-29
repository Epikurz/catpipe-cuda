"""Fixed-cell finite differences and VTST Dimer directions."""
import argparse
import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import add_backend_args, cli_engine


def save_result(result, folder, *, mode_index=None, mode_kind="vibration", sign=1,
                export=True, metadata=None):
    """Write all eigenpairs, signed wavenumbers and an optional Cartesian direction."""
    chosen = mode_index
    if export and chosen is None and result.imaginary_indices.size:
        chosen = 0
    if not export:
        chosen = None
    if chosen is not None:
        result.mode(chosen, kind=mode_kind, sign=sign)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder/"vibrations.npz", **vars(result))
    with (folder/"frequencies.csv").open("w") as table, (folder/"vector.out").open("w") as vector:
        table.write("index,eigenvalue_eV_A2_amu,frequency_cm-1,imaginary\n")
        for i, (value, nu) in enumerate(zip(result.eigenvalues, result.frequencies_cm1)):
            table.write(f"{i},{value:.16g},{nu:.12g},{int(nu < -result.imaginary_threshold)}\n")
            vector.write(f" ******mode {i+1:11d} ******\n{nu:22.12f}      cm**-1\n")
            np.savetxt(vector, result.mode(i), fmt="%20.12E")
            vector.write("\n")
    if chosen is not None:
        result.write_modecar(folder/"MODECAR", chosen, kind=mode_kind, sign=sign)
    info = dict(metadata or {})
    info.update(batch_size=result.batch_size, n_atoms=len(result.numbers), active_indices=result.active_indices.tolist(),
                dofs=result.dofs.tolist(), displacement_A=result.displacements.tolist(),
                nfree=result.nfree, force_evaluations=result.evaluations,
                max_asymmetry_eV_A2=result.asymmetry,
                imaginary_threshold_cm1=result.imaginary_threshold,
                imaginary_indices=result.imaginary_indices.tolist(),
                imaginary_cm1=result.frequencies_cm1[result.imaginary_indices].tolist(),
                modecar=None if chosen is None else dict(kind=mode_kind, index=chosen, sign=sign))
    (folder/"summary.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_backend_args(parser)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    parser.add_argument("--format", help="ASE input format, default autodetect (ARC: dmol-arc)")
    parser.add_argument("--index", type=int, default=0, help="zero-based frame index")
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=lambda x: x if x == "auto" else int(x),
                        default=8, metavar="N|auto")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--skin", type=float, default=.3)
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--masses", type=Path, help="plain text atomic masses in amu, one per atom")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--delta", "--displacement", type=float, default=.01, help="Angstrom")
    group.add_argument("--displacecar", type=Path, help="VTST Cartesian N x 3 step sizes, zero freezes a DOF")
    parser.add_argument("--nfree", type=int, choices=(2, 4), default=2)
    parser.add_argument("--imaginary-threshold", type=float, default=0., help="absolute threshold in cm^-1")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--mode-index", type=int, help="zero-based, default lowest significant imaginary mode")
    choice.add_argument("--no-modecar", action="store_true")
    parser.add_argument("--mode-kind", choices=("vibration", "hessian"), default="vibration")
    parser.add_argument("--sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--poscar", action="store_true", help="also write POSCAR in matching atom order")
    add_constraint_args(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    try:
        from ase.io import read, write
        from ase.constraints import FixAtoms
    except ImportError:
        parser.error("Install catpipe-cuda[arc] for structure I/O")
    fmt = args.format
    if not fmt and args.input.suffix.lower() in (".arc", ".dmol-arc"):
        fmt = "dmol-arc"
    a = read(args.input, index=args.index, format=fmt)
    delta = np.loadtxt(args.displacecar, ndmin=2) if args.displacecar else args.delta
    masses = np.loadtxt(args.masses, ndmin=1) if args.masses else None
    engine = cli_engine(args, parser)
    start = perf_counter()
    r = engine.frequency(a, batch_size=args.batch_size, **constraint_args(args),
                         displacement=delta, nfree=args.nfree, masses=masses,
                         imaginary_threshold=args.imaginary_threshold)
    elapsed = perf_counter() - start
    if args.poscar:
        mask = np.bincount(r.dofs//3, minlength=len(a))
        if not a.pbc.all() or np.any((mask != 0) & (mask != 3)):
            parser.error("--poscar requires full PBC and whole-atom constraints")
        a.set_constraint(FixAtoms(mask=mask == 0))
    info = save_result(r, args.output, mode_index=args.mode_index, mode_kind=args.mode_kind,
                       sign=args.sign, export=not args.no_modecar,
                       metadata=dict(backend=engine.backend, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                                     options={k: str(v) if isinstance(v, Path) else v
                                              for k, v in vars(args).items()}, frequency_s=elapsed))
    if args.poscar:
        write(args.output/"POSCAR", a, format="vasp", sort=False, direct=True)
    print(f"Batch size {r.batch_size}, {len(r.dofs)} modes, {r.evaluations} force evaluations in {elapsed:.3f} s")
    print("Imaginary modes (cm^-1)", info["imaginary_cm1"])
    if len(info["imaginary_indices"]) > 1:
        print("Multiple imaginary modes. Inspect the directions before using Dimer.")
    print("MODECAR", info["modecar"] or "not written")


if __name__ == "__main__":
    main()
