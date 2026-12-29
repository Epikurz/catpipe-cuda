"""Run replica-exchange umbrellas or well-tempered MetaD on a CUDA device."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import HPNN_BACKENDS, create_engine
from .free_energy import wham, joint_wham, metad_surface


def diagnostics(result, folder, bins=160):
    """Analyze in thermodynamic-state order, without discarding any replicas."""
    from .enhanced import save_monitors
    folder = Path(folder)
    save_monitors(result, folder)
    prod = result["records"][int(result["equil"])+1:]
    low, high = prod.min(axis=(0, 1)), prod.max(axis=(0, 1))
    summary = dict(native_seconds=float(result["native_s"]), samples_per_state=len(prod),
                   height_range_A=[low[0],high[0]], cn_range=[low[1],high[1]],
                   max_metal_rise_A=high[3], barrier_convergence_assessed=False)
    if "centers" in result:
        centers = result["centers"]
        z = prod[:,:,0].T
        args = centers, float(result["spring"]), float(result["temperature"]), bins
        solve = wham
        if "distance_centers" in result:
            solve = joint_wham
            d = result["distances"][int(result["equil"])+1:].T
            z = np.stack((z,d),axis=2)
            args = (np.column_stack((centers,result["distance_centers"])),
                    [result["spring"],result["distance_spring"]],float(result["temperature"]),bins)
        w = solve(z, *args)
        np.savez(folder/"wham.npz", **w)
        if "distance_centers" in result:
            i,j = np.nonzero(w["counts"])
            table = np.column_stack((w["z"][i],w["distance"][j],w["pmf"][i,j],w["counts"][i,j]))
            np.savetxt(folder/"profile.csv",table,delimiter=",",comments="",
                       header="height_A,distance_A,pmf_eV,count")
        else:
            np.savetxt(folder/"profile.csv", np.column_stack((w["grid"], w["pmf"], w["counts"])),
                       delimiter=",", header="height_A,pmf_eV,count", comments="")
        tried, accepted = result["exchange"]
        np.savetxt(folder/"exchange.csv",
                   np.column_stack((centers[:-1], centers[1:], tried, accepted, w["overlap"])),
                   delimiter=",", header="left_A,right_A,attempts,accepted,production_overlap", comments="")
        summary.update(wham_solved=w["solved"], wham_residual=w["residual"],
                       min_overlap=float(w["overlap"].min()),
                       zero_overlap_pairs=np.flatnonzero(w["overlap"]==0).tolist(),
                       zero_exchange_pairs=np.flatnonzero(accepted==0).tolist(),
                       acceptance=float(accepted.sum()/tried.sum()) if tried.sum() else None)
        if len(prod)>=4:
            halves = []
            for i, block in enumerate(np.array_split(z, 2, axis=1)):
                if not np.ptp(block):
                    halves.append(False)
                    continue
                h = solve(block,*args)
                np.savez(folder/f"wham_half_{i}.npz", **h)
                halves.append(h["solved"])
            summary["wham_halves_solved"] = halves
    else:
        h = result["hills"].reshape(-1, len(result["sigma"])+1)
        samples = prod[:,:,:2].reshape(-1,2)
        header = "height_A,CN,hill_eV"
        if "asymmetry" in result:
            delta2 = result["asymmetry"][int(result["equil"])+1:].ravel()
            samples = np.column_stack((samples,delta2))
            summary["delta_CN_squared_range"] = [float(delta2.min()),float(delta2.max())]
            header = "height_A,CN,delta_CN_squared,hill_eV"
        fe = metad_surface(h, result["sigma"], float(result["factor"]),
                           result["bounds"], samples)
        np.savez(folder/"fes.npz", **fe)
        np.savetxt(folder/"hills.csv", h, delimiter=",", comments="", header=header)
        summary.update(deposited_hills=len(h), visited_bins=int((fe["counts"]>0).sum()),
                       outside_walls=int(prod.shape[0]*prod.shape[1]-fe["counts"].sum()))
    (folder/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def save_result(result, folder, atoms, metadata, bins=160):
    from ase.io import write
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"settings.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
    np.savez(folder/"raw.npz", **result)
    summary = diagnostics(result, folder, bins)
    for j in range(result["frames"].shape[1]):
        with (folder/f"walker_{j}.extxyz").open("w") as handle:
            frame = atoms.copy()
            frame.info = {}
            for step, xyz in zip(result["frame_steps"], result["frames"][:,j], strict=True):
                frame.positions[:] = xyz
                state = int(np.flatnonzero(result["records"][step,:,6]==j)[0])
                z, cn, dist, rise, e, bias, _ = result["records"][step,state]
                frame.info.update(step=int(step), state=state, height_A=z, cn=cn,
                                  nearest_A=dist, rise_A=rise, energy_eV=e, bias_eV=bias)
                write(handle,frame,format="extxyz")
    return summary


def main():
    from ase.io import read
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("model", type=Path)
    common.add_argument("input", type=Path)
    common.add_argument("output", type=Path)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--calculator-backend", choices=HPNN_BACKENDS, default="hpnn")
    common.add_argument("--d3", action="store_true")
    common.add_argument("--format")
    common.add_argument("--index", type=int, default=0)
    common.add_argument("--initial", type=Path, help="npy initial positions [walkers,atoms,3]")
    common.add_argument("--anchor", type=int, nargs="+", required=True, help="zero-based anchor atoms")
    common.add_argument("--track-bond", type=int, nargs=2, action="append", dest="track_bonds",
                        help="record a distance each step without restraining it (repeatable)")
    for name in ("group", "reference", "metals"):
        common.add_argument("--"+name, type=int, nargs="+", required=True)
    for name, default in dict(dt=.5, temperature=300., friction=.02, inner=1.8, outer=3.).items():
        common.add_argument("--"+name, type=float, default=default)
    for name, default in dict(equil=1000, stride=50, seed=42).items():
        common.add_argument("--"+name, type=int, default=default)
    common.add_argument("--steps", required=True, type=int, help="production steps after equilibration")
    add_constraint_args(common)
    sub = parser.add_subparsers(dest="method", required=True)
    u = sub.add_parser("umbrella", parents=[common])
    u.add_argument("--range", type=float, nargs=2, required=True, metavar=("LOW","HIGH"))
    u.add_argument("--windows", type=int, required=True)
    u.add_argument("--spring", type=float, default=8., help="eV/Å²")
    u.add_argument("--distance-centers", type=float, nargs="+", help="One anchor separation per height window (Å)")
    u.add_argument("--distance-spring", type=float, help="Anchor separation spring (eV/Å², default 12)")
    u.add_argument("--swap", type=int, default=50, help="exchange interval, zero disables")
    u.add_argument("--bins", type=int, default=160)
    u.add_argument("--adaptive", action="store_true", help="refine weak regions automatically")
    u.add_argument("--resume", action="store_true", help="reuse completed adaptive batches")
    u.add_argument("--max-rise", type=float, default=1.5, help="stop for metal lift above this height (Å)")
    u.add_argument("--max-rounds", type=int, default=3, help="maximum extra sampling batches")
    u.add_argument("--max-added", type=int, default=33, help="total extra windows")
    u.add_argument("--min-overlap", type=float, default=.10)
    u.add_argument("--half-overlap", type=float, default=.05)
    u.add_argument("--drift-tol", type=float, default=.10, help="max split-profile difference (eV)")
    u.add_argument("--plateau-tol", type=float, default=.03, help="max tail variation (eV)")
    u.add_argument("--tail-width", type=float, default=.5, help="tail span (Å)")
    u.add_argument("--max-end", type=float, help="allow extending the far end up to this height (Å)")
    m = sub.add_parser("metad", parents=[common])
    m.add_argument("--walkers", type=int, default=4)
    m.add_argument("--bounds", type=float, nargs=2, required=True, help="height walls (Å)")
    m.add_argument("--asymmetry", action="store_true", help="Bias squared CN difference of two anchors")
    m.add_argument("--sigma", type=float, nargs="+", help="Widths for height, CN and optionally squared CN difference")
    m.add_argument("--wall", type=float, default=20.)
    m.add_argument("--pace", type=int, default=100)
    m.add_argument("--hill", type=float, default=.025)
    m.add_argument("--factor", type=float, default=10.)
    args = parser.parse_args()
    resume = vars(args).pop("resume", False)
    if resume and not args.adaptive:
        parser.error("--resume requires --adaptive")
    if args.output.exists() and not resume:
        parser.error("Use a new output directory")
    if args.method=="metad":
        if args.asymmetry and len(args.anchor)!=2:
            parser.error("--asymmetry needs two anchors")
        defaults = [.1,.1,.2] if args.asymmetry else [.1,.1]
        args.sigma = args.sigma or defaults
        if len(args.sigma)!=len(defaults):
            parser.error(f"--sigma needs {len(defaults)} widths")
    if len(args.anchor)==1:
        args.anchor = args.anchor[0]
    if args.track_bonds is None:
        del args.track_bonds
    calculator_backend = vars(args).pop("calculator_backend")
    opts = vars(args).copy()
    for key in ("model","input","output","format","index","device","d3","initial"):
        opts.pop(key)
    opts.update(constraint_args(args))
    bins = opts.pop("bins",160)
    adaptive = opts.pop("adaptive", False)
    if args.method=="umbrella":
        from .adaptive_umbrella import Refinement, adaptive_umbrella
        controls = Refinement(bins=bins, **{k:opts.pop(k) for k in (
            "max_rounds", "max_added", "min_overlap", "half_overlap", "max_rise",
            "drift_tol", "plateau_tol", "tail_width", "max_end")})
        if args.windows<2 or bins<2:
            parser.error("Need at least two windows and bins")
        if args.distance_centers is None:
            if args.distance_spring is not None:
                parser.error("--distance-spring requires --distance-centers")
            opts.pop("distance_centers")
            opts.pop("distance_spring")
        else:
            if (adaptive or not args.initial or np.size(args.anchor)!=2
                    or len(args.distance_centers)!=args.windows):
                parser.error("Joint umbrellas need two anchors, --initial, one distance per window and no --adaptive")
            if args.distance_spring is None:
                opts["distance_spring"] = 12.
        opts["centers"] = np.linspace(*opts.pop("range"), opts.pop("windows"))
    if args.initial:
        opts["initial"] = np.load(args.initial,allow_pickle=False)
    fmt = args.format or ("dmol-arc" if args.input.suffix.lower() in (".arc",".dmol-arc") else None)
    atoms = read(args.input,index=args.index,format=fmt)

    engine = create_engine(args.model, backend=calculator_backend, device=args.device, d3=args.d3)
    meta = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()}
    if calculator_backend == "hpnn2":
        meta["calculator_backend"] = calculator_backend
    meta["model_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    if adaptive:
        opts.pop("method")
        summary = adaptive_umbrella(engine, atoms, args.output, controls=controls, metadata=meta, resume=resume, **opts)
    else:
        result = engine.enhanced_sample(atoms,**opts)
        summary = save_result(result,args.output,atoms,meta,bins)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
