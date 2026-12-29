"""Search one mapped CatPipe DESW pair. Uses the local reaction classifiers."""
import argparse
import json
from pathlib import Path

from .constraints import add_constraint_args, constraint_args
from .backends import cli_engine, add_backend_args
from .adaptive import add_adaptive_args
from .freq_cli import save_result
from .ts_rules import write_arc


def save_auto_ts(r,folder,*,categories=True):
    from ase.io import write
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    if categories and r.report.get("reaction",{}).get("type") in ("dissociate", "transfer", "diffuse"):
        from .verification import archive_hit, write_indexes
        records = [archive_hit(folder,f"segment_{i:02d}",s,dict(
                       segment=i if r.segments else None, complete_path=r.good,
                       frequency_scope="full" if s.full is not None else "local"))
                   for i,s in enumerate(r.segments or [r])
                   if s.good and s.report["reaction"]["type"]==r.report["reaction"]["type"]]
        r.report["counts"] = write_indexes(folder,records)
    (folder/"summary.json").write_text(json.dumps(r.report,indent=2,allow_nan=False)+"\n")
    for i,part in enumerate(r.segments):
        save_auto_ts(part,folder/f"segment_{i:02d}",categories=False)
    if r.neb is not None:
        write(folder/"initial_band.extxyz",r.neb.preparation.images,write_results=False)
        write(folder/"band.extxyz",r.neb.images,write_results=False)
        (folder/"history.json").write_text(json.dumps(r.neb.history,indent=2))
        write_arc(folder/"uncm.arc",[(r.neb.images[k],r.neb.energies[k]) for k in (0,-1)])
    for name in ("pre","final","full"):
        v = getattr(r,name)
        if v is not None:
            save_result(v,folder/name)
    if r.dimer_seed is not None:
        import numpy as np
        structure, mode, energy = r.dimer_seed
        write_arc(folder/"dimer_start.arc", [(structure,energy)])
        np.savetxt(folder/"MODECAR.initial", mode, fmt="%20.12E")
    if r.dimer is not None:
        write(folder/"candidate.extxyz",r.dimer.structure,write_results=False)
        write_arc(folder/("TSstr.arc" if r.good else "candidate.arc"),[(r.dimer.structure,r.dimer.energy)])
        if r.final is not None:
            (folder/"vector.out").write_bytes((folder/"final"/"vector.out").read_bytes())
    c = r.connectivity
    if c is not None and c.plus is not None:
        write(folder/"downhill.extxyz",[c.plus.structure,c.minus.structure],write_results=False)


def main():
    from ase.io import read
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("pair",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--config",required=True,type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dissociate",nargs=3,metavar=("IS","FS1","FS2"))
    group.add_argument("--diffuse",metavar="SPECIES")
    group.add_argument("--reaction",type=Path,help="one reaction JSON including type and group indices")
    parser.add_argument("--segment-reactions",type=Path,help="ordered JSON list of per-segment reactions")
    add_backend_args(parser)
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--d3",action="store_true")
    parser.add_argument("--dimer-profile",choices=("classic","fast"),default="classic")
    parser.add_argument("--strategy",choices=("screen","tangent","rescue"),default="screen")
    parser.add_argument("--interpolation",choices=("linear","idpp","auto"),default="idpp")
    parser.add_argument("--batch-size",type=lambda x: x if x=="auto" else int(x),default="auto")
    parser.add_argument("--n-images",type=int)
    parser.add_argument("--retry", choices=("off","auto","images","tangent"), default="off")
    parser.add_argument("--mass-weighted-screen", action=argparse.BooleanOptionalAction,
                        help="Use mass-weighted C-C/C-O screening (default with verification)")
    parser.add_argument("--no-verify",action="store_true",help="skip chemical downhill verification")
    parser.add_argument("--connect",action="store_true")
    parser.add_argument("--local-only",action="store_true")
    parser.add_argument("--full-batch-size", type=int, help="batch for final full frequency check")
    defaults = dict(bond_handoff_fmax=0.,retry_images=5,retry_steps=45,retry_max_shift=1.2,spacing=.55,min_images=3,max_images=9,min_distance=.6,
                    endpoint_steps=400,endpoint_fmax=.02,neb_steps=60,neb_fmax=.05,
                    climb_after=20,handoff_fmax=.4,dimer_steps=150,dimer_fmax=.01,
                    delta=.003,imaginary_threshold=10.,tolerance=.2)
    for key,value in defaults.items():
        parser.add_argument("--"+key.replace("_","-"),type=type(value),default=value)
    adaptive = add_adaptive_args(parser,True)
    add_constraint_args(parser)
    args = parser.parse_args()
    if args.no_verify and args.mass_weighted_screen:
        parser.error("--mass-weighted-screen requires downhill verification")
    if args.mass_weighted_screen is None:
        args.mass_weighted_screen = not args.no_verify
    if args.output.exists():
        parser.error("Output directory already exists")
    if args.dissociate:
        a,b,c = args.dissociate
        reaction = dict(type="dissociate",is_name=a,fs_name1=b,fs_name2=c)
    elif args.diffuse:
        reaction = dict(type="diffuse",is_name=args.diffuse)
    else:
        reaction = json.loads(args.reaction.read_text())
    ends = read(args.pair,index=":",format="dmol-arc")
    if len(ends)!=2:
        parser.error("Expected two mapped frames in uncm.arc")
    if (reaction.get("type") in ("transfer","dissociate") and reaction.get("fixed_indices")
            and not args.fixed_indices and args.active_indices is None and args.fix_below is None):
        args.fixed_indices = reaction["fixed_indices"]
    engine = cli_engine(args, parser, search=True)
    r = engine.auto_ts(*ends,config=args.config,reaction=reaction,site_root=args.pair.parent,
                       segment_reactions=(json.loads(args.segment_reactions.read_text())
                                          if args.segment_reactions else None),
                       dimer_profile=args.dimer_profile, mass_weighted_screen=args.mass_weighted_screen,
                       full_batch_size="auto" if args.full_batch_size is None else args.full_batch_size,
                       batch_size=args.batch_size,n_images=args.n_images,interpolation=args.interpolation,strategy=args.strategy,retry=args.retry,
                       connect=args.connect,verify=not args.no_verify,full_check=not args.local_only,
                       **constraint_args(args),**{k:getattr(args,k) for k in [*defaults,*adaptive]})
    r.report["options"] = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    save_auto_ts(r,args.output)
    print(r.status,"CatPipe GOOD",r.report["catpipe_good"],"seconds",r.report["total_s"])
    if not r.good:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
