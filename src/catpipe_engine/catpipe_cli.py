"""Enumerate adsorbates or read a candidate ARC, optimize and select in memory."""
import argparse
from pathlib import Path

from .constraints import add_constraint_args, constraint_args
from .backends import add_backend_args, cli_engine
from ._chem import ADS, GRAPH
from .ordering import ELEMENT_ORDER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_backend_args(parser)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path, help="candidate ARC, or slab POSCAR with --enumerate or --transfer")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--species", nargs="+")
    mode.add_argument("--dissociate",nargs=3,metavar=("IS","FS1","FS2"))
    mode.add_argument("--transfer", nargs=5, metavar=("A_IS","A_FS","B_IS","B_FS","X"))
    parser.add_argument("--pair-mode",choices=["equivalent","representatives"],default="equivalent",
                        help="compare equivalent geometries or only lowest-energy representatives")
    parser.add_argument("--save-pairs", action="store_true")
    parser.add_argument("--max-structures", type=int, default=50)
    parser.add_argument("--is-region",choices=["auto","full"],default="auto")
    parser.add_argument("--symprec",type=float,default=1e-3,help="surface translation tolerance in Angstrom")
    parser.add_argument("--height", type=float, default=1.8)
    parser.add_argument("--min-cores", type=float, default=2.5)
    parser.add_argument("--max-distance", type=float, default=3.5)
    parser.add_argument("--ads",default=ADS,type=Path,help="species template JSON")
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--exact-labels", dest="exact_labels", action="store_true", default=True,
                        help="match all product labels and multiplicities (default)")
    labels.add_argument("--loose-labels", dest="exact_labels", action="store_false",
                        help="allow additional labels and ignore multiplicity")
    parser.add_argument("--fs-dedup",choices=["rmsd","fingerprint"],default="rmsd")
    parser.add_argument("--fs-ene-diff",type=float,default=.05)
    parser.add_argument("--ads-rmsd",type=float,default=.15)
    parser.add_argument("--ads-max",type=float,default=.30)
    parser.add_argument("--slab-rmsd",type=float,default=.15)
    parser.add_argument("--max-is",type=int,default=20)
    parser.add_argument("--energy-window",type=float,default=1.)
    parser.add_argument("--graph", default=GRAPH, type=Path, help="CatPipe ads_graph.json")
    parser.add_argument("--enumerate", nargs="?", const=ADS, type=Path, metavar="ADS_JSON", help="generate candidates in memory")
    parser.add_argument("--prefix")
    parser.add_argument("--element-order", nargs="+", default=ELEMENT_ORDER, help="element priority, extras follow alphabetically")
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--geometry-device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    for key in ("save-initial","save-all","save-clean","forces"):
        parser.add_argument("--"+key, action="store_true")
    defaults = dict(batch_size=8,steps=200,fmax=.03,dist_dif=.2,ene_diff=.1,overlap_factor=.7)
    for key,value in defaults.items():
        parser.add_argument("--"+key.replace("_","-"),type=type(value),default=value)
    add_constraint_args(parser)
    args = parser.parse_args()
    if args.save_pairs and not (args.transfer or args.dissociate):
        parser.error("--save-pairs requires --transfer or --dissociate")
    if args.transfer:
        if args.enumerate or args.prefix or not args.exact_labels:
            parser.error("--transfer uses a slab, automatic endpoint names and strict labels")
        frames = args.input
    elif args.dissociate:
        if not args.ads or args.enumerate:
            parser.error("--dissociate requires --ads and an optimized IS ARC")
        frames = args.input
    elif args.enumerate:
        from ._chem.is_generator import ads_generator
        if len(args.species)!=1:
            parser.error("--enumerate requires one adsorbate")
        frames = ads_generator(str(args.input),args.species[0],str(args.enumerate),
                               str(args.output),geometry_device=args.geometry_device,overlap_factor=args.overlap_factor,
                               mask=args.is_region,symprec=args.symprec,fixed_indices=args.fixed_indices,
                               active_indices=args.active_indices).ads_stru
    else:
        from ase.io import read
        frames = read(args.input,":",format="dmol-arc")
    engine = cli_engine(args, parser)
    options = dict(exact_labels=args.exact_labels,geometry_device=args.geometry_device,element_order=args.element_order,graph=args.graph,prefix=args.prefix,forces=args.forces,save_all=args.save_all,
                   save_initial=args.save_initial,save_clean=args.save_clean,
                   **constraint_args(args),**{k:getattr(args,k) for k in defaults})
    if args.transfer:
        options.pop("prefix")
        t = args.transfer
        out = engine.transfer(frames,args.output,donor=t[:2],acceptor=t[2:4],element=t[4],
                              ads=args.ads,max_structures=args.max_structures,height=args.height,
                              min_cores=args.min_cores,max_distance=args.max_distance,
                              save_pairs=args.save_pairs,pair_mode=args.pair_mode,is_region=args.is_region,symprec=args.symprec,**options)
        print("surface repeats", out.region.repeats, "fractional basis", out.region.basis.tolist())
        for tag,r in zip(("IS","FS"),(out.initial,out.final)):
            print(tag,"input",len(r.frames),"converged",sum(x.converged for x in r.results),
                  "clean",len(r.indices["clean"]),"recog",len(r.indices["recog"]))
        print("mapped pairs",len(out.pairs))
        if not out.pairs:
            raise SystemExit(2)
        return
    if args.dissociate:
        result = engine.dissociate(frames,args.output,reactant=args.dissociate[0],
                                   products=args.dissociate[1:],ads=args.ads,max_is=args.max_is,
                                   fs_dedup=args.fs_dedup,fs_ene_diff=args.fs_ene_diff,
                                   ads_rmsd=args.ads_rmsd,ads_max=args.ads_max,slab_rmsd=args.slab_rmsd,
                                   energy_window=args.energy_window,save_pairs=args.save_pairs,
                                   pair_mode=args.pair_mode,**options)
        print("mapped pairs",len(result.pairs))
        for row in result.counts:
            print("IS",row)
    else:
        result = engine.optimize_catpipe(frames,args.output,species=args.species,**options)
    print("input",len(result.frames),"converged",sum(r.converged for r in result.results),
          "clean",len(result.indices["clean"]),"recog",len(result.indices["recog"]))
    if not result.indices["recog"] or (args.save_pairs and not result.pairs):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
