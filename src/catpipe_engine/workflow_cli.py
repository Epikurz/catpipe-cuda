"""Search a single ordinary dissociation from a slab POSCAR."""
import argparse
from pathlib import Path

from .constraints import add_constraint_args, constraint_args
from .backends import cli_engine, add_backend_args
from .workflow import _ts_window, ts_controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("slab", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dissociate", required=True, nargs=3, metavar=("IS","FS1","FS2"))
    add_backend_args(parser)
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=3)
    parser.add_argument("--min-pairs", type=int, default=1)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--verified-target", type=int, help="target distinct verified TS groups")
    targets.add_argument("--good-target", type=int, help="target distinct dissociation TS groups")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--fmax", type=float, default=.03)
    parser.add_argument("--is-region", choices=("auto","full"), default="auto")
    parser.add_argument("--save-pairs", action="store_true")
    parser.add_argument("--save-details", action="store_true")
    parser.add_argument("--fs-dedup", choices=("rmsd","fingerprint"), default="rmsd")
    parser.add_argument("--pair-mode", choices=("equivalent","representatives"), default="equivalent")
    parser.add_argument("--strategy", choices=("screen","rescue","tangent"), default="screen")
    parser.add_argument("--mass-weighted-screen", action=argparse.BooleanOptionalAction,
                        help="Use mass-weighted C-C/C-O screening (default with verification)")
    parser.add_argument("--no-verify",action="store_true",help="skip chemical downhill verification")
    parser.add_argument("--connect", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--local-only", dest="full_check", action="store_false", help="use reaction-local frequencies (default)")
    scope.add_argument("--full-check", action="store_true", help="also check all mobile atoms")
    parser.set_defaults(full_check=False)
    parser.add_argument("--ts-profile", choices=("default","co-screen","co-fast","adaptive"), default="default")
    parser.add_argument("--n-images", type=int)
    parser.add_argument("--unique-verified", action="store_true")
    parser.add_argument("--duplicate-max-shift", type=float, default=.03)
    parser.add_argument("--bond-handoff-fmax", type=float, default=0.)
    parser.add_argument("--full-batch-size", type=int)
    parser.add_argument("--retry", choices=("off","auto","images"))
    parser.add_argument("--retry-images", type=int, default=5)
    parser.add_argument("--retry-steps", type=int, default=45)
    parser.add_argument("--neb-parallel",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--neb-batch-size",type=int,help="maximum internal images per force call")
    parser.add_argument("--ts-window",type=int,help="batch up to this many guaranteed min-pairs")
    parser.add_argument("--ts-slots",type=int,default=3,help="parallel endpoint and Dimer slots")
    parser.add_argument("--neb-steps", type=int)
    parser.add_argument("--climb-after", type=int)
    parser.add_argument("--dimer-profile", choices=("classic","fast"))
    parser.add_argument("--dimer-steps", type=int)
    add_constraint_args(parser)
    args = parser.parse_args()
    if args.no_verify and args.mass_weighted_screen:
        parser.error("--mass-weighted-screen requires downhill verification")
    if args.mass_weighted_screen is None:
        args.mass_weighted_screen = not args.no_verify
    if args.output.exists():
        parser.error("Output directory already exists")
    if args.no_verify and args.verified_target is not None:
        parser.error("--verified-target requires downhill verification")
    if not 1 <= args.min_pairs <= args.max_pairs or any(
            n is not None and n < 1 for n in (args.good_target, args.verified_target)):
        parser.error("Require positive TS target and 1 <= min-pairs <= max-pairs")
    profile = ts_controls(args.ts_profile,None)
    if args.dimer_steps is None:
        args.dimer_steps = profile.get("dimer_steps",150)
    if args.neb_steps is None:
        args.neb_steps = profile.get("neb_steps",60)
    if args.climb_after is None:
        args.climb_after = profile.get("climb_after",20)
    args.ts_window = _ts_window(args.ts_profile, args.ts_window)
    if not (1<=args.ts_window<=2**20 and 1<=args.ts_slots<=2**20):
        parser.error("Invalid TS window or slot count")
    if not 0 <= args.climb_after <= args.neb_steps:
        parser.error("Require 0 <= climb_after <= neb_steps")
    engine = cli_engine(args, parser, search=True)
    run = engine.run_dissociation(args.slab, args.output, reactant=args.dissociate[0],
        products=args.dissociate[1:], max_pairs=args.max_pairs, steps=args.steps, fmax=args.fmax,
        min_pairs=args.min_pairs,good_target=args.good_target,verified_target=args.verified_target,ts_profile=args.ts_profile,
        ts_window=args.ts_window,ts_slots=args.ts_slots,
        is_region=args.is_region, save_pairs=args.save_pairs, save_details=args.save_details,
        fs_options=dict(fs_dedup=args.fs_dedup, pair_mode=args.pair_mode),
        ts_options=dict(**({"n_images":args.n_images} if args.n_images is not None else {}),
                        dimer_profile=args.dimer_profile or profile.get("dimer_profile","classic"),
                        mass_weighted_screen=args.mass_weighted_screen,
                        neb_parallel=args.neb_parallel,
                        batch_size="auto" if args.neb_batch_size is None else args.neb_batch_size,
                        unique_verified=args.unique_verified, duplicate_max_shift=args.duplicate_max_shift,
                        bond_handoff_fmax=args.bond_handoff_fmax,
                        full_batch_size="auto" if args.full_batch_size is None else args.full_batch_size,
                        retry=args.retry or profile.get("retry","off"), retry_images=args.retry_images,
                        retry_steps=args.retry_steps, strategy=args.strategy, connect=args.connect,verify=not args.no_verify, full_check=args.full_check,
                        neb_steps=args.neb_steps, climb_after=args.climb_after, dimer_steps=args.dimer_steps),
        **constraint_args(args))
    print(run.report["status"], "attempts", len(run.report["attempts"]), "seconds", run.report["total_s"])
    print("dissociation hits",run.report["counts"])
    if run.good:
        print(run.report["energies"])
    else:
        raise SystemExit(1 if run.report["attempts"] else 2)


if __name__ == "__main__":
    main()
