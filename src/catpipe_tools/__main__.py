"""Offline CatPipe CUDA network tools."""
import argparse
import json
from pathlib import Path

from . import library
from catpipe_engine.transfer_groups import GROUPS
from .plans import SECTIONS, enumerate_plan, split, write_json
from .reactions import load_ads_graph


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_route(value):
    sides = [part.split("+") for part in value.replace(" ", "").split("=")]
    if len(sides)!=2 or not all(all(side) for side in sides):
        raise argparse.ArgumentTypeError("Use CO+CO=CO2+C")
    return sides


def default_queries():
    return [parse_route(s) for s in (
                "CO=C+O","CO+CO=CO2+C","O+H+H=H2O","OH+OH=H2O+O",
                "CO+H+H+H+H=CH4","CO+H+H+H+H+H+H=CH4+H2O")]


def split_files(plan, out, parts):
    shards = split(load_ads_graph(plan), parts)
    out.mkdir(parents=True)
    for i, shard in enumerate(shards, 1):
        write_json(out/f"reactions_{i:03d}.json", shard)
    return dict(files=len(shards), loads=[sum(len(s.get(k, [])) for k in SECTIONS) for s in shards])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cc-tools", description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    sp = commands.add_parser("split",help="Balance tasks with distinct IS in every file")
    sp.add_argument("plan",type=Path)
    sp.add_argument("-n","--parts",type=positive,default=1,help="minimum number of output files")
    gen = commands.add_parser("generate",help="Enumerate reactions from the ads and ads_graph libraries")
    gen.add_argument("--ads",type=Path,default=library.active/"ads.json")
    gen.add_argument("--ads-graph",type=Path,default=library.active/"ads_graph.json")
    gen.add_argument("--species",nargs="+")
    gen.add_argument("--types",nargs="+",choices=SECTIONS[:3],default=["dissociate","transfer","diffuse"])
    gen.add_argument("--elements",nargs="+",choices=list(GROUPS),default=["H","O"])
    gen.add_argument("--both-directions",action="store_true")
    gen.add_argument("--include-mappings",action="store_true")
    gen.add_argument("--template",type=Path,help="inherit non-reaction settings")
    one = commands.add_parser("oneclick",help="Analyze CC snapshots, including disjoint shards")
    one.add_argument("roots",nargs="+",type=Path)
    one.add_argument("--quality",choices=("verified","good","strict_verified"),default="verified")
    one.add_argument("--route",action="append",type=parse_route,help="repeatable, e.g. CO+CO=CO2+C")
    one.add_argument("--depth",type=positive,default=8)
    one.add_argument("--max-states",type=positive,default=5000)
    one.add_argument("--no-db",action="store_true")
    for cmd in [sp, gen, one]:
        cmd.add_argument("-o","--output",type=Path,required=True)
    args = parser.parse_args(argv)
    out = args.output
    try:
        if args.command == "generate":
            plan, missing = enumerate_plan(args.ads, args.ads_graph, args.species, args.types,
                                          args.elements, args.include_mappings,
                                          load_ads_graph(args.template) if args.template else None,
                                          args.both_directions)
            if not any(plan.get(key) for key in SECTIONS):
                raise ValueError("No reaction candidates for selected species and types")
            write_json(out,plan)
            info = dict(counts={k:len(plan[k]) for k in SECTIONS if k in plan}, missing_graph=missing)
        elif args.command == "split":
            info = split_files(args.plan, out, args.parts)
        else:
            from .analysis import oneclick
            queries = args.route or default_queries()
            info = oneclick(args.roots,out,args.quality,queries,args.depth,args.max_states,not args.no_db)
        print(json.dumps(info,indent=2,ensure_ascii=False))
    except (OSError,ValueError,KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
