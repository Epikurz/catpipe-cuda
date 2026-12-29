"""Non-interactive ADS maintenance and project distribution."""
import argparse
import json
from pathlib import Path


def commands(sub):
    parallel = sub.add_parser("parallel", help="prepare multi-GPU project shards and run_all.sh")
    parallel.add_argument("-c", "--config", type=Path, default=Path("catpipe.toml"))
    parallel.add_argument("--devices", required=True, help="e.g. 0,1,2,3")
    parallel.add_argument("-o", "--output", required=True, type=Path)
    ads = sub.add_parser("ads", help="audit or import adsorbates")
    actions = ads.add_subparsers(dest="action", required=True)
    actions.add_parser("audit")
    for action in ("preview", "add"):
        p = actions.add_parser(action)
        p.add_argument("file")
        p.add_argument("--name", required=True)
        p.add_argument("--composition", required=True, help='e.g. "C 1 O 1 H 1"')
        p.add_argument("--frame", type=int, default=1)
        if action == "add":
            p.add_argument("--token", required=True, help="token printed by ads preview")
            p.add_argument("--candidate", type=int, required=True)
            p.add_argument("--mode", choices=("new","append","replace"), required=True)
            p.add_argument("--confirm", action="store_true", required=True)
            p.add_argument("--relax-model", help="trusted PTH for optional pre-import verification")
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--d3", action=argparse.BooleanOptionalAction, default=True)
            p.add_argument("--fraction", type=float, default=.3)
            p.add_argument("--steps", type=int, default=300)
            p.add_argument("--fmax", type=float, default=.05)


def dispatch(args):
    if args.command == "parallel":
        from . import menu, tool_menu
        jobs = tool_menu.distribute(menu.Draft.open(args.config), tool_menu.devices(args.devices),
                                    args.output.expanduser().absolute())
        print(json.dumps(jobs, ensure_ascii=False))
        return
    from . import adsorbates, sketch
    req = vars(args)
    if args.action == "audit":
        result = adsorbates.audit()
    elif args.action == "preview":
        result = adsorbates.preview(req)
    elif not args.relax_model:
        result = adsorbates.save(req)
    else:
        preview = adsorbates.preview(req)
        if args.token != preview["token"] or not 1 <= args.candidate <= len(preview["hits"]):
            raise ValueError("输入、物种库或候选编号已变化，请重新预览")
        hit = preview["hits"][args.candidate-1]
        verified = sketch.optimize(dict(req, frame=sketch.load(req), model=args.relax_model,
                                        selected=[i-1 for i in hit["indices"]]))
        if not verified["accepted"]:
            raise ValueError("优化未收敛或成键变化，未写入")
        updated = adsorbates.inspect(req, verified)[0]
        if updated["revision"] != preview["revision"] or adsorbates.preview(req)["token"] != args.token:
            raise ValueError("输入或物种库变化，请重新预览")
        result = adsorbates.save(dict(req, candidate=1, token=updated["token"]), verified)
        result.update(energy=verified["energy"], fmax=verified["fmax"], d3=args.d3)
    print(json.dumps(result, ensure_ascii=False, indent=2))
