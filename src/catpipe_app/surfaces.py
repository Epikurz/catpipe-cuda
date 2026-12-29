"""Multi-surface input shared by the CLI, terminal menu and local workbench."""
import hashlib
import json
from pathlib import Path

from . import project

STAGES = ("preview", "prepare", "filter", "search", "analyze")
RULE = {"fix_mode": "percent", "fixbelow": .30}


def discover(directory):
    return [str(f.resolve()) for f in sorted(Path(directory).expanduser().iterdir())
            if f.is_file() and not f.name.startswith(".") and
            (f.suffix.lower() in (".vasp", ".arc", ".xyz", ".extxyz") or
             f.name.upper() in ("POSCAR", "CONTCAR"))]


def manifest(config, files, output, defaults, adsorption=None):
    rows = [dict(name=Path(f).stem, file=str(Path(f).expanduser().resolve())) for f in files]
    data = dict(project=str(Path(config).expanduser().resolve()),
                workpath=str(Path(output).expanduser().resolve()), defaults=defaults, surfaces=rows)
    if adsorption:
        data["adsorption_only"] = adsorption
    return data


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    if path.suffix.lower() != ".json":
        raise ValueError("Expected a .json manifest")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text+"\n")


def check_keys(data, keys):
    if not isinstance(data, dict) or set(data)-set(keys):
        raise ValueError(f"Expected fields {keys}")


def prepare(path, data=None, *, names=(), require_model=False):
    import numpy as np
    from catpipe_engine.surface import read_slab
    from catpipe_engine.surface_campaign import resolve_surface
    from catpipe_engine.campaign_state import digest

    path = Path(path).expanduser().resolve()
    if data is None:
        data = read(path)
    check_keys(data, ("project", "workpath", "defaults", "surfaces_dir", "surfaces", "adsorption_only"))
    cfg = project.resolve(path, data["project"])
    root = project.resolve(path, data.get("workpath", "surface-runs"))
    directory = project.resolve(path, data.get("surfaces_dir", "."))
    defaults = data.get("defaults", RULE)
    check_keys(defaults, RULE)
    only = data.get("adsorption_only")
    if only is not None and (not isinstance(only, list) or not only or
                             not all(isinstance(x, str) and x for x in only)):
        raise ValueError("adsorption_only must be a nonempty species list")
    if not isinstance(data["surfaces"], list) or not data["surfaces"]:
        raise ValueError("No surfaces selected")
    jobs, seen, selected = [], set(), set(names)
    base = None
    for row in data["surfaces"]:
        check_keys(row, ("name", "file", *RULE))
        f = (directory/Path(row["file"]).expanduser()).resolve()
        name = row.get("name", f.stem)
        if (not isinstance(name, str) or not name.strip() or name.startswith((".", "-")) or
                any(x in name for x in "/\\\r\n") or name.casefold() in seen or
                name.casefold() in ("campaign_status.json", "campaign_status.tmp", "adsorption.csv",
                                    "reactions.csv", "reactions.tmp", "adsorption.tmp")):
            raise ValueError(f"Invalid or duplicate surface name: {name}")
        seen.add(name.casefold())
        if selected and name not in selected:
            continue
        if base is None:
            base = project.load(cfg, require_model=require_model, campaign_slab=f, adsorption_only=only)
            atoms = base.atoms
        else:
            atoms = read_slab(f)
        if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
            raise ValueError(f"{name}: nonfinite surface")
        mode = row.get("fix_mode", defaults.get("fix_mode", "percent"))
        rule = dict(fix_mode=mode)
        if "fixbelow" in row:
            rule["fixbelow"] = row["fixbelow"]
        elif mode == defaults.get("fix_mode", "percent") and "fixbelow" in defaults:
            rule["fixbelow"] = defaults["fixbelow"]
        try:
            job = resolve_surface(name, f, atoms, base.plan, rule)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        job.preview["sha256"] = digest(f)
        jobs.append(job)
    missing = selected-{j.name for j in jobs}
    if missing:
        raise ValueError(f"Unknown surfaces: {sorted(missing)}")
    return base, root, jobs


def preview(path, data=None):
    base, root, jobs = prepare(path, data)
    report = dict(output=str(root), model=str(base.model), device=base.device,
                  species=base.species, reactions=len(base.tasks), d3=base.plan.get("with_D3", True), d3_backend=base.d3_backend, d3_damping=base.d3_damping,
                  rows=[j.preview for j in jobs])
    key = json.dumps([report, base.plan, base.batch_size], sort_keys=True)
    report["revision"] = hashlib.sha256(key.encode()).hexdigest()
    return report


def show(report):
    print(f"{report['output']}   {report['device']}   D3={report['d3']}   "
          f"物种 {', '.join(report['species'])}   反应 {report['reactions']}")
    for i, r in enumerate(report["rows"], 1):
        print(f"{i}. {r['name']}  {r['mode']} {r['value']}  自动 {r['auto']}  "
              f"固定 {r['fixed']}/{r['atoms']} ({r['fraction']:.1%})  可动 {r['active']}  "
              f"编号 {r['indices']}", "⚠ 同层截断" if r['split_layer'] else "")


def commands(sub):
    cmd = sub.add_parser("surfaces", help="batch surface campaign from a JSON manifest")
    cmd.add_argument("manifest", type=Path)
    cmd.add_argument("--stage", choices=STAGES, default="preview")
    cmd.add_argument("--surface", action="append", default=[])
    cmd.add_argument("--resume", action="store_true")


def dispatch(args):
    from catpipe_engine.surface_campaign import run_surfaces
    if args.stage == "preview" and not args.surface:
        return show(preview(args.manifest))
    p, root, jobs = prepare(args.manifest, names=args.surface,
                            require_model=args.stage not in ("preview", "analyze"))
    if args.stage == "preview":
        return show(dict(output=root, device=p.device, d3=p.plan.get("with_D3", True), d3_backend=p.d3_backend, d3_damping=p.d3_damping,
                         species=p.species, reactions=len(p.tasks), rows=[j.preview for j in jobs]))
    engine = None
    auto = p.batch_size == "auto" and p.backend in ("hpnn", "hpnn2")
    if args.stage != "analyze":
        engine = project.campaign_engine(p, args.stage)
    states = run_surfaces(engine, jobs, root, stage=args.stage, resume=args.resume, auto_batch=auto)
    if any(s["state"] != "done" for s in states):
        raise SystemExit(2)


def status(path):
    data = read(path)
    root = project.resolve(path, data.get("workpath", "surface-runs"))
    file = root/"campaign_status.json"
    return dict(output=str(root), states=read(file) if file.is_file() else {})


def interactive(draft, cli):
    from .menu import ask, choose, numbered

    def rule():
        mode = choose("固定方式，percent 为原子比例，relative 为距底高度，absolute 为 z 高度",
                      ("percent", "relative", "absolute", "off"), "percent")
        if mode == "off":
            return dict(fix_mode=mode)
        v = ask("比例 0–1" if mode == "percent" else "高度 Å", ".30" if mode == "percent" else "3")
        return dict(fix_mode=mode, fixbelow=float(v))

    action = numbered("多表面任务", ["新建清单", "打开清单并预览", "查看分面状态"])
    if not action:
        return
    path = Path(ask("表面清单 JSON", "surfaces.json")).expanduser().resolve()
    if action == 3:
        report = status(path)
        print(report["output"])
        for name, row in report["states"].items():
            print(name, row["state"], row["stage"], row.get("error", ""))
        return
    if action == 1:
        if draft and draft.changed:
            raise ValueError("请先保存或关闭未保存的项目")
        cfg = ask("公共项目 TOML", draft.source if draft and draft.source else "catpipe.toml")
        folder = ask("表面目录，扫描 VASP、POSCAR、ARC、周期 XYZ", "surfaces")
        files = discover(folder)
        if not files:
            raise ValueError("目录中没有可用表面文件")
        out = ask("多表面输出目录", path.parent/"surface-runs")
        species = ask("纯吸附物种用空格分隔，留空按项目反应表运行").split()
        data = manifest(cfg, files, out, rule(), species)
        while True:
            for i,row in enumerate(data["surfaces"], 1):
                print(i, row["name"], row.get("fix_mode", "全局"), row.get("fixbelow", ""))
            key = ask("指定单面规则输入序号，移除输入 -序号，回车预览")
            if not key:
                break
            idx = int(key)
            if not 1 <= abs(idx) <= len(data["surfaces"]):
                raise ValueError("编号超出范围")
            if idx < 0:
                data["surfaces"].pop(-idx-1)
            else:
                data["surfaces"][idx-1].update(rule())
        report = preview(path, data)
        show(report)
        if choose("保存新清单", ("y", "n"), "y") != "y":
            return
        save(path, data)
        print("已保存", path)
    else:
        report = preview(path)
        show(report)
    stage = numbered("多表面执行", ["表面及吸附", "反应筛选", "完整计算", "重新汇总"])
    if not stage:
        return
    selected = ask("只运行指定序号，空格分隔，留空全部")
    args = ["surfaces", str(path), "--stage", STAGES[stage]]
    for token in selected.split():
        i = int(token)
        if not 1 <= i <= len(report["rows"]):
            raise ValueError("编号超出范围")
        args.extend(["--surface", report["rows"][i-1]["name"]])
    if stage != 4 and choose("复用已有检查点并增补任务", ("y", "n"), "n") == "y":
        args.append("--resume")
    if choose("确认模型可信并执行", ("y", "n"), "n") == "y":
        cli(args)


def workbench(r):
    """Read, preview or save a new manifest. GPU jobs use the CLI subprocess."""
    from .workbench import path, fresh
    action = r["action"]
    if action == "surface-scan":
        return dict(files=discover(path(r["folder"])))
    target = path(r["manifest"])
    if action == "surface-status":
        return status(target)
    data = read(target) if action == "surface-open" else r["data"]
    report = preview(target, data)
    if action == "surface-save":
        save(fresh(r["manifest"]), data)
    rows = []
    for src, item in zip(data["surfaces"], report["rows"], strict=True):
        rows.append(dict(src, file=item["file"], name=item["name"]))
    normalized = dict(data, surfaces=rows, surfaces_dir=".",
                      project=str(project.resolve(target, data["project"])), workpath=report["output"])
    return dict(data=normalized, report=report, manifest=str(target))
