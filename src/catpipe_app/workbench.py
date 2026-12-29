"""Local workbench operations, backed by the same project and tools as the CLI."""
from contextlib import redirect_stdout
from pathlib import Path
import hashlib
import io
import signal
import json
import subprocess
import sys
import tempfile
import threading

from . import guide, menu, project, toolbox


def path(value):
    if not value.strip():
        raise ValueError("请填写文件或目录路径")
    return Path(value.strip()).expanduser().resolve()


def fresh(value):
    p = Path(value.strip()).expanduser()
    if p.is_symlink() or p.exists():
        raise FileExistsError("请使用新路径，原有文件和目录不会被覆盖")
    return path(value)


def metadata():
    fields = {}
    for section, settings in project.FIELDS.items():
        if section == "project":
            continue
        for key, rule in settings.items():
            if key not in ("structure", "model"):
                fields[section+"."+key] = rule.__name__ if isinstance(rule, type) else rule
    return dict(example_surface=str(project.DATA / "Fe_bcc_100_2x2.vasp"), toolbox=toolbox.describe(), labels=project.LABELS, fields=fields, lessons=guide.LESSONS, topics=guide.TOPICS, cwd=str(Path.cwd()),
                default_template=project.DEFAULT_TEMPLATE, templates=project.TEMPLATES, presets=project.PRESETS)


def browse(value):
    folder = path(value or ".")
    if folder.is_file():
        folder = folder.parent
    rows = [(p.name, p.is_dir()) for p in folder.iterdir()
            if not p.name.startswith(".") and (p.is_dir() or p.is_file())]
    return dict(folder=str(folder), parent=str(folder.parent),
                entries=sorted(rows, key=lambda x: (not x[1], x[0].lower())))


def draft(req):
    if req.get("config"):
        d = menu.Draft.open(path(req["config"]))
    else:
        template = req["template"]
        if template == "json":
            d = menu.Draft({}, menu.read_json(path(req["json"])))
        else:
            if template not in (*project.TEMPLATES, "blank"):
                raise ValueError("模板无效")
            data = project.tomllib.loads(project.TEMPLATE.format(
                model='"model.pth"', structure='"surface.vasp"', **project.PRESETS[req["preset"]]))
            raw = {} if template == "blank" else menu.read_json(project.DATA/(template+".json"))
            d = menu.Draft(data, raw)
    return d


def revision(d):
    data = json.dumps([d.data, d.base], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def describe(d):
    inherited = d.base.get("with_D3", not (d.model and d.model.suffix.lower() == ".tmace"))
    use_d3 = d.data.get("calculator", {}).get("dispersion", "d3" if inherited else "none") == "d3"
    return dict(data=d.data, inherited_d3=inherited, d3=use_d3, revision=revision(d), model=str(d.model or ""), slab=str(d.slab or ""),
                plan=str(project.resolve(d.source, d.data.get("project", {}).get("reactions", "reactions.json"))) if d.source else "",
                config=str(d.source or ""), output=str(menu.saved_output(d)) if d.source else "",
                reactions=sum(len(d.base.get(k, [])) for k in menu.KINDS))


def edit(req):
    d = draft(req)
    if req.get("snapshot") and req["snapshot"]["revision"] != revision(d):
        raise ValueError("TOML 或网络 JSON 已变更，请重新打开后核对参数")
    from . import catalog
    if req["action"] == "catalog-save":
        dest = fresh(req["destination"])
        catalog.save(dest, req["plan"])
        return dict(saved=str(dest))
    if req.get("selection") is not None:
        catalog.apply(d, req["selection"])
    if req["action"] == "catalog":
        return catalog.build(d, req.get("filename", ""), req.get("both", False))
    d.model = path(req["model"]) if req["model"] else None
    d.slab = path(req["slab"]) if req["slab"] else None
    if d.slab and not d.slab.is_file():
        raise FileNotFoundError(d.slab)
    for field, value in req["settings"].items():
        section, key = field.split(".")
        if section == "project" or key in ("model", "structure"):
            raise ValueError(field)
        rule = project.FIELDS[section][key]
        if value == "":
            d.data.get(section, {}).pop(key, None)
            continue
        d.data.setdefault(section, {})[key] = project.parse_field(key, value, rule)
    if all(k in d.data.get("search", {}) for k in ("good_target", "verified_target")):
        raise ValueError("Good 和 Verified 只能设置一个目标")
    if req["action"] == "slab":
        from catpipe_engine.campaign import controls
        from catpipe_engine.constraints import height_limit, selection
        from catpipe_engine.surface import read_slab
        if not d.slab:
            raise ValueError("请先选择表面结构文件")
        slab = read_slab(d.slab)
        opts = controls(project.merge(d.plan(), d.data))
        fixed, active = selection(slab, opts["fixed_indices"], opts["active_indices"],
                                  height_limit(opts["fix_below"], None, opts["fix_mode"]),
                                  allow_frozen=True)
        return dict(cell=slab.cell.tolist(), fixed=fixed.tolist(), active=len(active),
                    atoms=[[sym, *xyz] for sym, xyz in zip(slab.get_chemical_symbols(),
                                                           slab.positions.tolist())])
    incoming = menu.read_json(path(req["extra"])) if req.get("extra") else {}
    for line in req.get("lines", "").splitlines():
        if line.strip():
            kind, row = menu.reaction(line.strip())
            incoming.setdefault(kind, []).append(row)
    log = io.StringIO()
    result = {}
    with redirect_stdout(log):
        if incoming:
            added, skipped = d.append(incoming)
            print(f"新增 {added}，跳过重复 {skipped}")
        only = req.get("only", False)
        menu.preview(d, only, export=True)
        if req["action"] == "save":
            result["config"] = str(d.save(fresh(req["out"]), only))
    return dict(text=log.getvalue(), **result)


def roots(text):
    result = []
    for line in text.splitlines():
        if not line.strip():
            continue
        root = path(line)
        batch = [root]
        if (root/"shards.json").is_file():
            jobs = json.loads((root/"shards.json").read_text())["jobs"]
            batch = []
            for i, job in enumerate(jobs, 1):
                if job["folder"] != f"shard_{i:03d}":
                    raise ValueError("分片清单无效")
                batch.append(root/job["folder"]/"run")
        for folder in batch:
            if not (folder/"summary.json").is_file() or folder in result:
                raise ValueError(f"无效或重复的任务目录 {folder}")
            result.append(folder)
    if not result:
        raise ValueError("请选择至少一个任务目录")
    return result


def offline(r):
    from . import tool_menu as tools
    from catpipe_tools.__main__ import split_files, default_queries
    action = r["action"]
    dest = fresh(r["out"])
    if action == "split":
        parts = int(r["parts"])
        if parts < 1:
            raise ValueError("分片数应为正数")
        print(split_files(path(r["plan"]), dest, parts))
    elif action == "parallel":
        d = menu.Draft.open(path(r["config"]))
        if r.get("revision") and r["revision"] != revision(d):
            raise ValueError("项目已在外部修改，请重新打开")
        jobs = tools.distribute(d, tools.devices(r["devices"]), dest)
        print(f"已准备 {len(jobs)} 个分片，未启动计算。", dest/"run_all.sh")
    else:
        depth, limit = int(r["depth"]), int(r["limit"])
        if min(depth, limit) < 1:
            raise ValueError("搜索步数和状态数应为正数")
        queries = default_queries() if action == "oneclick" else [
            (tools.species_list(r["feed"]), tools.species_list(r["products"]))]
        if action == "reuse":
            folder = path(r["analysis"])
            graph = tools.read(folder/"reaction_graph.json")
            info = tools.read(folder/"analysis_manifest.json")
            if graph["quality"] != info["quality"]:
                raise ValueError("网络与清单等级不一致")
            if set(sum(queries[0], [])) - set(graph["species_eV"]):
                raise ValueError("网络中缺少指定物种")
            info.update(depth=depth, max_states=limit, queries=queries, parent_analysis=str(folder))
            dest.mkdir(parents=True)
            results = tools.paths(graph, queries, depth, limit, dest)
            tools.overview(dest, graph, info, results)
            tools.write_json(dest/"reaction_graph.json", graph)
            tools.write_json(dest/"analysis_manifest.json", info)
        else:
            inputs = roots(r["roots"])
            if action == "pes":
                unknown = set(sum(queries[0], [])) - {
                    s for root in inputs for s in tools.read(root/"tasks.json")["species"]}
                if unknown:
                    raise ValueError(f"未知物种 {unknown}")
            info = tools.oneclick(inputs, dest, r["quality"], queries, depth, limit,
                                  action == "oneclick" and r["ase"])
        tools.report(dest, info)


def arguments(r):
    action = r["action"]
    if action == "surface-run":
        from . import surfaces
        manifest = path(r["manifest"])
        if r.get("confirm") is not True or r["stage"] not in surfaces.STAGES[1:]:
            raise ValueError("请确认可信模型和执行阶段")
        report = surfaces.preview(manifest)
        if report["revision"] != r["revision"]:
            raise ValueError("清单、结构或项目参数已改变，请重新打开清单")
        if not r.get("names") or not set(r["names"]) <= {j["name"] for j in report["rows"]}:
            raise ValueError("请选择要运行的表面")
        args = ["surfaces", str(manifest), "--stage", r["stage"]]
        for name in r["names"]:
            args.extend(["--surface", name])
        return args + (["--resume"] if r.get("resume") else [])
    if action in ("tool-run", "tool-help"):
        if r["tool"] not in toolbox.TOOLS:
            raise ValueError("未知计算工具")
        if action == "tool-help":
            return [r["tool"], "--help"]
        if r.get("confirm") is not True:
            raise ValueError("请先确认可信模型")
        return toolbox.arguments(r)
    if action == "doctor":
        return ["doctor", *{"gpu": [], "cpu": ["--no-gpu"], "tools": ["--tools-only"]}[r["mode"]]]
    if action == "status":
        return ["status", "--output", str(path(r["root"])), "--details", "--gpu"]
    if action in ("check", "single", "tune", "run", "resume", "stage", "analyze"):
        d = menu.Draft.open(path(r["config"]))
        if r.get("revision") and r["revision"] != revision(d):
            raise ValueError("TOML 或网络 JSON 已在外部修改，请重新打开项目")
        root = menu.saved_output(d)
        config = ["-c", str(d.source)]
        if action == "check":
            return ["check", *config] + ([] if d.model.is_file() else ["--no-model"])
        if r.get("confirm") is not True:
            raise ValueError("请确认操作")
        if action == "single":
            return ["check", *config, "--single-point"]
        if action == "stage":
            mode = "resume" if (root/"signature.json").is_file() else "run"
            return [mode, *config, "--stage", r["stage"]]
        return [action, *config]
    if action == "import":
        return ["db", "import", *map(str, roots(r["roots"])), "--db", str(fresh(r["out"]))]
    if action in ("query", "export", "list"):
        db = path(r["db"])
        if not db.is_file():
            raise FileNotFoundError(db)
        args = ["db", action, "--db", str(db)]
        if action != "list":
            args += ["--quality", r["quality"]]
            for k in ("reaction", "run"):
                if r.get(k):
                    args += ["--"+k, r[k]]
        if action == "export":
            args += ["-o", str(fresh(r["out"]))]
        return args
    if action in ("retry", "candidates"):
        args = ["retry", str(path(r["root"]))]
        if r.get("db"):
            args += ["--db", str(path(r["db"]))]
        for k in ("reaction", "state"):
            for item in r.get(k, "").replace(",", " ").split():
                args += ["--"+k, item]
        for k in ("reason", "max-pairs", "verified-target"):
            if r.get(k):
                args += ["--"+k, r[k]]
        if r.get("full"):
            args.append("--full-check")
        if action == "candidates":
            return args + ["--dry-run"]
        if r.get("model"):
            args += ["--model", str(path(r["model"]))]
        return args + ["-o", str(fresh(r["out"]))]
    raise ValueError("未知操作")


class Jobs:
    """One writer per workbench. The child keeps its log if the browser closes."""
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None

    def poll(self):
        with self.lock:
            if self.proc is None:
                return {}
            code = self.proc.poll()
            with self.log.open("rb") as stream:
                stream.seek(max(0, self.log.stat().st_size - 100000))
                text = stream.read().decode(errors="replace")
            return dict(pid=self.proc.pid, code=code, text=text, log=str(self.log), action=self.action, destination=self.destination)

    def interrupt(self, r):
        with self.lock:
            if (not self.proc or self.proc.poll() is not None or self.proc.pid != r.get("pid")
                    or self.action not in ("run", "resume", "stage", "surface-run")
                    or r.get("confirm") is not True):
                raise ValueError("仅可中断本工作台当前启动的网络计算")
            self.proc.send_signal(signal.SIGINT)
            return dict(pid=self.proc.pid)

    def start(self, r):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                raise ValueError("本工作台已有任务在运行，请查看计算日志")
            cmd = [sys.executable, "-u", "-m"]
            data = None
            if r["action"] in ("split", "parallel", "oneclick", "pes", "reuse"):
                cmd += ["catpipe_app.workbench"]
                data = json.dumps(r).encode()
            else:
                cmd += ["catpipe_app", *arguments(r)]
            with tempfile.NamedTemporaryFile(prefix="catpipe-", suffix=".log", delete=False) as out:
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE if data else subprocess.DEVNULL,
                                     stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                self.proc, self.action, self.log = p, r["action"], Path(out.name)
                self.destination = str(path(r["out"])) if r.get("out") else None
                if data:
                    with p.stdin:
                        p.stdin.write(data)
            return dict(pid=p.pid)


if __name__ == "__main__":
    offline(json.load(sys.stdin))
