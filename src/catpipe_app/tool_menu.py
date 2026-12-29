"""Menu adapters for existing offline network tools. Never submit GPU jobs."""
from copy import deepcopy
from pathlib import Path
import re
import shlex
from tempfile import TemporaryDirectory

from catpipe_tools.analysis import oneclick, read
from catpipe_tools.plans import split, write_json
from catpipe_tools.routes import overview, paths

from . import project
from .menu import Draft, ask, choose, encode_toml, numbered, pick, saved_output


def positive(label, default):
    while True:
        value = ask(label, default)
        if value.isdecimal() and int(value) > 0:
            return int(value)
        print("  请填正整数。")


def destination(default):
    out = Path(ask("新输出目录", default)).expanduser().absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"请换一个新目录，已存在 {out}")
    return out


def devices(text):
    tokens = re.split(r"[,，\s]+", text.strip())
    if not all(t.isdecimal() for t in tokens):
        raise ValueError("请用逗号分隔 GPU 序号，例如 0,1,2,3")
    ids = list(map(int, tokens))
    if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
        raise ValueError("请提供不重复的非负 GPU 序号，例如 0,1,2,3")
    return ids


def distribute(draft, ids, out):
    """Assign IS-disjoint shards to serial queues on the selected visible devices."""
    if not ids or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("GPU 序号无效或重复")
    source = saved_output(draft)
    if source == out.resolve() or source in out.resolve().parents:
        raise ValueError("请在原任务输出目录之外保存")
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    original = project.load(draft.source, require_model=False)
    if not original.tasks:
        raise ValueError("反应计划为空")
    base = draft.plan()
    if project.merge(deepcopy(base), draft.data) != original.plan:
        raise ValueError("反应文件已变更，请重新打开项目")
    shards = split(base, min(len(ids), len(original.tasks)))
    queues = {gpu: [] for gpu in ids}
    counts = {gpu: 0 for gpu in ids}
    jobs, seen = [], set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)/"bundle"
        work.mkdir()
        for i, shard in enumerate(shards, 1):
            gpu = min(ids, key=counts.get)
            folder = work/f"shard_{i:03d}"
            folder.mkdir()
            config = draft.inputs()
            config["calculator"]["device"] = f"cuda:{gpu}"
            write_json(folder/"reactions.json", shard)
            (folder/"catpipe.toml").write_text(encode_toml(config), encoding="utf-8")
            _, tasks = project.validate_plan(project.merge(deepcopy(shard), config))
            names = [task["name"] for task in tasks]
            if seen.intersection(names):
                raise ValueError("重复反应跨分片，请先去重")
            seen.update(names)
            counts[gpu] += len(names)
            queues[gpu].append(folder.name)
            jobs.append(dict(folder=folder.name, gpu=gpu, reactions=names))
        if seen != {task["name"] for task in original.tasks}:
            raise ValueError("分片反应与原计划不一致")
        write_json(work/"shards.json", dict(project=str(draft.source), jobs=jobs))
        lines = ['#!/usr/bin/env bash', 'set -eu', 'cd -- "$(dirname -- "$0")"',
                 'pids=()', 'rc=0', 'run_shard() {',
                 '  local folder="$1" action=run',
                 '  if [[ -f "$folder/run/signature.json" ]]; then action=resume; fi',
                 '  catpipe "$action" -c "$folder/catpipe.toml" >>"$folder/$action.log" 2>&1',
                 '}']
        for folders in queues.values():
            if folders:
                lines.extend(['(', '  failed=0'] +
                             [f'  run_shard {folder} || failed=1' for folder in folders] +
                             ['  exit "$failed"', ') &', 'pids+=("$!")'])
        lines += ['for pid in "${pids[@]}"; do wait "$pid" || rc=1; done', 'exit "$rc"']
        (work/"run_all.sh").write_text("\n".join(lines)+"\n", encoding="utf-8")
        work.rename(out)
    return jobs


def split_menu(d):
    mode = numbered("多卡并行准备", ["拆分 JSON 文件", "生成独立项目与多卡启动脚本"])
    if not mode:
        return
    if mode == 1:
        from catpipe_tools.__main__ import split_files
        plan = pick("反应计划", ["*.json"], "reactions.json")
        parts = positive("最少分片数，相同初态自动分开", 4)
        out = destination("plans")
        info = split_files(plan, out, parts)
        print("  文件数", info["files"], " 各片反应数", info["loads"], " 目录", out)
        return
    if d is None:
        d = Draft.open(pick("项目配置", ["*.toml","*/catpipe.toml"], "catpipe.toml"))
    saved_output(d)
    if not d.model.is_file():
        print("  当前没有模型。请在启动前将可信 PTH 放到", d.model)
    ids = devices(ask("可见 GPU 序号，逗号分隔", "0,1"))
    out = destination("parallel")
    jobs = distribute(d, ids, out)
    for job in jobs:
        print(f"  {job['folder']}   cuda:{job['gpu']}   {len(job['reactions'])} 条反应")
    print("  同卡串行，跨卡并行。尚未启动计算。请检查模型路径与 GPU 编号。")
    print("  启动或续算命令  bash", shlex.quote(str(out/"run_all.sh")))


def sources(d):
    default = saved_output(d) if d and d.source and not d.changed else "run"
    print("  输入 run 目录或 23 生成的多卡根目录。可逐行添加不重叠的任务。")
    roots = []
    while True:
        value = ask("目录" if not roots else "追加目录，回车结束", default if not roots else "")
        if not value:
            break
        root = Path(value).expanduser().resolve()
        if (root/"shards.json").is_file():
            jobs = read(root/"shards.json")["jobs"]
            if not jobs or any(job["folder"] != f"shard_{i:03d}" for i, job in enumerate(jobs,1)):
                raise ValueError("分片清单无效")
            batch = [root/j["folder"]/"run" for j in jobs]
        else:
            batch = [root]
        for p in batch:
            if not (p/"summary.json").is_file():
                raise ValueError(f"未找到 {p}/summary.json，请等待分片生成检查点或单独指定已有目录")
            if p in roots:
                raise ValueError(f"重复输入 {p}")
            roots.append(p)
    return roots


def quality():
    return choose("TS 等级", ("verified","good","strict_verified"), "verified")


def species_list(text):
    """Expand e.g. CO+4H without interpreting H2O as multiple molecules."""
    result = []
    for token in text.split("+"):
        match = re.fullmatch(r"([1-9][0-9]*)?\s*([A-Za-z][A-Za-z0-9_().-]*)", token.strip())
        if not match or int(match[1] or 1) > 100:
            raise ValueError("物种用 + 分隔，计量数写在前面，例如 CO+4H")
        result.extend([match[2]] * int(match[1] or 1))
    return result


def report(out, info):
    print(f"  {info['quality']}  {info['selected_ts']}/{info['tasks']} 条反应有 TS，"
          f"{info['warnings']} 项待核查。报告 {out/'index.html'}")
    for result in read(out/"pathways.json"):
        print("  ", " + ".join(result["feed"]), "→", " + ".join(result["products"]))
        for i, route in enumerate(result["paths"], 1):
            print(f"   {i}. 相对进料最高点 {route['peak_eV']:.3f} eV，终态",
                  " + ".join(route["final"]))
            for step in route["steps"]:
                print(f"      {step['direction']} {step['name']}  步能垒 {step['barrier_eV']:.3f} eV")
        if not result["paths"]:
            print("  未找到路径", result.get("reason", ""))
        if result["truncated"]:
            print("  达到状态上限，搜索结果不完整。")
    print("  逐步能量", out/"pes.csv")


def tools_menu(d, cmd):
    if cmd == "23":
        return split_menu(d)
    if cmd == "24":
        from catpipe_tools.__main__ import default_queries
        roots = sources(d)
        level = quality()
        db = choose("生成 ASE 结构数据库", ("y","n"), "y") == "y"
        out = destination("analysis")
        info = oneclick(roots, out, level, default_queries(), 8, 5000, db)
        return report(out, info)
    mode = numbered("指定产物 PES", ["复用 OneClick 分析目录", "直接读取一个或多个 run"])
    if not mode:
        return
    if mode == 1:
        folder = Path(ask("OneClick 分析目录", "analysis")).expanduser().resolve()
        graph = read(folder/"reaction_graph.json")
        info = read(folder/"analysis_manifest.json")
        if graph["quality"] != info["quality"]:
            raise ValueError("反应网络和分析清单的 TS 等级不一致")
        print("  沿用 TS 等级", info["quality"])
    else:
        roots = sources(d)
        level = quality()
    print("  输入吸附物组合，例如进料 CO+4H，目标 CH4。允许终态有其他物种。")
    feed = species_list(ask("进料"))
    products = species_list(ask("目标产物"))
    queries = [(feed, products)]
    depth = positive("最大反应步数", 8)
    limit = positive("最大搜索状态数", 5000)
    out = destination("pes")
    names = (set(graph["species_eV"]) if mode == 1 else
             {s for root in roots for s in read(root/"tasks.json")["species"]})
    unknown = (set(feed) | set(products)) - names
    if unknown:
        raise ValueError(f"网络中没有物种 {sorted(unknown)}")
    if mode == 1:
        info.update(depth=depth, max_states=limit, queries=queries, parent_analysis=str(folder))
        out.mkdir(parents=True)
        results = paths(graph, queries, depth, limit, out)
        overview(out, graph, info, results)
        write_json(out/"reaction_graph.json", graph)
        write_json(out/"analysis_manifest.json", info)
    else:
        info = oneclick(roots, out, level, queries, depth, limit, False)
    report(out, info)
