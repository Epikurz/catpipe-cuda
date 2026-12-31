"""Interactive project editor. GPU execution is delegated to the usual CLI."""
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from . import __version__, guide, project

KINDS = ("adsorption", "dissociate", "diffuse", "migration", "transfer")
ERRORS = (sqlite3.Error, ValueError, OSError, ImportError, RuntimeError, TypeError, KeyError, IndexError)


class Cancelled(RuntimeError):
    pass


def ask(label, default="", field=None):
    while True:
        value = input(f"  {label} [{default}] > ").strip()
        if value != "?":
            break
        guide.help_menu(field)
    if value == ":q":
        raise Cancelled("已取消本次操作")
    return value or str(default)


def choose(label, choices, default, field=None):
    while True:
        value = ask(label + " (" + "/".join(choices) + ")", default, field).lower()
        if value in choices:
            return value
        print("  请选择括号内的选项。")


def setting(data, section, key, label, default):
    rule = project.FIELDS[section][key]
    values = data.setdefault(section, {})
    current = values.get(key, default)
    while True:
        try:
            if isinstance(rule, tuple):
                v = choose(label, rule, current, key)
            elif rule is bool:
                v = choose(label, ("y", "n"), "y" if current else "n", key) == "y"
            else:
                v = ask(label, current, key)
                if rule is int or rule == "batch" and v != "auto":
                    v = int(v)
                elif rule is float or rule in ("fraction", "nonnegative"):
                    v = float(v)
            project.validate_value(key, v, rule)
            values[key] = v
            return
        except ValueError as exc:
            print("  输入无效，请重试。", exc)


def pick(label, patterns, default, extra=None, placeholder=None, field=None):
    folders = [Path.cwd()]
    if extra and extra.is_dir() and extra.resolve() != Path.cwd():
        folders.append(extra)
    files = sorted({p for d in folders for pat in patterns for p in d.glob(pat) if p.is_file()})
    for i, p in enumerate(files[:30], 1):
        print(f"  {i:2d}  {p}")
    while True:
        answer = ask(label + "，输入路径或序号", default, field)
        if answer == placeholder:
            return None
        if answer.isdecimal():
            if not 1 <= int(answer) <= min(30, len(files)):
                print("  文件序号无效，请重新选择。")
                continue
            path = files[int(answer)-1].resolve()
        else:
            path = Path(answer.strip("\"'")).expanduser().resolve()
        if path.is_file() and path.stat().st_size:
            return path
        print(f"  文件不存在或为空 {path}，请重试或输入 :q 取消。")


def encode_toml(data):
    return "\n".join(f"[{section}]\n" + "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False, allow_nan=False)}\n"
        for key, value in values.items()) for section, values in data.items())


def read_json(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict) or "reactions" in obj:
        raise ValueError("请选择按 dissociate、transfer、diffuse 分组的网络 JSON")
    project.merge(deepcopy(obj), {})
    for k in KINDS:
        if not isinstance(obj.get(k, []), list):
            raise ValueError(f"{k} 应为列表")
    return obj


def reaction(text):
    """Use CatPipe's stoichiometry checks to resolve donor/product orientation."""
    from catpipe_engine.campaign import normalize
    from catpipe_engine.transfer_groups import GROUPS
    # Explicit X disambiguates e.g. CH3CO + COH -> CO + CH3COH.
    text, _, requested = text.partition(" X=")
    requested = requested.strip()
    if requested and requested not in GROUPS:
        raise ValueError(f"Unsupported transfer group {requested}")
    words = text.split()
    if len(words) == 2 and words[0] in ("ads", "diff"):
        return ("adsorption", words[1]) if words[0] == "ads" else ("diffuse", dict(is_name=words[1]))
    sides = re.split(r"->|→|=", text)
    if len(sides) == 2:
        left, right = ([x.strip() for x in side.split("+")] for side in sides)
        if len(left) == 1 and len(right) == 2:
            return "dissociate", dict(is_name=left[0], fs_name1=right[0], fs_name2=right[1])
        if len(left) == len(right) == 2:
            for element in ([requested] if requested else GROUPS):
                for a, b in (left, left[::-1]):
                    for c, d in (right, right[::-1]):
                        row = dict(A_is=a, A_fs=c, B_is=b, B_fs=d, X=element)
                        try:
                            normalize({"transfer": [row]})
                        except ValueError:
                            continue
                        return "transfer", row
            raise ValueError("无法匹配原子或基团转移，请检查物种和元素守恒")
    raise ValueError("支持 CO = C + O、CO + CO = CO2 + C、diff CO 或 ads CO")


def identity(kind, row):
    from catpipe_tools.plans import sides
    if kind == "adsorption":
        return kind, row if isinstance(row, str) else row["is_name"]
    if kind == "transfer":
        # Different donor/acceptor mappings can share the same overall equation.
        return kind, row["A_is"], row["A_fs"], row["B_is"], row["B_fs"], row["X"]
    left, right = sides(kind, row)
    return ("diffuse" if kind == "migration" else kind, tuple(sorted(left)), tuple(sorted(right)))


@dataclass
class Draft:
    data: dict
    base: dict
    slab: Path | None = None
    model: Path | None = None
    source: Path | None = None
    extra: dict = field(default_factory=dict)
    changed: bool = False

    @classmethod
    def open(cls, path):
        path = path.expanduser().resolve()
        data = project.config(path)
        def resolve(section, key, fallback):
            return project.resolve(path, data.get(section, {}).get(key, fallback))
        raw = read_json(resolve("project", "reactions", "reactions.json"))
        project.merge(deepcopy(raw), data)
        return cls(data, raw,
                   resolve("surface", "structure", "surface.vasp"),
                   resolve("calculator", "model", "model.pth"), path)

    def plan(self, only=False):
        raw = deepcopy(self.base)
        if only:
            if not self.extra:
                raise ValueError("请先增补反应")
            for key in KINDS:
                raw.pop(key, None)
        for key, rows in self.extra.items():
            raw.setdefault(key, []).extend(rows)
        return raw

    def append(self, incoming):
        raw = self.plan()
        seen = {identity(k, r) for k in KINDS for r in raw.get(k, [])}
        extra = deepcopy(self.extra)
        added = skipped = 0
        for kind in KINDS:
            for row in incoming.get(kind, []):
                key = identity(kind, row)
                if key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                raw.setdefault(kind, []).append(row)
                extra.setdefault(kind, []).append(row)
                added += 1
        if not (added or skipped):
            raise ValueError("没有可导入的反应或物种")
        project.validate_plan(project.merge(raw, self.data))
        self.extra = extra
        self.changed |= bool(added)
        return added, skipped

    def inputs(self, *, export=True):
        data = deepcopy(self.data)
        if export or not self.source:
            data["project"] = dict(output="run", reactions="reactions.json")
        data.setdefault("surface", {})["structure"] = str(self.slab or "surface.vasp")
        data.setdefault("calculator", {})["model"] = str(self.model or "model.pth")
        return data

    def save(self, target, only=False):
        target = target.expanduser().resolve()
        if target.exists():
            raise FileExistsError("请使用新的项目目录，原项目将保留")
        if self.source:
            root = project.output_path(self.source, project.config(self.source))
            if target == root or root in target.parents:
                raise ValueError("请在原输出目录之外保存")
        raw = self.plan(only)
        data = self.inputs()
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            folder = Path(tmp)/"project"
            folder.mkdir()
            if not self.slab:
                raise ValueError("请先选择表面结构文件")
            path = folder/"catpipe.toml"
            path.write_text(encode_toml(data), encoding="utf-8")
            (folder/"reactions.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2,
                                                             allow_nan=False)+"\n", encoding="utf-8")
            p = project.load(path, require_model=self.model is not None and self.model.exists())
            folder.rename(target)
        print(f"  已保存 {len(p.species)} 种物种、{len(p.tasks)} 条反应。")
        if not self.model or not self.model.is_file():
            print("  计算前请提供可信的模型文件或更新 calculator.model。")
        return target/"catpipe.toml"


def new():
    print("\n  [1/6] 选择反应模板与预设")
    print("  1  CO 解离    2  四反应    3  131 反应    4  自选 JSON    5  空白清单")
    key = choose("模板", ("1", "2", "3", "4", "5"), str(1 + project.TEMPLATES.index(project.DEFAULT_TEMPLATE)))
    if key == "4":
        raw = read_json(pick("网络", ["*.json"], "reactions.json"))
    elif key == "5":
        raw = {}
    else:
        raw = read_json(project.DATA/(project.TEMPLATES[int(key)-1]+".json"))
    preset = choose("预设", tuple(project.PRESETS), "standard", "preset") if key != "4" else "standard"
    data = project.tomllib.loads(project.TEMPLATE.format(
        model='"model.pth"', structure='"surface.vasp"', **project.PRESETS[preset]))
    if key == "4":
        # Respect existing JSON controls unless the user edits them.
        data = {}
        print("  保留自选 JSON 的参数，可在 04、05 中修改。")
    d = Draft(data, raw)
    print("\n  [2/6] 选择表面与势函数")
    files(d)
    return d


def files(d):
    slab = pick("表面结构文件，@example 使用 bcc Fe(100) 2×2", ["*.vasp", "POSCAR*", "*.arc", "*.xyz", "*.extxyz"],
                d.slab or "surface.vasp", placeholder="@example", field="structure")
    if slab is None:
        slab = project.DATA / "Fe_bcc_100_2x2.vasp"
    model = pick("可信 .pth 或 .tmace，@later 延后提供", ["*.pth", "*.tmace"], d.model or "@later",
                 Path.home()/"models", placeholder="@later", field="model")
    if model and model != d.model:
        calc = d.data.setdefault("calculator", {})
        calc.pop("backend", None)
        calc.pop("d3_backend", None)
        if model.suffix.lower() == ".tmace":
            calc["dispersion"] = "none"
            print("  TurboMACE 使用固定晶胞，默认关闭 D3，可在 04 开启。支持单点、准备、筛选、频率和 CUDA 过渡态搜索。")
    d.slab, d.model, d.changed = slab, model, True


def settings(d, search=False):
    data = deepcopy(d.data)
    plan = project.merge(d.plan(), data)
    if search:
        setting(data, "search", "max_pairs", "每反应最多配对数", plan.get("max_pairs", plan.get("desw_max", 50)))
        kind = choose("停止目标", ("verified", "good"), "good" if plan.get("good_target") else "verified", "verified_target")
        for k in ("verified_target", "good_target"):
            data["search"].pop(k, None)
        setting(data, "search", kind+"_target", "目标指纹组数量", plan.get(kind+"_target") or 3)
        setting(data, "search", "energy_cutoff", "反应能筛选阈值 eV", plan.get("deltaE", 2.0))
        setting(data, "verification", "frequency_scope", "频率范围",
                "full" if plan.get("ts_options", {}).get("full_check") else "local")
        if kind == "verified":
            data["verification"]["downhill"] = True
    else:
        region = plan.get("is_region", "auto")
        if isinstance(region, str) or region == [[0, 1], [0, 1]]:
            setting(data, "surface", "is_region", "吸附区域", region if isinstance(region, str) else "full")
        else:
            override = choose("自定义吸附区域", ("keep", "auto", "full"), "keep", "is_region")
            if override != "keep":
                data.setdefault("surface", {})["is_region"] = override
        if plan.get("fixed_indices") or plan.get("active_indices") is not None:
            print("  保留显式原子约束，可在 22 修改 TOML 固定编号。")
        elif plan.get("fixbelow") is not None and plan.get("fix_mode") != "percent":
            print("  保留 JSON 原有高度约束。")
        else:
            setting(data, "surface", "fix_bottom_fraction", "fixbelow 底层比例 0≤x<1，0 关闭比例固定",
                    plan.get("fixbelow") or 0)
        setting(data, "surface", "carbon_vacancy", "生成表面碳缺陷", plan.get("surface_vacancies", True))
        setting(data, "optimization", "fmax", "弛豫力阈值 eV/Å", plan.get("ftol_opt", .05))
        setting(data, "optimization", "max_steps", "弛豫最大步数", plan.get("steps", 500))
        setting(data, "calculator", "dispersion", "DFT-D3 色散修正，d3 开启、none 关闭", "d3" if plan.get("with_D3", True) else "none")
        if data["calculator"]["dispersion"] == "d3" and d.model and d.model.suffix.lower() == ".tmace":
            setting(data, "calculator", "d3_backend", "CC-D3 实现，auto 默认 fast", "auto")
            setting(data, "calculator", "d3_damping", "PBE D3 阻尼", "zero")
        setting(data, "calculator", "batch_size", "Batch 大小，整数或 auto", 8)
        device = ask("设备 cuda 或 cuda:N", data["calculator"].get("device", "cuda:0"), "device")
        if not re.fullmatch(r"cuda(:[0-9]+)?", device):
            raise ValueError("设备应为 cuda 或 cuda:N")
        data["calculator"]["device"] = device
    if any(plan.get(k) for k in KINDS):
        project.validate_plan(project.merge(d.plan(), data))
    d.data, d.changed = data, True


def add(d):
    print("  输入 CO = C + O 或 CO + CO = CO2 + C，支持 diff CO、ads CO")
    print("  输入 lib 勾选反应库，json 从文件批量增补，? 查看物种，回车返回")
    while True:
        text = input("  增补 > ").strip()
        if not text or text == ":q":
            return
        try:
            if text == "?":
                from catpipe_engine._chem import ADS
                print("  " + "  ".join(sorted(json.loads(ADS.read_text()))))
                continue
            if text == "lib":
                from . import catalog
                catalog.select(d)
                continue
            if text == "json":
                incoming = read_json(pick("增补文件", ["*.json"], "reactions.json"))
            else:
                kind, row = reaction(text)
                incoming = {kind: [row]}
            added, skipped = d.append(incoming)
            print(f"  新增 {added}，重复跳过 {skipped}")
        except ERRORS as exc:
            print("  未添加。", exc)


def preview(d, only=False, limit=None, *, export=False):
    from catpipe_engine.campaign import options
    plan = project.merge(d.plan(only), d.data)
    species, tasks = project.validate_plan(plan)
    data = d.inputs(export=export or d.changed)
    print(encode_toml(data))
    print(f"  {len(species)} 种物种，{len(tasks)} 条反应。单反应参数优先。")
    for i, task in enumerate(tasks[:limit], 1):
        opt = options(plan, task)
        goal = opt["verified_target"]
        target = f"Verified {goal}" if goal else f"Good {opt['good_target']}"
        print(f"  {i:3d} {task['name']}  {opt['max_pairs']} 对  {target}")
    if limit and len(tasks) > limit:
        print(f"  另有 {len(tasks)-limit} 条反应。输入 list 查看全部。")


def wizard(d):
    """Edit one draft, then validate and publish it to a fresh directory."""
    only = False
    stage = 3
    editing = False
    print("  回车接受当前设置，? 查帮助。:q 取消当前操作。向导不会启动计算。")
    while True:
        try:
            plan = project.merge(d.plan(), d.data)
            if stage == 2:
                print("\n  [2/6] 表面与势函数")
                files(d)
            elif stage == 3:
                print("\n  [3/6] 吸附区域、固定层和计算参数")
                calc = d.data.get("calculator", {})
                print("  区域", plan.get("is_region", "auto"), " 固定模式",
                      plan.get("fix_mode", "absolute"), " fixbelow", plan.get("fixbelow"))
                if plan.get("fixed_indices") or plan.get("active_indices") is not None:
                    print("  使用 JSON 中的原子索引约束。")
                print("  碳空位", plan.get("surface_vacancies", True), " D3", plan.get("with_D3", True),
                      " 设备", calc.get("device", "cuda:0"), " 批量", calc.get("batch_size", 8))
                print("  弛豫最大力", plan.get("ftol_opt", .05), "eV/Å，最多", plan.get("steps", 500), "步")
                if editing or choose("修改这些设置", ("y","n"), "n") == "y":
                    settings(d)
            elif stage == 4:
                from catpipe_engine.campaign import options
                print("\n  [4/6] 过渡态搜索与频率验证")
                opt = options(plan, {"raw": {}})
                goal = opt["verified_target"]
                target = f"Verified {goal}" if goal else f"Good {opt['good_target']}"
                print("  每反应最多", opt["max_pairs"], "对，目标", target)
                print("  反应能筛选", plan.get("energy_filter","absolute"), plan.get("deltaE",2.), "eV",
                      " 频率", "full" if opt["ts_options"].get("full_check") else "local")
                if editing or choose("修改搜索设置", ("y","n"), "n") == "y":
                    settings(d, search=True)
            elif stage == 5:
                print("\n  [5/6] 反应清单")
                print("  当前条目", sum(len(plan.get(k, [])) for k in KINDS),
                      " 新增", sum(map(len, d.extra.values())))
                empty = not any(plan.get(k) for k in KINDS)
                if empty or editing or choose("增补反应或物种", ("y","n"), "n") == "y":
                    add(d)
                if not any(d.plan().get(k) for k in KINDS):
                    print("  清单为空。请添加反应或物种，或输入 :q 返回菜单。")
                    if choose("继续添加", ("y","n"), "y") == "n":
                        return d
                    continue
                if d.extra and any(d.base.get(k) for k in KINDS):
                    only = choose("保存范围 1 全部  2 仅新增", ("1","2"), "2" if only else "1") == "2"
            elif stage == 6:
                print("\n  [6/6] 核对并保存", "仅新增" if only else "完整项目")
                preview(d, only, limit=6, export=True)
                print("  2 文件   3 计算参数   4 TS 设置   5 反应清单   list 全部反应")
                action = choose("输入步骤编号修改，回车保存，0 返回菜单",
                                ("2","3","4","5","list","save","0"), "save")
                if action == "0":
                    return d
                if action == "list":
                    preview(d, only, export=True)
                    continue
                if action != "save":
                    stage, editing = int(action), True
                    continue
                while True:
                    try:
                        dest = Path(ask("新项目目录", "supplement" if only else "cc_project"))
                        path = d.save(dest, only)
                        break
                    except FileExistsError as exc:
                        print(" ", exc)
                print("  输入检查通过，已生成", path, "和 reactions.json")
                if d.model and d.model.is_file():
                    print("  未加载模型。确认模型可信并覆盖所有元素后，可选 11 启动。")
                else:
                    print("  模型待提供。计算前请补齐模型，再选 10 检查。")
                return Draft.open(path)
            stage = 6 if editing else stage + 1
        except Cancelled:
            print("  已退出向导，已完成步骤保留在当前草稿中。")
            return d
        except ERRORS as exc:
            print("  本步未完成。", exc)
            if stage == 6:
                print("  请修改文件或参数再保存。")
                action = choose("2 文件  3 计算参数  4 TS 设置  5 反应  0 返回菜单",
                                ("2","3","4","5","0"), "0")
                if action == "0":
                    return d
                stage, editing = int(action), True
            elif choose("重试本步", ("y","n"), "y") == "n":
                return d


def numbered(title, labels):
    print("\n  " + title)
    for n, label in enumerate(labels, 1):
        print(f"  {n:02}  {label}")
    print("  00  返回")
    while True:
        answer = ask("选择编号", "00")
        if answer.isdecimal() and len(answer) <= 2 and int(answer) <= len(labels):
            return int(answer)
        print("  请重新选择编号。")


def advanced_fields(data, section):
    fields = ["fixed_indices"] if section == "surface" else list(project.FIELDS[section])
    values = data.setdefault(section, {})
    while True:
        labels = [f"{project.LABELS[k]}  {values.get(k, '沿用默认')}" for k in fields]
        i = numbered("修改参数，00 完成", labels)
        if not i:
            return
        key = fields[i-1]
        rule = project.FIELDS[section][key]
        hint = "/".join(rule) if isinstance(rule, tuple) else "true/false" if rule is bool else key
        value = ask(hint + "，输入 - 恢复继承", values.get(key, "-"), key)
        if value == "-":
            values.pop(key, None)
        else:
            values[key] = project.parse_field(key, value, rule)
            if key == "fixed_indices":
                values.pop("fix_bottom_fraction", None)
                print("  已切换为按编号固定，保留结构自带 FixAtoms。")


def advanced(d):
    """Only apply edits once the complete combination is valid."""
    data = deepcopy(d.data)
    plan = project.merge(d.plan(), data)
    key = numbered("高级设置", ["反应能筛选", "搜索策略和并行调度", "双下坡和质量加权",
                           "固定原子编号", "构型采样", "末态去重", "NEB、Dimer 与频率", "输出控制", "计算后端"])
    if not key:
        return
    if key == 9:
        setting(data, "calculator", "backend", project.LABELS["backend"], "auto")
        if d.model:
            from catpipe_engine.backends import resolve_backend
            resolve_backend(d.model, data["calculator"]["backend"])
    elif key >= 4:
        advanced_fields(data, ("surface","sampling","fs_options","ts_options","output")[key-4])
    elif key == 1:
        setting(data, "search", "energy_filter", "筛选方式", plan.get("energy_filter", "absolute"))
        if data["search"]["energy_filter"] != "off":
            setting(data, "search", "energy_cutoff", "阈值 eV", plan.get("deltaE", 2.))
    elif key == 2:
        setting(data, "search", "strategy", "搜索策略", plan.get("ts_profile", "adaptive"))
        setting(data, "search", "min_pairs", "最少尝试配对数", plan.get("min_pairs", plan.get("desw_min", 1)))
        setting(data, "search", "slots", "并行槽位", plan.get("ts_slots", 3))
        setting(data, "search", "parallel_reactions", "并行反应数（1–128）", plan.get("parallel_reactions", 1))
        if data["search"]["parallel_reactions"] > 1:
            setting(data, "optimization", "batch_is", "跨物种合批弛豫 IS", plan.get("batch_is", False))
            setting(data, "optimization", "batch_fs", "跨解离反应合批弛豫 FS", plan.get("batch_fs", False))
            if not data["optimization"]["batch_fs"]:
                setting(data, "optimization", "overlap_pairing", "CPU 配对与 GPU 弛豫并行",
                        plan.get("overlap_pairing", True))
        if choose("指定调度窗口", ("y","n"), "n") == "y":
            setting(data, "search", "window", "调度窗口", plan.get("ts_window") or 16)
    else:
        ts = plan.get("ts_options", {})
        setting(data, "verification", "downhill", "双下坡验证", ts.get("verify", True))
        if data["verification"]["downhill"]:
            setting(data, "verification", "mass_weighted_screen", "质量加权辅助",
                    ts.get("mass_weighted_screen", True))
        else:
            if not plan.get("good_target"):
                raise ValueError("请先在 05 将停止目标改为 Good，再关闭双下坡。")
            data["verification"]["mass_weighted_screen"] = False
            print("  已同步关闭质量加权辅助。")
    if any(plan.get(k) for k in KINDS):
        project.validate_plan(project.merge(d.plan(), data))
    d.data, d.changed = data, True


def saved_output(d):
    if not d or d.changed or not d.source:
        raise ValueError("请先打开或保存项目。")
    if project.config(d.source) != d.data:
        raise ValueError("配置已在外部修改，请用 02 重新打开。")
    return project.output_path(d.source, d.data)


def calculate(d, cmd, cli):
    root = saved_output(d)
    config = ["-c", str(d.source)]
    if cmd == "10":
        args = ["check", *config]
        if not d.model.is_file():
            print("  模型尚未提供，仅检查输入。")
            args.append("--no-model")
        return cli(args)
    if cmd == "13":
        return cli(["status", *config])
    if cmd == "30":
        print("  预计算仅创建新的推荐 TOML 和计时报告，原配置保持不变。")
        args = ["tune", *config]
    elif cmd == "18":
        args = ["check", *config, "--single-point"]
        print("  仅检查单帧能量和力，不启动反应网络。")
    elif cmd == "19":
        mode = numbered("分阶段执行与监控", ["准备表面与物种", "准备并筛选反应",
                        "执行至 TS 搜索", "查看详细进度", "持续监控，每 5 秒刷新，Ctrl+C 返回"])
        if not mode:
            return
        if mode >= 4:
            watch = ["--watch", "5"] if mode == 5 else []
            return cli(["status", *config, "--details", *watch])
        stage = ("prepare","filter","search")[mode-1]
        action = "resume" if (root/"signature.json").is_file() else "run"
        print(f"  {action} --stage {stage}")
        args = [action, *config, "--stage", stage]
    else:
        args = ["run" if cmd == "11" else "resume", *config]
    actual = Draft.open(d.source)
    if actual.base != d.base:
        raise ValueError("网络 JSON 已修改，请重新打开项目")
    print("  DFT-D3", "开启" if project.merge(actual.plan(), actual.data).get("with_D3", True) else "关闭")
    print("  只加载可信模型。项目输出目录", root)
    if choose("确认启动 GPU 计算", ("y","n"), "n") == "y":
        cli(args)


def archive(d, cli):
    from catpipe_tools import catalog
    root = project.output_path(d.source, d.data) if d and d.source and not d.changed else None
    mode = numbered("结果与归档", ["查看任务及反应覆盖", "查询最低能 TS", "导出最低能 TS 与结构",
                              "从当前项目重建结果表和数据库", "合并多个任务到新数据库"])
    if not mode:
        return
    if mode == 4:
        root = saved_output(d)
        print("  将更新", root, "中的结果表与本地数据库。请确认计算已停止。")
        if choose("确认重建", ("y","n"), "n") == "y":
            cli(["analyze", "--output", str(root)])
        return
    if mode == 5:
        roots = []
        print("  逐行输入已停止写入的 run 目录，空行结束。")
        while True:
            value = ask("任务目录")
            if not value:
                break
            path = Path(value).expanduser().resolve()
            if not (path/"summary.json").is_file():
                raise ValueError(f"未找到 {path}/summary.json")
            if path not in roots:
                roots.append(path)
        if not roots:
            return
        target = Path(ask("新数据库", "campaign.db")).expanduser()
        if target.exists() or target.is_symlink():
            raise FileExistsError("目标已存在，请选择新的数据库文件。")
        print("  数据将写入", target.resolve())
        cli(["db", "import", *map(str, roots), "--db", str(target)])
        return
    db = Path(ask("SQLite 文件", root/"catpipe.db" if root else "catpipe.db")).expanduser()
    if not db.is_file():
        raise FileNotFoundError(f"未找到 {db}。可在计算结束后用 20 → 04 重建。")
    with catalog.database(db) as conn:
        runs = catalog.runs(conn)
        for r in runs:
            print(f"  {r['id']:3d}  Verified {r['verified']}/{r['reactions']}  {r['source']}")
        if not runs or mode == 1:
            return
        run = None
        if len(runs) > 1:
            value = ask("任务编号，0 按兼容条件分组汇总", "0")
            if value != "0":
                run = int(value)
                if run not in {r["id"] for r in runs}:
                    raise ValueError("没有该任务编号")
        level = numbered("最低能 TS 等级", ["Good", "Verified", "Strict Verified"])
        if not level:
            return
        quality = ("good","verified","strict_verified")[level-1]
        name = ask("反应名，回车选全部") or None
        rows = catalog.winners(conn, quality, name=name, run=run)
    if not rows:
        print("  未找到符合条件的完整路径。")
        return
    if mode == 2:
        print("  任务  条件组    TS 总能 / eV    反应")
        for i, row in enumerate(rows):
            if i and i % 15 == 0 and choose("继续显示", ("y","n"), "y") == "n":
                break
            print(f"  {row['run']:4d}  {row['scope'][:8]}  {row['ts_eV']:14.6f}  {row['reaction']}")
        return
    out = Path(ask("导出到新目录", f"best_{quality}")).expanduser()
    args = ["db","export","--db",str(db),"--quality",quality,"-o",str(out)]
    if run is not None:
        args.extend(["--run", str(run)])
    if name:
        args.extend(["--reaction", name])
    cli(args)
    print("  导出目录", out.resolve())


def supplement(d, cli):
    root = saved_output(d)
    args = ["retry", str(root)]
    db = ask("可选累计数据库，回车仅按本轮筛选")
    if db:
        args.extend(["--db", str(Path(db).expanduser())])
    for key, label in (("reaction", "指定反应名"), ("state", "任务状态")):
        for item in ask(label + "，多个用空格分隔，回车不限").replace(",", " ").split():
            args.extend(["--"+key, item])
    reason = ask("停止原因 stop_reason，回车不限")
    if reason:
        args.extend(["--reason", reason])
    for flag, label in (("--max-pairs", "配对上限"), ("--verified-target", "Verified 目标数")):
        value = ask(label + "，回车沿用原设置")
        if value:
            args.extend([flag, str(int(value))])
    if choose("全活动原子频率复核", ("y","n"), "n") == "y":
        args.append("--full-check")
    print("  候选反应如下。空列表表示没有待补算任务。")
    cli([*args, "--dry-run"])
    if choose("生成独立补算项目，不启动计算", ("y","n"), "n") != "y":
        return
    dest = Path(ask("新目录", "retry_project")).expanduser()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("请选择新目录。")
    if d.model.is_file():
        args.extend(["--model", str(d.model)])
    cli([*args, "-o", str(dest)])
    if (dest/"catpipe.toml").is_file():
        print("  用 02 打开补算配置，再用 12 续算。当前项目保持不变。")


def show(d):
    print("\n" + "─"*64 + f"\n  CatPipe CUDA  {__version__}     反应网络工作台")
    if d:
        plan = project.merge(d.plan(), d.data)
        print("  项目", d.source or "新建", "  * 未保存" if d.changed else "")
        print("  表面", d.slab or "待提供", "  模型", d.model or "待提供")
        region = plan.get("is_region", "auto")
        print("  固定层", plan.get("fixed_indices") or (plan.get("fix_mode","absolute"), plan.get("fixbelow")), "  设备",
              d.data.get("calculator", {}).get("device", "cuda:0"))
        print("  DFT-D3", "开启" if plan.get("with_D3", True) else "关闭")
        print(f"  区域 {region}   配对上限 {plan.get('max_pairs', plan.get('desw_max', 50))}"
              f"   目标 {('Good ' + str(plan['good_target'])) if plan.get('good_target') else 'Verified ' + str(plan.get('verified_target', 3))}"
              f"   新增 {sum(map(len, d.extra.values()))}")
    print("""  01  新建项目向导             02  打开已有 TOML
  03  表面文件与模型           04  吸附区域、固定层、D3 和计算参数
  05  TS 额度与验证            06  增补反应或导入 JSON
  07  预览参数和反应           08  另存完整项目
  09  仅保存新增任务           10  检查已保存项目
  11  启动计算                 12  断点续算
  13  查看进度                 14  Help 参数说明
  15  Instruction 操作指南     16  继续输入向导
  17  环境诊断                 18  GPU 单点检查
  19  分阶段执行与监控         20  结果查询与归档
  21  未验证反应补算           22  高级设置与计算后端
  23  多卡拆分反应计划         24  OneClick 网络分析
  25  指定产物 PES 搜索        26  导入吸附物 ADS / HPNN 弛豫
  27  生成、保存与勾选反应库   28  独立计算工具箱
  29  多表面计算与批量固定原子  30  HPNN2 与 TurboMACE GPU 预计算
  00  退出
  初次使用请选 15。设置参数时输入 ? 查帮助。
  回车接受默认值，输入 :q 取消当前操作。""")


def run(config, cli, *, start=False):
    d = Draft.open(config) if config else None
    try:
        while True:
            try:
                if start:
                    start = False
                    d = new()
                    d = wizard(d)
                    continue
                show(d)
                cmd = input("  选择编号 > ").strip()
                if not cmd:
                    continue
                cmd = cmd.zfill(2) if cmd.isdecimal() else cmd.lower()
                if cmd in ("00", "01", "02") and d and d.changed:
                    if choose("放弃未保存的更改", ("y","n"), "n") != "y":
                        continue
                if cmd == "00":
                    return
                if cmd in ("14", "?", "help"):
                    guide.help_menu()
                elif cmd in ("15", "instruction"):
                    guide.instruction()
                elif cmd == "01":
                    d = new()
                    if choose("继续逐步准备输入，选 n 改用主菜单", ("y","n"), "y") == "y":
                        d = wizard(d)
                elif cmd == "02":
                    d = Draft.open(pick("项目配置", ["*.toml", "*/catpipe.toml"], "catpipe.toml"))
                elif cmd == "29":
                    from . import surfaces
                    surfaces.interactive(d, cli)
                elif cmd == "28":
                    from . import toolbox
                    toolbox.interactive(d, cli)
                elif cmd == "27":
                    from . import catalog
                    catalog.select(d)
                elif cmd == "26":
                    from . import adsorbates
                    adsorbates.menu(d)
                elif cmd == "17":
                    mode = numbered("环境诊断", ["完整 GPU 环境", "跳过 GPU 探测", "仅离线工具"])
                    if mode:
                        cli(["doctor", *([], ["--no-gpu"], ["--tools-only"])[mode-1]])
                elif cmd in ("23", "24", "25"):
                    from .tool_menu import tools_menu
                    tools_menu(d, cmd)
                elif cmd == "20":
                    archive(d, cli)
                elif not d:
                    print("  请先新建或打开项目。")
                elif cmd == "16":
                    d = wizard(d)
                elif cmd == "03":
                    files(d)
                elif cmd in ("04", "05"):
                    settings(d, cmd == "05")
                elif cmd == "06":
                    add(d)
                elif cmd == "07":
                    preview(d)
                elif cmd in ("08","09"):
                    only = cmd == "09"
                    path = d.save(Path(ask("新目录", "supplement" if only else "cc_project")), only)
                    d = Draft.open(path)
                    print("  当前项目", path)
                elif cmd in ("10", "11", "12", "13", "18", "19", "30"):
                    calculate(d, cmd, cli)
                elif cmd == "21":
                    supplement(d, cli)
                elif cmd == "22":
                    advanced(d)
                else:
                    print("  未知编号")
            except SystemExit as exc:
                print("  命令退出码", exc.code)
            except ERRORS as exc:
                print("  操作未完成。", exc)
    except (EOFError, KeyboardInterrupt):
        print("\n  已退出菜单。")
