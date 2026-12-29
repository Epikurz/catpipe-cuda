"""Shared standalone calculation forms. Always dispatch an argv vector, never a shell."""
from pathlib import Path
import re
import shlex

# Display name, input, output, example optional arguments.
TOOLS = {
    "predict": ("单点能与力", "多帧 ARC", "新 .npz 文件", "--batch-size 8"),
    "relax": ("结构弛豫", "ARC / extxyz", "新 .arc 或 .extxyz 文件", "--steps 200 --fmax 0.03"),
    "opt": ("吸附构型优化与识别", "候选 ARC", "新目录", "--steps 200 --save-all"),
    "freq": ("有限差分频率", "结构文件", "新目录", "--delta 0.01 --nfree 2"),
    "dimer": ("Dimer", "初始结构", "新目录", "--verify"),
    "neb": ("CI-NEB", "两端点或完整路径文件", "新目录", "--n-images 5 --optimizer damped"),
    "connect": ("双下坡", "过渡态结构", "新目录", "--mode MODECAR"),
    "auto-ts": ("Auto-TS", "两帧已映射 ARC", "新目录", "--n-images 3 --retry auto"),
    "replay": ("配对回放", "含 pair_inputs.npz 的反应目录", "新目录", "--batch-size 8"),
}
EXTRA = {
    "opt": (("species", "吸附物名称，空格分隔", "text"),),
    "dimer": (("mode", "MODECAR", "file"),),
    "auto-ts": (("mapping", "原子分组 config.json", "file"),
                ("reaction", "反应 JSON（含 type 和分组索引）", "file")),
    "replay": (("priority", "配对序号，从 0 开始", "text"),),
}


def describe():
    return {k: dict(title=t, input=i, output=o, hint=h, extra=EXTRA.get(k, ()))
            for k, (t, i, o, h) in TOOLS.items()}


def arguments(r):
    cmd = r["tool"]
    if cmd not in TOOLS:
        raise ValueError("未知计算工具")

    def existing(key, directory=False):
        p = Path(r[key].strip()).expanduser().resolve()
        if not r[key].strip() or not (p.is_dir() if directory else p.is_file()):
            raise ValueError(f"请检查 {key} 路径 {p}")
        return str(p)

    args = [cmd, existing("model"), existing("input", cmd == "replay")]
    if cmd == "dimer":
        args.append(existing("mode"))
    if cmd == "replay":
        if not str(r["priority"]).isdecimal():
            raise ValueError("配对序号须为非负整数")
        args.append(str(int(r["priority"])))
    out = Path(r["out"].strip()).expanduser()
    if not r["out"].strip() or out.exists() or out.is_symlink():
        raise ValueError("请选择新的输出路径")
    if not re.fullmatch(r"cuda(:[0-9]+)?", r["device"]):
        raise ValueError("设备应为 cuda 或 cuda:N")
    args += [str(out.resolve()), "--device", r["device"]]
    calculator = r.get("backend", "auto")
    if calculator != "auto":
        from catpipe_engine.backends import resolve_backend
        resolve_backend(r["model"], calculator)
        args.extend(["--calculator-backend" if cmd == "dimer" else "--backend", calculator])
    if type(r["d3"]) is not bool:
        raise ValueError("请选择 D3 开关")
    if r["d3"]:
        args.append("--d3")
        backend = r.get("d3_backend", "auto")
        if backend != "auto":
            if backend not in ("fast", "reference"):
                raise ValueError("未知 D3 实现")
            args.extend(["--d3-backend", backend])
        if r.get("d3_damping", "zero") != "zero":
            if r["d3_damping"] != "bj":
                raise ValueError("该计算工具不支持所选 D3 阻尼")
            args.extend(["--d3-damping", "bj"])
    elif cmd == "replay":
        args.append("--no-d3")
    if cmd == "opt":
        if not r["species"].split():
            raise ValueError("请填写吸附物名称")
        args.extend(["--species", *r["species"].split()])
    if cmd == "auto-ts":
        args.extend(["--config", existing("mapping"), "--reaction", existing("reaction")])
    extra = shlex.split(r.get("options", ""))
    reserved = ("--device", "--d3", "--no-d3", "--d3-damping", "--d3-backend", "--config", "--reaction", "--species")
    if extra and (not extra[0].startswith("--") or any(
            any(k.startswith(v.split("=")[0]) for k in reserved) for v in extra if v.startswith("--"))):
        raise ValueError("附加参数须以 -- 开始，设备、D3 和必填项请在表单设置")
    return args + extra


def interactive(d, cli):
    from .menu import ask, choose, numbered, pick
    from . import project
    index = numbered("独立计算工具箱", [v[0] for v in TOOLS.values()])
    if not index:
        return
    key = list(TOOLS)[index-1]
    title, source, dest, hint = TOOLS[key]
    if choose("查看完整参数帮助", ("y","n"), "n") == "y":
        cli([key, "--help"])
        return
    calc = d.data.get("calculator", {}) if d else {}
    plan = project.merge(d.plan(), d.data) if d else {}
    req = dict(tool=key, model=str(pick("可信模型", ["*.pth", "*.tmace"], d.model if d and d.model else "model.pth",
                                      Path.home()/"models")),
               input=ask(source) if key == "replay" else str(pick(source, ["*.arc", "*.vasp", "*.extxyz"], "input.arc")))
    for name, label, kind in EXTRA.get(key, ()):
        req[name] = str(pick(label, ["*.json","MODECAR*"], "MODECAR" if name == "mode" else name+".json")) if kind == "file" else ask(label)
    req.update(out=ask(dest), device=ask("设备", calc.get("device", "cuda:0")),
               d3=choose("启用 D3", ("y","n"), "y" if plan.get("with_D3", True) else "n") == "y",
               backend=calc.get("backend", "auto"), d3_backend=calc.get("d3_backend", "auto"),
               d3_damping=calc.get("d3_damping", "zero"),
               options=ask("可选 CLI 参数，例如 "+hint))
    args = arguments(req)
    print(shlex.join(["catpipe", *args]))
    if choose("确认可信模型并启动"+title, ("y","n"), "n") == "y":
        cli(args)
