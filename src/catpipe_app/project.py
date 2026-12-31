"""Translate a project into the existing CatPipe campaign format."""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


TEMPLATE = """[project]
reactions = "reactions.json"
output = "run"

[calculator]
model = {model}
device = "cuda:0"
batch_size = 8
dispersion = "d3"

[surface]
structure = {structure}
is_region = "auto"
fix_bottom_fraction = 0.30
carbon_vacancy = true

[optimization]
fmax = 0.05
max_steps = 500

[search]
strategy = "adaptive"
max_pairs = {pairs}
verified_target = {target}

[verification]
frequency_scope = "{scope}"
mass_weighted_screen = true
downhill = true
"""

# Only explicitly configured fields replace JSON defaults.
PERFORMANCE = {
    "surface_batch": "表面与碳缺陷弛豫批大小",
    "is_batch": "IS 弛豫批大小", "fs_batch": "FS 弛豫批大小",
    "endpoint_batch": "端点弛豫批大小", "neb_batch": "NEB 求力批大小",
    "dimer_slots": "Dimer 并行槽位", "freq_batch": "局部频率批大小",
    "full_freq_batch": "全自由原子频率批大小", "downhill_batch": "双下坡批大小",
}
FIELDS = {
    "performance": dict.fromkeys(PERFORMANCE, int),
    "project": {"reactions": str, "output": str},
    "calculator": {"backend": ("auto", "hpnn", "hpnn2", "turbomace", "eqv2", "dpa3"), "model": str, "device": str, "batch_size": "batch",
                   "dpa3_head": str,
                   "d3_backend": ("auto", "fast", "reference", "turbomace"),
                   "dispersion": ("d3", "none"), "d3_damping": ("zero", "bj")},
    "surface": {"structure": str, "fixed_indices": "indices", "is_region": ("auto", "full"), "fix_bottom_fraction": "fraction", "carbon_vacancy": bool},
    "optimization": {"fmax": float, "max_steps": int, "batch_is": bool, "batch_fs": bool, "overlap_pairing": bool},
    "search": {"strategy": ("adaptive", "co-fast", "co-screen", "default"),
               "min_pairs": int, "max_pairs": int, "verified_target": int, "good_target": int,
               "parallel_reactions": int, "slots": int, "window": int, "energy_filter": ("absolute", "endothermic", "off"),
               "energy_cutoff": "nonnegative"},
    "sampling": {"max_is": int, "max_fs_num": "count", "max_structures": int,
                 "en_window": "nonnegative", "d_dif": float, "e_dif": float},
    "fs_options": {"fs_dedup": ("rmsd", "fingerprint"), "fs_ene_diff": float,
                   "ads_rmsd": float, "ads_max": float, "slab_rmsd": float},
    "ts_options": {"n_images": int, "max_images": int, "neb_steps": int, "climb_after": "count",
                   "neb_fmax": float, "handoff_fmax": float, "dimer_steps": int,
                   "dimer_fmax": float, "delta": float},
    "output": {"save_all": bool, "save_pairs": bool},
    "verification": {"frequency_scope": ("full", "local"), "downhill": bool,
                     "mass_weighted_screen": bool},
}


LABELS = {
    **PERFORMANCE,
    "dpa3_head": "DPA3 任务头（默认 FT2DP，公开 DPA-3.1-3M 可选 OC20M、OC22）",
    "d3_backend": "CC-D3 实现（CUDA 默认 fast）",
    "d3_damping": "D3 阻尼（默认 zero）",
    "backend": "计算后端（.pth 默认 hpnn，hpnn2 启用 CUDA 样条插值）",
    "fixed_indices": "固定原子编号（从 0 开始，逗号分隔）",
    "max_is": "解离初态上限", "max_fs_num": "解离末态上限（0 不限）",
    "max_structures": "转移构型上限", "en_window": "初态能窗 eV",
    "d_dif": "结构去重距离 Å", "e_dif": "去重能差 eV", "fs_dedup": "末态去重方法",
    "fs_ene_diff": "末态去重能差 eV", "ads_rmsd": "吸附物 RMSD Å",
    "ads_max": "吸附物最大位移 Å", "slab_rmsd": "表面 RMSD Å",
    "n_images": "NEB 内部图像数", "max_images": "图像数上限", "neb_steps": "NEB 最大步数",
    "climb_after": "启用爬山的步数", "neb_fmax": "NEB 力阈值 eV/Å",
    "handoff_fmax": "转 Dimer 力阈值 eV/Å", "dimer_steps": "Dimer 最大步数",
    "dimer_fmax": "Dimer 力阈值 eV/Å", "delta": "频率位移 Å",
    "save_all": "保存全部优化构型", "save_pairs": "保存配对结构",
}


DATA = Path(__file__).parent / "data"
DEFAULT_TEMPLATE = "network-131"
TEMPLATES = ("co", "four", "network-131")
PRESETS = {
    "fast": dict(pairs=12, target=1, scope="local"),
    "standard": dict(pairs=120, target=3, scope="local"),
    "accurate": dict(pairs=120, target=3, scope="full"),
}


def init(directory, *, template=DEFAULT_TEMPLATE, preset="standard", model=None, slab=None, example_surface=False):
    if template not in TEMPLATES or preset not in PRESETS:
        raise ValueError("Unknown template or preset")
    if slab and example_surface:
        raise ValueError("Choose an input slab or the example surface")
    def reference(path, default):
        if path is None:
            return json.dumps(default)
        path = path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return json.dumps(str(path), ensure_ascii=False)

    config_text = TEMPLATE.format(model=reference(model, "model.pth"),
                                  structure=reference(slab, "surface.vasp"), **PRESETS[preset])
    if model and model.suffix.lower() == ".tmace":
        config_text = config_text.replace('dispersion = "d3"', 'dispersion = "none"')
    files = {"catpipe.toml": config_text.encode(), "reactions.json": (DATA / f"{template}.json").read_bytes()}
    if example_surface:
        files["surface.vasp"] = (DATA / "Fe_bcc_100_2x2.vasp").read_bytes()
    directory.mkdir(parents=True, exist_ok=True)
    for name in files:
        path = directory / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to replace {path}")
    for name, content in files.items():
        with (directory / name).open("xb") as stream:
            stream.write(content)


def parse_field(key, value, rule):
    if isinstance(value, str):
        if rule == "indices":
            value = [int(i) for i in re.split(r"[,，\s]+", value.strip().strip("[]"))]
        elif rule is int or rule == "count" or rule == "batch" and value != "auto":
            value = int(value)
        elif rule is float or rule in ("fraction", "nonnegative"):
            value = float(value)
        elif rule is bool:
            value = json.loads(value.lower())
    validate_value(key, value, rule)
    return value


def validate_value(key, value, rule):
    if rule == "batch":
        if value == "auto":
            return
        rule = int
    if rule == "indices":
        valid = (isinstance(value, list) and len(value) > 0
                 and all(type(i) is int and i >= 0 for i in value) and len(set(value)) == len(value))
    elif rule == "count":
        valid = type(value) is int and value >= 0
    elif isinstance(rule, tuple):
        valid = value in rule
    elif rule is str:
        valid = isinstance(value, str) and bool(value.strip())
    elif rule is int:
        valid = type(value) is int and value > 0
    elif rule is bool:
        valid = type(value) is bool
    else:
        valid = type(value) in (int, float) and math.isfinite(value)
        if valid:
            valid = (0 <= value < 1 if rule == "fraction" else
                     value >= 0 if rule == "nonnegative" else value > 0)
    if not valid:
        raise ValueError(f"Invalid {key} = {value!r}, expected {rule}")


def config(path):
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    surface = data.get("surface")
    if isinstance(surface, dict) and "fixbelow" in surface:
        if "fix_bottom_fraction" in surface:
            raise ValueError("Choose either surface.fixbelow or surface.fix_bottom_fraction")
        surface["fix_bottom_fraction"] = surface.pop("fixbelow")
    for section, values in data.items():
        if section not in FIELDS or not isinstance(values, dict):
            raise ValueError(f"Unknown or invalid section [{section}]")
        for key, value in values.items():
            rule = FIELDS[section].get(key)
            if rule is None:
                raise ValueError(f"Unknown setting {section}.{key}")
            validate_value(f"{section}.{key}", value, rule)
    return data


def resolve(path, name):
    return (path.parent / Path(name).expanduser()).resolve()


def output_path(path, data):
    return resolve(path, data.get("project", {}).get("output", "run"))


def merge(plan, data):
    if not isinstance(plan, dict):
        raise ValueError("Expected a JSON object for reactions")
    if not isinstance(plan.get("ts_options", {}), dict):
        raise ValueError("ts_options must be a JSON object")
    calc = data.get("calculator", {})
    if "dispersion" in calc:
        plan["with_D3"] = calc["dispersion"] == "d3"
    surface = data.get("surface", {})
    if "fixed_indices" in surface:
        if "fix_bottom_fraction" in surface or plan.get("active_indices") is not None:
            raise ValueError("fixed_indices conflicts with fix_bottom_fraction or active_indices")
        plan.pop("fixbelow", None)
        plan.pop("fix_mode", None)
        plan["fixed_indices"] = surface["fixed_indices"]
    for section in ("sampling", "output"):
        plan.update(data.get(section, {}))
    if not isinstance(plan.get("performance", {}), dict):
        raise ValueError("performance must be a JSON object")
    if data.get("performance"):
        plan.setdefault("performance", {}).update(data["performance"])
    for section in ("fs_options", "ts_options"):
        if data.get(section):
            plan.setdefault(section, {}).update(data[section])
    if "fix_bottom_fraction" in surface:
        if plan.get("active_indices") is not None or plan.get("fixed_indices"):
            raise ValueError("Choose fix_bottom_fraction or explicit JSON atom indices")
        plan.update(fixbelow=surface["fix_bottom_fraction"], fix_mode="percent")
    for section, mapping in {
        "surface": {"carbon_vacancy": "surface_vacancies", "is_region": "is_region"},
        "optimization": {"fmax": "ftol_opt", "max_steps": "steps", "batch_is": "batch_is", "batch_fs": "batch_fs", "overlap_pairing": "overlap_pairing"},
        "search": {"strategy": "ts_profile", "parallel_reactions": "parallel_reactions", "slots": "ts_slots", "window": "ts_window",
                   "energy_cutoff": "deltaE", "energy_filter": "energy_filter",
                   "min_pairs": "min_pairs", "max_pairs": "max_pairs"},
    }.items():
        for name, dest in mapping.items():
            if name in data.get(section, {}):
                plan[dest] = data[section][name]
    search = data.get("search", {})
    targets = ("verified_target", "good_target")
    if any(k in search for k in targets):
        for key in targets:
            plan.pop(key, None)
            if key in search:
                plan[key] = search[key]
    verification = data.get("verification", {})
    if verification:
        ts = plan.setdefault("ts_options", {})
        if "frequency_scope" in verification:
            ts["full_check"] = verification["frequency_scope"] == "full"
        for name, key in (("downhill", "verify"), ("mass_weighted_screen", "mass_weighted_screen")):
            if name in verification:
                ts[key] = verification[name]
    return plan


def validate_plan(plan):
    from catpipe_engine.campaign import normalize, options
    from catpipe_engine.workflow import ts_controls
    for key in ("dissociate", "transfer", "diffuse", "migration", "adsorption"):
        if not isinstance(plan.get(key, []), list):
            raise ValueError(f"{key} must be a JSON array")
        for index, item in enumerate(plan.get(key, [])):
            if key == "adsorption" and isinstance(item, str):
                continue
            if not isinstance(item, dict) or not isinstance(item.get("ts_options", {}), dict):
                raise ValueError(f"Invalid {key}[{index}] or ts_options")
    for key, rule in (("ftol_opt", float), ("steps", int), ("overlap_factor", float)):
        if key in plan:
            validate_value(key, plan[key], rule)
    if plan.get("fix_mode") == "percent" and plan.get("fixbelow") is not None:
        validate_value("fixbelow", plan["fixbelow"], "fraction")
    try:
        species, tasks = normalize(plan)
    except KeyError as exc:
        raise ValueError(f"Missing reaction field {exc}") from exc
    for task in [dict(name="network", raw={}), *tasks]:
        raw = task["raw"]
        cfg = options(plan, task)
        # campaign.options clamps the minimum. Surface conflicting inputs before launch.
        minimum = raw.get("min_pairs", raw.get("desw_min", plan.get("min_pairs", plan.get("desw_min", 1))))
        validate_value("min_pairs", minimum, int)
        validate_value("max_pairs", cfg["max_pairs"], int)
        if minimum > cfg["max_pairs"]:
            raise ValueError(f"{task['name']}: min_pairs > max_pairs")
        validate_value("slots", cfg["ts_slots"], int)
        if cfg["ts_window"] is not None:
            validate_value("window", cfg["ts_window"], int)
        ts = ts_controls(cfg["ts_profile"], cfg["ts_options"])
        for key in ("verify", "mass_weighted_screen", "full_check"):
            validate_value(key, ts.get(key, True), bool)
        if ts["mass_weighted_screen"] and not ts.get("verify", True):
            raise ValueError("mass_weighted_screen requires downhill verification")
        for key in ("neb_steps", "dimer_steps", "max_images", "min_images", "retry_steps", "retry_images"):
            if key in ts:
                validate_value(key, ts[key], int)
        for key in ("delta", "neb_fmax", "dimer_fmax", "endpoint_fmax"):
            if key in ts:
                validate_value(key, ts[key], float)
        for key in ("batch_size", "full_batch_size"):
            if key in ts:
                validate_value(key, ts[key], "batch")
        if ts.get("retry", "off") not in ("off", "auto", "images", "tangent"):
            raise ValueError("Invalid retry strategy")
        if ts.get("max_images", 9) > 10000 or ts.get("min_images", 3) > ts.get("max_images", 9):
            raise ValueError("Require min_images <= max_images <= 10000")
        if ts.get("n_images") is not None and ts["n_images"] > ts.get("max_images", 9):
            raise ValueError("Require n_images <= max_images")
        climb = ts.get("climb_after", 20)
        if type(climb) is not int or not 0 <= climb <= ts.get("neb_steps", 60):
            raise ValueError("Invalid climb_after or neb_steps")
    return species, tasks


@dataclass
class Project:
    model: Path
    slab: Path
    output: Path
    device: str
    batch_size: int | str
    plan: dict
    atoms: object
    species: list
    tasks: list
    backend: str = "hpnn"
    d3_damping: str = "zero"
    d3_backend: str = "auto"
    dpa3_head: str = "FT2DP"


def load(path, *, require_model=True, campaign_slab=None, adsorption_only=None):
    from catpipe_engine.surface import read_slab
    from catpipe_engine.campaign import controls
    from catpipe_engine.constraints import selection, height_limit
    import numpy as np

    data = config(path)
    calc = data.get("calculator", {})
    device = calc.get("device", "cuda:0")
    if not re.fullmatch(r"cuda(:[0-9]+)?", device):
        raise ValueError("calculator.device must be cuda or cuda:N")
    model = resolve(path, calc.get("model", "model.pth"))
    slab = resolve(path, data.get("surface", {}).get("structure", "surface.vasp"))
    reactions = resolve(path, data.get("project", {}).get("reactions", "reactions.json"))
    try:
        raw = json.loads(reactions.read_text(encoding="utf-8-sig"))
        if campaign_slab is not None:
            slab = campaign_slab
            for key in ("fixed_indices", "fix_bottom_fraction"):
                data.get("surface", {}).pop(key, None)
            for key in ("fixed_indices", "active_indices", "fixbelow", "fix_mode"):
                raw.pop(key, None)
            if adsorption_only is not None:
                for key in ("dissociate", "transfer", "diffuse", "migration"):
                    raw.pop(key, None)
                raw["adsorption"] = adsorption_only
        if (model.suffix.lower() == ".tmace" or calc.get("backend") in ("eqv2","dpa3")) and "dispersion" not in calc:
            raw.setdefault("with_D3", False)
        plan = merge(raw, data)
        json.dumps(plan, allow_nan=False)
    except ValueError as exc:
        raise ValueError(f"{reactions}: {exc}") from exc
    species, tasks = validate_plan(plan)
    atoms = read_slab(slab)
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError("Nonfinite slab geometry")
    c = controls(plan)
    selection(atoms, c["fixed_indices"], c["active_indices"],
              height_limit(c["fix_below"], None, c["fix_mode"]), allow_frozen=True)
    if require_model and (not model.is_file() or not model.stat().st_size):
        raise ValueError(f"Missing or empty calculator.model file: {model}")
    from catpipe_engine.backends import resolve_backend
    backend = resolve_backend(model, calc.get("backend", "auto"))
    if "dpa3_head" in calc and (backend != "dpa3" or not calc["dpa3_head"].strip()):
        raise ValueError("dpa3_head requires a DPA3 model and a nonempty head name")
    if backend in ("eqv2","dpa3") and plan.get("with_D3", True):
        raise ValueError(f'{backend} requires dispersion="none"')
    if plan.get("performance"):
        if backend not in ("turbomace", "hpnn2"):
            raise ValueError("[performance] requires TurboMACE or HPNN2")
        for key, value in plan["performance"].items():
            if key not in PERFORMANCE or type(value) is not int or not 1 <= value <= 4096:
                raise ValueError(f"Invalid performance.{key}")
    if backend in ("hpnn", "hpnn2") and calc.get("d3_backend") == "turbomace":
        raise ValueError("turbomace D3 requires a .tmace model")
    return Project(model, slab, output_path(path, data), device, calc.get("batch_size", 8),
                   plan, atoms, species, tasks, backend, calc.get("d3_damping", "zero"), calc.get("d3_backend", "auto"),
                   calc.get("dpa3_head", "FT2DP"))


def campaign_engine(p, stage):
    from catpipe_engine.backends import create_engine
    batch = p.batch_size
    options = {}
    if p.backend == "dpa3":
        options["head"] = p.dpa3_head
    if p.backend in ("hpnn", "hpnn2"):
        options["solver_cache_size"] = 1
        if batch == "auto":
            batch = 1
    return create_engine(p.model, backend=p.backend, stage=stage, device=p.device,
                         batch_size=batch, d3_backend=p.d3_backend, d3_damping=p.d3_damping, d3=p.plan.get("with_D3", True), **options)
