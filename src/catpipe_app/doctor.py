"""Read-only installation diagnostics. No model load or native compilation."""
import argparse
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import __version__


def add_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tools-only", action="store_true", help="only check offline CC tools")
    group.add_argument("--no-gpu", action="store_true", help="skip device discovery on login nodes")
    group.add_argument("--device", type=int, metavar="N", help="only check visible CUDA device N")
    parser.add_argument("--json", action="store_true", help="machine-readable diagnostic report")


def binary(exe, flag):
    cmd = shutil.which(exe)
    if not cmd:
        raise FileNotFoundError(f"{exe} missing from PATH")
    proc = subprocess.run([cmd, flag], text=True, capture_output=True, timeout=15, check=True)
    return proc.stdout.strip()


def tool_version(exe):
    lines = binary(exe, "--version").splitlines()
    return f"{shutil.which(exe)} " + next((s for s in lines if "release" in s), lines[0])


def gpu_info(torch, index, targets):
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f"cuda:{index} is not visible")
    major, minor = torch.cuda.get_device_capability(index)
    arch = f"sm_{major}{minor}"
    name = torch.cuda.get_device_name(index)
    if targets is not None and arch not in targets:
        raise ValueError(f"{name} requires {arch}, unsupported by this nvcc")
    return f"{name} {arch}"


def offline():
    from catpipe_tools.plans import DATA, enumerate_plan
    import_module("catpipe_tools.analysis")
    import_module("catpipe_tools.routes")
    plan, _ = enumerate_plan(DATA/"ads.json", DATA/"ads_graph.json", ["CO", "C", "O"])
    if not any(row["is_name"] == "CO" for row in plan["dissociate"]):
        raise ValueError("No CO dissociation in installed data")
    return str(DATA)


def installation():
    dist = metadata.distribution("catpipe-cuda")
    if dist.version != __version__:
        raise ValueError(f"Installed metadata {dist.version} differs from code {__version__}")
    registered = {e.name for e in dist.entry_points if e.group == "console_scripts"}
    missing = [name for name in ("catpipe", "catpipe-network", "catpipe-pipeline", "catpipe-replay",
                                 "cc-tools") if name not in registered or not shutil.which(name)]
    if missing:
        raise ValueError("Missing commands " + ", ".join(missing))
    return dist.version


def bundled_core():
    engine = import_module("catpipe_turbomace")
    core = import_module("catpipe_turbomace._core")
    if not core.has_cuda:
        raise RuntimeError("Bundled core was built without CUDA")
    return f"{engine.__version__} CUDA, {core.__file__}"


def resources():
    from .project import DATA, TEMPLATES
    root = Path(import_module("catpipe_engine").__file__).parent
    import_module("catpipe_engine.campaign")
    files = [root / name for name in (
        "cuda/batch.cu", "cuda/d3_types.h", "cuda/kernels.cuh",
        "opt/driver.cpp", "opt/neb.cu", "opt/dimer.cu", "opt/lbfgs.cu", "opt/motion.cuh",
        "opt/harmonics.cu", "opt/radial.cu", "opt/message.cu")]
    files += [DATA / f"{name}.json" for name in TEMPLATES] + [DATA / "Fe_bcc_100_2x2.vasp"]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    return str(root)


def diagnose(args):
    checks = []

    def probe(name, function, hint):
        try:
            detail = function()
        except Exception as exc:
            checks.append(dict(name=name, ok=False, detail=str(exc), hint=hint))
            return None
        checks.append(dict(name=name, ok=True, detail=detail))
        return detail

    modules = ["ase", "networkx"]
    if not args.tools_only:
        modules += ["numpy", "scipy", "spglib", "alphashape", "torch", "torch_cluster", "torch_scatter"]
    for name in modules:
        hint = ("Install matching CUDA PyTorch and PyG wheels from INSTALL.md" if name.startswith("torch")
                else "Install the offline tools dependencies" if args.tools_only
                else "Install catpipe-cuda[arc] in this environment")
        probe(name, lambda: getattr(import_module(name), "__version__", None) or metadata.version(name), hint)
    probe("offline_data", offline, "Check ads.json, ads_graph.json and offline dependencies")
    if not args.tools_only:
        probe("distribution", installation, "Reinstall the wheel and check your active Python and PATH")
        probe("package_data", resources, "Check engine imports and reinstall the complete wheel")
        probe("turbomace_core", bundled_core, "Rebuild the wheel with TURBOMACE_CUDA=ON")
        toolkit = "Put the CUDA Toolkit bin directory on PATH, including nvcc"
        nvcc = probe("nvcc", lambda: tool_version("nvcc"), toolkit)
        probe("CXX", lambda: tool_version(os.getenv("CXX", "g++")), "Set CXX to a C++17 compiler")
        def cuda_build():
            torch = import_module("torch")
            if not torch.version.cuda:
                raise RuntimeError("CPU-only PyTorch")
            return torch.version.cuda
        cuda = probe("torch_cuda", cuda_build, "Install a CUDA build of torch")
        if cuda and not args.no_gpu:
            torch = import_module("torch")
            hint = "Check the driver and CUDA_VISIBLE_DEVICES or use --no-gpu on login nodes"
            def devices():
                if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
                    raise RuntimeError("No CUDA device visible")
                return torch.cuda.device_count()
            count = probe("visible_gpus", devices, hint)
            if count:
                targets = (probe("nvcc_targets", lambda: binary("nvcc", "--list-gpu-code").split(),
                                 toolkit) if nvcc else None)
                for index in range(count) if args.device is None else [args.device]:
                    probe(f"cuda:{index}", lambda: gpu_info(torch, index, targets),
                          "Choose a visible device and a Toolkit supporting its sm architecture")
    return dict(version=__version__, python=sys.version.split()[0], executable=sys.executable,
                mode="tools" if args.tools_only else "no-gpu" if args.no_gpu else "cuda",
                ok=all(row["ok"] for row in checks), checks=checks)


def run(args):
    report = diagnose(args)
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print("CatPipe", report["version"], "Python", report["python"], report["executable"])
        for row in report["checks"]:
            print("[OK]" if row["ok"] else "[FAIL]", row["name"], row["detail"])
            if not row["ok"]:
                print("       " + row["hint"])
        print("PASS" if report["ok"] else "FAIL", f"({report['mode']})")
    return int(not report["ok"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    return run(parser.parse_args())
