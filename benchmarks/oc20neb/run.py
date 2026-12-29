"""Run independent, fixed-cell CatPipe searches. Python 3.10+."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / "cases.json").read_text())
MODELS = {"eqv2": ("eq2_31M_ec4_allmd.pt", 4),
          "turbomace": ("MACE-matpes-pbe-omat-ft.tmace", 16)}
FIELDS = ["case", "backend", "state", "attempts", "verified_groups",
          "imaginary_cm1", "dimer_fmax"]


def prepare(case, backend, model, dest):
    source = ROOT / "cases" / case
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("surface.vasp", "reactions.json"):
        shutil.copyfile(source / name, dest / name)
    template = (source / "catpipe.toml.in").read_text()
    config = (template.replace("@BACKEND@", json.dumps(backend))
              .replace("@BATCH@", str(MODELS[backend][1]))
              .replace("@MODEL@", json.dumps(str(model), ensure_ascii=False)))
    (dest / "catpipe.toml").write_text(config)


def read_result(dest):
    run = dest / "run"
    with (run / "results/reactions.csv").open(encoding="utf-8-sig") as f:
        row, = csv.DictReader(f)
    result = {k: row[k] for k in ("state", "attempts", "verified_groups")}
    if row["state"] in ("error", "failed") or row.get("error"):
        raise ValueError(row.get("error") or row["state"])
    if row["state"] == "verified":
        path, = run.glob("*/*/best_verified/result.json")
        saddle = json.loads(path.read_text())
        if not saddle["verification"]["verified"] or int(row["verified_groups"]) < 1:
            raise ValueError("Inconsistent verification records")
        for k in ("imaginary_cm1", "dimer_fmax"):
            result[k] = round(float(saddle[k]), 6)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=MODELS)
    parser.add_argument("--case", choices=CASES, action="append",
                        help="Repeat for a subset. Overrides --set.")
    parser.add_argument("--set", choices=["paired", "extra", "all"], default="paired")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--require-verified", action="store_true")
    args = parser.parse_args()
    backend = args.backend
    model = (args.model or ROOT / "models" / MODELS[backend][0]).expanduser().resolve()
    if not args.prepare_only and not model.is_file():
        parser.error(f"Missing {model}. See README.md for download and export.")
    cases = list(dict.fromkeys(args.case or [k for k, v in CASES.items()
                                            if args.set in ("all", v["set"])]))
    base = args.out.resolve() / backend
    if any((base / case).exists() for case in cases):
        parser.error("Output already exists. Choose another --out directory.")
    failed = False
    for case in cases:
        dest = base / case
        prepare(case, backend, model, dest)
        print(f"{case}  {backend}  {dest}", flush=True)
        if args.prepare_only:
            continue
        try:
            env = dict(os.environ, CATPIPE_LIBRARY_REVISION="builtin")
            with (dest / "console.log").open("w") as log:
                subprocess.run([sys.executable, "-u", "-m", "catpipe_app", "run",
                                "-c", "catpipe.toml"], cwd=dest, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            result = read_result(dest)
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            print(f"{exc}. Check {dest / 'console.log'}", file=sys.stderr)
            failed = True
            result = {"state": "error"}
        if args.require_verified and result["state"] != "verified":
            failed = True
        print(result, flush=True)
        with (base / "summary.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if not f.tell():
                writer.writeheader()
            writer.writerow(dict(case=case, backend=backend, **result))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
