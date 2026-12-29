"""Rebuild per-reaction minima without invoking a potential."""
import csv
import json
from pathlib import Path
import shutil

from .pipeline import _write
from catpipe_tools.quality import LEVELS, eligible, grade, rank


def table(path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields.split(), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def rebuild(root, summary):
    root = Path(root)
    results = root/"results"
    results.mkdir(exist_ok=True)
    db = dict(surface=dict(pristine=summary["surface"]["energy"],
                           vacancy=[v["energy"] for v in summary["surface"].get("vacancies", [])]),
              ads={k:v["energy"] for k,v in summary["species"].items()}, barrier={})
    table(results/"species.csv", [dict(name=k, **v) for k,v in summary["species"].items()],
          "name state energy candidates converged clean recognized best seconds")
    all_hits, timings = [], []
    fields = ("name type key ts_eV verified group segment imaginary_cm1 dimer_fmax path "
              "quality strict_verified strict_status frequency_scope complete_path mode_overlap "
              "active_atoms threshold_cm1 mass_assisted matched bond_matched")
    minima = {k: [] for k in LEVELS}
    checks = {"passed": 0, "not_checked": 0, "rejected": 0}
    for row in summary.get("jobs", []):
        for kind in LEVELS:
            row.pop(f"best_{kind}_eV", None)
        row.pop("strict_review", None)
        name = row["name"]
        folder = root/row["type"]/name
        index = folder/"good/index.json"
        if not index.is_file() or row["state"] in ("failed", "running", "filtered", "blocked", "accepted"):
            continue
        report = json.loads((folder/"summary.json").read_text())
        timings.append(dict(name=name, type=row["type"], total=row.get("seconds"),
                            **report.get("seconds", {}), **report.get("fs_seconds", {})))
        hits = json.loads(index.read_text())
        records = {}
        strict_groups = set()
        strict_count = 0
        for hit in hits:
            key = hit["key"]
            path = folder/"good"/key
            metadata = {k:hit.get(k) for k in fields.split()}
            check = hit.get("strict_check") or {}
            v = hit["verification"]
            metadata.update(name=name, type=row["type"], path=str(path.relative_to(root)),
                            mode_overlap=check.get("mode_overlap"), matched=v.get("matched"),
                            bond_matched=v.get("bond_matched"), threshold_cm1=check.get("threshold_cm1"),
                            active_atoms=len(check["active_indices"]) if check.get("active_indices") else None,
                            mass_assisted=check.get("mass_assisted"), **grade(hit))
            if metadata["strict_verified"]:
                strict_count += 1
                if eligible(hit):
                    strict_groups.add(hit.get("group", key))
            all_hits.append(metadata)
            records[key] = metadata
        row.setdefault("counts", {})["strict_verified"] = strict_count
        row["strict_verified_groups"] = len(strict_groups)
        winners = rank(hits)
        if winners["verified"]:
            checked = any(eligible(h) and records[h["key"]]["verified"]
                          and records[h["key"]]["strict_status"] != "not_checked" for h in hits)
            row["strict_review"] = ("passed" if winners["strict_verified"] else
                                    "rejected" if checked else "not_checked")
            checks[row["strict_review"]] += 1
        for kind, hit in winners.items():
            if hit is None:
                continue
            key = hit["key"]
            dest = folder/f"best_{kind}"
            shutil.copytree(folder/"good"/key, dest, dirs_exist_ok=True)
            if kind in ("verified", "strict_verified"):
                shutil.copytree(folder/"verified"/key, dest, dirs_exist_ok=True)
            minima[kind].append(dict(records[key], path=str(dest.relative_to(root))))
            db["barrier"].setdefault(name, {})[kind] = hit["ts_eV"]
            row[f"best_{kind}_eV"] = hit["ts_eV"]
    summary["quality_coverage"] = {kind: len(rows) for kind, rows in minima.items()}
    _write(results/"quality.json", dict(reactions=summary.get("reactions", len(summary.get("jobs", []))),
                                        coverage=summary["quality_coverage"], verified_review=checks))
    for kind, rows in minima.items():
        table(results/f"best_{kind}_ts.csv", rows, fields)
        path = results/f"all_best_{kind}_ts.arc"
        with path.with_suffix(".tmp").open("w") as out:
            out.write("!BIOSYM archive 2\nPBC=ON\n")
            for entry in rows:
                lines = (root/entry["path"]/"TSstr.arc").read_text().splitlines(True)
                out.writelines(lines[2:])
        path.with_suffix(".tmp").replace(path)
    table(results/"timing.csv", timings,
          "name type total generation relaxation classification pairing final_and_pairing endpoints_and_pairing search")
    table(results/"all_saddles.csv", all_hits, fields)
    table(results/"reactions.csv", [dict(r, **r.get("counts", {})) for r in summary.get("jobs", [])],
          "name type state delta_eV missing reason pairs attempts max_pairs target_kind target_count good_groups verified_groups target_met stop_reason good verified matched best_good_eV best_verified_eV seconds error strict_verified strict_verified_groups best_strict_verified_eV strict_review")
    _write(root/"energy_database.json", db)
    return db
