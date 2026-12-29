"""Read-only analysis of complete or live CC network checkpoints."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from .plans import write_json
from .quality import LEVELS, grade, rank


def table(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields.split(), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: " + ".join(v) if isinstance(v, list) else v for k,v in row.items()})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(a, b):
    return None if a is None or b is None else a - b


def arc_minimum(path):
    if not path.exists():
        return None
    with path.open() as stream:
        return min(((float(line.split()[3]), i) for i, line in enumerate(
            (line for line in stream if line.lstrip().startswith("Energy")))), default=None)


def collect(roots):
    """Use the checkpoint task lists as the scope and never scan partial folders."""
    sources, tasks, species = [], {}, {}
    baseline = None
    for root in roots:
        root = Path(root).resolve()
        sig = read(root/"signature.json")
        raw = (root/"summary.json").read_bytes()
        summary = json.loads(raw)
        surface = summary["surface"]
        identity = [sig[k] for k in ("slab", "model", "dispersion", "ads", "graph")]
        identity += [surface.get("fixed_indices"), *(sig["plan"].get(k) for k in
                     ("fixbelow", "fix_mode", "active_indices", "fixed_indices"))]
        if baseline is None:
            baseline, pristine = identity, surface["energy"]
        if baseline != identity or abs(surface["energy"] - pristine) > 1e-3:
            raise ValueError(f"Incompatible slab, constraints, model or library: {root}")
        sources.append(dict(root=str(root), snapshot_sha256=hashlib.sha256(raw).hexdigest(),
                            plan_sha256=sha(root/"plan.json"), signature_sha256=sha(root/"signature.json")))
        jobs = {r["name"]:r for r in summary.get("jobs", [])}
        scope = read(root/"tasks.json")
        for name in scope["species"]:
            info = summary["species"].get(name, dict(state="pending", energy=None))
            old = species.get(name)
            if not old or old["energy"] is None or (
                    info["energy"] is not None and info["energy"] < old["energy"]):
                species[name] = dict(info, name=name, path=str(root/"species"/name/"best.arc"))
        for task in scope["tasks"]:
            name = task["name"]
            if name in tasks:
                raise ValueError(f"Duplicate reaction across inputs: {name}")
            if Path(name).name != name or task["type"] not in ("dissociate", "transfer", "diffuse"):
                raise ValueError(f"Invalid task: {name}")
            tasks[name] = task, jobs.get(name, {"state":"pending"}), root/task["type"]/name
    return pristine, sources, species, tasks


def build(roots, quality="verified"):
    if quality not in LEVELS:
        raise ValueError(f"Unknown TS quality {quality}")
    surface, sources, species, tasks = collect(roots)
    inventory, issues, structures, pairs = [], [], [], {}
    ads = {name: r["energy"] for name,r in species.items()}
    def independent(side):
        if any(ads.get(n) is None for n in side):
            return None
        return sum(ads[n] for n in side) - (len(side)-1)*surface

    for name, (task, job, folder) in tasks.items():
        if not job.get("complete") or job["state"] == "blocked":
            continue
        for side in (task["left"], task["right"]):
            if len(side) != 2:
                continue
            key = "_".join(sorted(side))
            prefix = key + ("_from_"+task["left"][0] if task["type"] == "dissociate" else "")
            path = folder/(prefix+"_recog.dmol-arc")
            hit = arc_minimum(path)
            if hit is None:
                issues.append(f"{name}: no coadsorbate reference for {key}")
                continue
            e, i = hit
            structures.append(("coadsorbate", name+"/"+key, path, i, e))
            if key not in pairs or e < pairs[key]["energy"]:
                ref = independent(side)
                pairs[key] = dict(name=key, energy=e, independent_eV=ref, shift_eV=difference(e,ref),
                                  path=str(path), frame=i+1)

    def endpoint(side):
        key = "_".join(sorted(side))
        if len(side)==2 and key in pairs:
            return pairs[key]["energy"], "coadsorbate"
        return independent(side), "monomer" if len(side)==1 else "independent"

    rows = []
    for name, (task, job, folder) in tasks.items():
        left, right = task["left"], task["right"]
        ei, ri = endpoint(left)
        ef, rf = endpoint(right)
        row = dict(name=name, type=task["type"], left=left, right=right, state=job["state"],
                   initial_eV=ei, final_eV=ef, initial_reference=ri, final_reference=rf,
                   delta_eV=difference(ef,ei), independent_delta_eV=difference(independent(right),independent(left)),
                   **{k:job.get(k) for k in ("attempts","good_groups","verified_groups","strict_verified_groups","target_met","stop_reason","seconds")})
        index = folder/"good/index.json"
        hits = []
        if job.get("complete") and job["state"] != "blocked":
            if index.is_file():
                hits = read(index)
            elif job.get("counts",{}).get("good"):
                issues.append(f"{name}: missing good index")
        for hit in hits:
            key = hit["key"]
            verified = hit["verification"]["verified"]
            base = folder/"good"/key
            path = base/"TSstr.arc"
            archived = arc_minimum(path)
            if archived is None or not (base/"freq/movie.xyz").is_file() or not (base/"MODECAR").is_file():
                issues.append(f"{name}/{key}: missing TS, MODECAR or movie")
            elif abs(archived[0] - hit["ts_eV"]) > 1e-5:
                issues.append(f"{name}/{key}: TS energy mismatch")
            if verified and not (folder/"verified"/key/"IS_TS_FS.arc").is_file():
                issues.append(f"{name}/{key}: missing downhill archive")
            inventory.append(dict(name=name, key=key, **grade(hit), path=str(path),
                                  **{k:hit.get(k) for k in ("group","segment","complete_path","ts_eV",
                                                           "imaginary_cm1","dimer_fmax","frequency_scope")}))
        for category, best in rank(hits).items():
            row[category+"_eV"] = best["ts_eV"] if best else None
            if category != quality or not best:
                continue
            key = best["key"]
            path = folder/"good"/key/"TSstr.arc"
            row.update(ts_eV=best["ts_eV"], key=key, path=str(path), verified=best["verification"]["verified"])
            structures.append(("ts",name,path,0,best["ts_eV"]))
            if row["verified"]:
                local = best["verification"].get("energies", {})
                row.update(local_forward_eV=local.get("barrier_eV"), local_reverse_eV=local.get("reverse_barrier_eV"))
                for ix, label in [(0,"initial"),(2,"final")]:
                    structures.append((label,name,folder/"verified"/key/"IS_TS_FS.arc",ix,local.get(label+"_eV")))
        ts = row.get("ts_eV")
        if task["type"]=="diffuse":
            row["migration_eV"] = difference(ts,ei)
        else:
            row.update(forward_eV=difference(ts,ei),reverse_eV=difference(ts,ef))
            if any(v is not None and v < -.001 for v in [row["forward_eV"],row["reverse_eV"]]):
                issues.append(f"{name}: negative reference barrier")
        rows.append(row)
    for name, r in species.items():
        if r["energy"] is not None:
            structures.append(("adsorbate",name,Path(r["path"]),0,r["energy"]))
    slab_dir = Path(sources[0]["root"])/"surface"
    structures.append(("surface","pristine",slab_dir/"surface.arc",0,surface))
    if (slab_dir/"status.json").exists():
        for vacancy in read(slab_dir/"status.json").get("vacancies", []):
            structures.append(("vacancy","vacancy_"+str(vacancy["input_index"]),slab_dir/"surface.arc",
                               vacancy["frame"]-1,vacancy["energy"]))
    graph = dict(quality=quality, surface_eV=surface, species_eV=ads, pairs=pairs, reactions=rows)
    return graph, sources, species, inventory, issues, structures


def structure_db(out, structures, issues):
    from ase.db import connect
    from ase.io import read as read_atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    with connect(str(out/"structures.db")) as db:
        for kind, name, path, index, energy in structures:
            if not path.is_file():
                issues.append(f"{name}: missing {path}")
                continue
            atoms = read_atoms(path, index=index, format="dmol-arc")
            if energy is not None:
                atoms.calc = SinglePointCalculator(atoms, energy=energy)
            db.write(atoms, category=kind, label=name, data=dict(source=str(path),frame=index+1))


FIELDS = ("name type left right state good_eV verified_eV strict_verified_eV ts_eV initial_eV final_eV delta_eV "
          "forward_eV reverse_eV migration_eV independent_delta_eV initial_reference final_reference "
          "local_forward_eV local_reverse_eV attempts good_groups verified_groups strict_verified_groups target_met stop_reason seconds key path")


def oneclick(roots, out, quality, queries, depth, limit, db=True):
    from .routes import paths, overview
    graph, sources, species, inventory, issues, structures = build(roots, quality)
    out.mkdir(parents=True)
    rows = graph["reactions"]
    table(out/"reaction_results.csv", rows, FIELDS)
    for filename, kind in [("transfer_results","transfer"), ("migration_summary","diffuse")]:
        table(out/(filename+".csv"), (r for r in rows if r["type"]==kind), FIELDS)
    table(out/"species.csv", species.values(), "name state energy candidates converged clean recognized path")
    table(out/"coadsorption.csv", graph["pairs"].values(), "name energy independent_eV shift_eV frame path")
    table(out/"ts_inventory.csv", inventory,
          "name key group verified strict_verified strict_status quality segment complete_path ts_eV imaginary_cm1 dimer_fmax frequency_scope path")
    water = []
    for row in rows:
        for side, direction in (("right","forward"),("left","reverse")):
            if "H2O" in row[side] and row["type"]!="diffuse":
                water.append(dict(row,direction=direction,barrier_eV=row[direction+"_eV"]))
    table(out/"water_formation_reactions.csv", water, "direction barrier_eV "+FIELDS)
    write_json(out/"reaction_graph.json", graph)
    scope = {}
    for source in sources:
        for task in read(Path(source["root"])/"tasks.json")["tasks"]:
            scope.setdefault(task["type"], []).append(task.get("raw", {"name":task["name"]}))
    write_json(out/"reactions.json",scope)
    write_json(out/"energy_database.json",dict(
        surface=dict(pristine=graph["surface_eV"],
                     vacancy=[e for kind,_,_,_,e in structures if kind=="vacancy"]),
        ads=graph["species_eV"], coads={k:v["energy"] for k,v in graph["pairs"].items()},
        barrier={r["name"]:{q:r[q+"_eV"] for q in ("good","verified") if r[q+"_eV"] is not None}
                 for r in rows if r["good_eV"] is not None}))
    if db:
        structure_db(out, structures, issues)
    write_json(out/"result_audit.json", issues)
    manifest = dict(sources=sources, quality=quality, species=len(species), tasks=len(rows),
                    states=Counter(r["state"] for r in rows), selected_ts=sum("ts_eV" in r for r in rows),
                    hits=len(inventory), warnings=len(issues), depth=depth, max_states=limit, queries=queries)
    results = paths(graph, queries, depth, limit, out)
    overview(out, graph, manifest, results)
    write_json(out/"analysis_manifest.json",manifest)
    return manifest
