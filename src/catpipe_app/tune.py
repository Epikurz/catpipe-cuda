"""Short, non-production GPU trials for one HPNN2 or TurboMACE reaction project."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import math

from . import project


def candidates(limit, first=1):
    """Geometric grid including the actual upper bound."""
    if min(limit, first) < 1:
        raise ValueError("Batch bounds must be positive")
    values = {limit}
    while first < limit:
        values.add(first)
        first *= 2
    return sorted(values)


def best(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    if not valid:
        raise RuntimeError("No valid GPU trial. Reduce the batch limit or release GPU memory")
    fastest = min(r["ms_per_item"] for r in valid)
    return min((r for r in valid if r["ms_per_item"] <= fastest*1.03), key=lambda r: r["batch"])


def samples(p, root, engine):
    """Build representative adsorbates with the project's actual mask and atom order."""
    import numpy as np
    from ase.io import write
    from ase.constraints import FixAtoms
    from catpipe_engine._chem import ADS
    from catpipe_engine._chem.is_generator import ads_generator
    from catpipe_engine.campaign import controls
    from catpipe_engine.catpipe_output import _candidate_atoms
    from catpipe_engine.constraints import height_limit, selection
    from catpipe_engine.dissociation import _generate, MissingReactant
    from catpipe_engine.ordering import order_atoms
    from catpipe_engine.workflow import _slab_constraints

    slab = p.atoms.copy()
    opts = controls(p.plan)
    mask, _ = selection(slab, opts["fixed_indices"], opts["active_indices"],
                        height_limit(opts["fix_below"], None, opts["fix_mode"]), allow_frozen=True)
    slab.set_constraint(FixAtoms(mask=mask))
    slab, _ = order_atoms(slab)
    fixed = slab.constraints[0].get_indices() if slab.constraints else []
    source = root/"surface.vasp"
    write(source, slab, format="vasp", direct=True, ignore_constraints=True)
    from catpipe_engine.surface import surface_carbons
    bare = [slab.copy()]
    if p.plan.get("surface_vacancies", True) and 6 in slab.numbers:
        bare.extend(slab[np.arange(len(slab)) != i] for i in surface_carbons(slab, source))
    relaxed = engine.optimize([slab], steps=min(opts["steps"], 20), fmax=opts["fmax"], batch_size=1)
    slab.positions[:] = relaxed[0].positions
    write(source, slab, format="vasp", direct=True, ignore_constraints=True)
    db = json.loads(ADS.read_text())
    factor = p.plan.get("overlap_factor", .7)
    reactants = {t["left"][0]:t for t in p.tasks if t["type"] == "dissociate"}
    names = sorted(p.species, key=lambda n: (n in reactants, len(db[n])), reverse=True)
    for name in names:
        gen = ads_generator(str(source), name, str(ADS), str(root),
                            mask=p.plan.get("is_region", "auto"), symprec=p.plan.get("symprec", .001),
                            fixed_indices=fixed, overlap_factor=factor, geometry_device="cpu")
        if not gen.ads_stru:
            continue
        held, _ = _slab_constraints(gen, fixed, None)
        frames = []
        for raw in gen.ads_stru[:256]:
            frame = _candidate_atoms(raw)
            frame.set_constraint(FixAtoms(indices=held))
            frames.append(order_atoms(frame)[0])
        from catpipe_engine.migration import adsorbate_ids
        ids = adsorbate_ids(frames[0], slab)
        finals = []
        if name in reactants:
            try:
                finals, _ = _generate(frames[0], name, reactants[name]["right"], db,
                                      None, factor, geometry_device="cpu")
            except MissingReactant:
                pass
        return name, frames, finals, ids, bare
    raise ValueError("No adsorbate candidates on this slab. Check surface and adsorption region")


def sweep(engine, p, args, source):
    import torch
    import numpy as np
    from catpipe_engine.campaign import options
    from catpipe_engine.workflow import ts_controls
    from catpipe_engine.auto_ts import _dimer_settings

    name, frames, finals, ids, bare = source
    from catpipe_engine import batch_policy
    hp = p.backend == "hpnn2"
    dev = engine.device
    a = frames[0]
    engine.calculate(a)
    torch.cuda.synchronize(dev)
    free, total = torch.cuda.mem_get_info(dev)
    # Conservative initial bound, then measure actual candidates with memory checks.
    n = len(a)
    cap = min(args.max_batch, getattr(engine, "system_limit", None) or args.max_batch,
              max(1, free // (2*512*1024*n)))
    if hp:
        cap = min(cap, 64)
    report = dict(backend=p.backend, gpu=torch.cuda.get_device_name(dev), device=str(dev), free_MiB=free//2**20,
                  total_MiB=total//2**20, model=str(p.model), slab=str(p.slab),
                  d3=p.plan.get("with_D3", True), d3_backend=getattr(engine.dispersion, "backend", None),
                  species=name, atoms=n, adsorbate_atoms=len(ids), is_samples=len(frames),
                  fs_samples=len(finals), max_frames=cap, reactions=len(p.tasks),
                  repeats=args.repeats, trials={}, selected={}, schedule={},
                  original_batch=p.batch_size, max_paths=args.max_paths, max_batch=args.max_batch,
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
    print(f"{report['gpu']} | {name} | {n} atoms | {free//2**20} MiB free | cap {cap}", flush=True)

    def measure(stage, grid, count, run, unit="frames"):
        rows = report["trials"][stage] = []
        if hp:
            grid = sorted(set([1, *grid] + ([48] if max(grid) >= 48 else [])))
        for batch in grid:
            if hp:
                batch_policy.release(engine)
                baseline = torch.cuda.memory_reserved(dev)
                available = torch.cuda.mem_get_info(dev)[0]
                if rows and available - total//5 < rows[-1]["peak_bytes"] * batch / rows[-1]["batch"]:
                    rows.append(dict(batch=batch, status="memory_guard"))
                    break
            work = count(batch) if callable(count) else count
            row = dict(batch=batch, items=work, unit=unit, blocks=math.ceil(work/batch))
            rows.append(row)
            try:
                torch.cuda.reset_peak_memory_stats(dev)
                times = []
                for repeat in range(args.repeats + 1):
                    torch.cuda.synchronize(dev)
                    start = perf_counter()
                    run(batch)
                    torch.cuda.synchronize(dev)
                    if repeat:
                        times.append((perf_counter()-start)*1000)
                remaining = torch.cuda.mem_get_info(dev)[0]
                row.update(status="ok", samples_ms=times, ms_per_item=median(times)/work,
                           free_after_MiB=remaining//2**20,
                           torch_peak_MiB=torch.cuda.max_memory_reserved(dev)//2**20)
                print(f"  {stage:20} {batch:4}  {median(times):8.2f} ms  {work} {unit}", flush=True)
                if hp:
                    row["peak_bytes"] = max(0, torch.cuda.max_memory_reserved(dev) - baseline)
                if remaining < (total//5 if hp else min(total//8, free//3)):
                    row["status"] = "low_memory"
                    break
            except RuntimeError as exc:
                if not batch_policy.oom(exc) and (hp or "out of memory" not in str(exc).lower()):
                    raise
                row.update(status="oom")
                if not hp:
                    torch.cuda.empty_cache()
                break
        if hp:
            batch_policy.release(engine)
        if hp and rows[0]["status"] == "low_memory":
            # The smallest possible batch ran. No further reduction is possible.
            report.setdefault("reserve_unmet", []).append(stage)
            winner = rows[0]
        else:
            winner = best(rows)
        if hp and stage != "parallel_reactions":
            kind = {"neb_batch":"neb", "dimer_slots":"dimer", "freq_batch":"freq",
                    "full_freq_batch":"freq"}.get(stage, "relax")
            cost = math.ceil(winner["peak_bytes"] / (winner["batch"] * n))
            costs = report.setdefault("bytes_per_atom", {})
            costs[kind] = max(costs.get(kind, 0), cost)
        report["selected"][stage] = winner["batch"]
        report["schedule"][stage] = {k: winner[k] for k in ("batch", "items", "blocks", "unit")}
        return winner["batch"]

    def copies(pool, size):
        result = []
        for i in range(size):
            x = pool[i % len(pool)].copy()
            x.positions[ids, 2] += .002 * ((i // len(pool)) % 9)
            result.append(x)
        return result

    def relaxation(stage, pool, size, steps, tol):
        work = copies(pool, size)
        limit = min(size, cap)
        grid = candidates(limit, min(16, max(1, limit//4)))
        if hp:
            grid = candidates(limit)
        original = p.plan.get("performance", {}).get(stage, p.batch_size)
        if isinstance(original, int) and grid[0] <= original <= limit:
            grid = sorted(set(grid + [original]))
        winner = measure(stage, grid, size,
                         lambda b: engine.optimize(work, batch_size=b, fmax=tol, steps=steps))
        # Short runs overvalue the last force call and ignore LBFGS queue refill.
        # Recheck the top two FS sizes as well as the current setting if tested.
        if not hp and stage == "fs_batch" and p.plan.get("steps", 500) > steps:
            valid = sorted((r for r in report["trials"][stage] if r["status"] == "ok"),
                           key=lambda r: r["ms_per_item"])
            finalists = {r["batch"] for r in valid[:2]}
            if any(r["batch"] == original for r in valid):
                finalists.add(original)
            if len(finalists) > 1:
                depth = min(64, p.plan.get("steps", 500))
                report["fs_screen"] = report["trials"].pop(stage)
                report["fs_steps"] = depth
                winner = measure(stage, sorted(finalists), size,
                                 lambda b: engine.optimize(work, batch_size=b, fmax=tol, steps=depth))
        return winner

    opt_steps = min(6, p.plan.get("steps", 500))
    opt_tol = p.plan.get("ftol_opt", .05)
    measure("surface_batch", candidates(min(len(bare), cap)), len(bare),
            lambda b: engine.optimize(bare, batch_size=b, steps=opt_steps, fmax=opt_tol))
    size = cap if p.plan.get("batch_is") else len(frames)
    relaxation("is_batch", frames, cap if hp else size,
               opt_steps, opt_tol)
    if not p.tasks or getattr(args, "stage", None) == "prepare":
        return report
    if any(t["type"] in ("dissociate", "transfer") for t in p.tasks):
        # Keep the workload independent of the largest batch to avoid favoring
        # a single exactly full chunk. Use up to three productive IS sites.
        sites = min(3, p.plan.get("max_is", 20) or 3)
        size = min(512, len(finals or frames) * sites)
        if p.plan.get("max_fs_num"):
            size = min(size, p.plan["max_fs_num"])
        if p.plan.get("batch_fs"):
            size = max(cap, size)
        relaxation("fs_batch", finals or frames, cap if hp else size, opt_steps, opt_tol)
        report["fs_source"] = "generated" if finals else "IS proxy"
    if getattr(args, "stage", None) == "filter":
        return report
    task = next((t for t in p.tasks if t["left"][0] == name), p.tasks[0])
    cfg = options(p.plan, task)
    report["representative_task"] = task["name"]
    ts = ts_controls(cfg["ts_profile"], cfg["ts_options"])
    images = ts.get("n_images") or ts.get("min_images", 3)
    paths = min(args.max_paths, len(p.tasks), cap)
    # Use short displaced paths to exercise the real solvers without claiming a saddle.
    starts = copies(frames, paths)
    ends = [x.copy() for x in starts]
    for x in ends:
        x.positions[ids, 2] += .35
    preds = engine.calculate_batch(starts+ends, batch_size=1 if hp else min(cap, 8))
    energies = [(preds[i].energy, preds[i+paths].energy) for i in range(paths)]
    report.update(images=images, representative_profile=cfg["ts_profile"], path_sample="vertical displacement 0.35 A, not a TS",
                  opt_steps=opt_steps)
    def bands(k, batch):
        return engine.neb_batch(list(zip(starts[:k], ends[:k])), n_images=images,
                                steps=4, climb_after=2, batch_size=batch,
                                interpolation="linear", _endpoint_energies=energies[:k])
    parallel = not ts.get("dynamic", True) and ts.get("neb_parallel", True)
    if parallel:
        width = measure("parallel_reactions", candidates(paths, 2 if paths > 2 else 1), lambda k: k,
                        lambda k: bands(k, min(cap, k*images)), "paths")
    else:
        width = min(paths, p.plan.get("parallel_reactions", 1))
    if parallel:
        report["schedule"]["parallel_reactions"].update(
            items=len(p.tasks), blocks=math.ceil(len(p.tasks)/width))
    m = width if parallel else 1
    measure("neb_batch", candidates(min(cap, m*images), max(1, m*images//4)),
            m*images, lambda b: bands(m, b))
    if ts.get("retry", "off") != "off":
        count = m * ts.get("retry_images", 5)
        batch = report["selected"]["neb_batch"]
        report["schedule"]["retry_neb_upper"] = dict(batch=batch, items=count,
                                                       blocks=math.ceil(count/batch), unit="frames")
    relaxation("endpoint_batch", starts[:width]+ends[:width], 2*width, 4,
               ts.get("endpoint_fmax", .02))
    modes = []
    for frame in starts[:width]:
        mode = np.zeros_like(frame.positions)
        mode[ids[0], 2] = 1.
        modes.append(mode)
    measure("dimer_slots", candidates(width, max(1,width//4)), width,
            lambda b: engine.dimer_batch(starts[:width], modes, steps=2, batch_size=b,
                                         **_dimer_settings(ts.get("dimer_profile", "classic"))), "paths")
    local = ids
    if task["type"] == "diffuse":
        from catpipe_engine.ts_rules import diffusion_indices
        from catpipe_engine.constraints import selection
        local = np.intersect1d(diffusion_indices(a, ids), selection(a)[1])
    measure("freq_batch", candidates(min(cap, 6*len(local)), 4), 6*len(local),
            lambda b: engine.frequency(a, active_indices=local, batch_size=b))
    if ts.get("full_check", True):
        from catpipe_engine.constraints import selection
        free_ids = selection(a)[1]
        measure("full_freq_batch", candidates(min(cap, 6*len(free_ids)), 8), 6*len(free_ids),
                lambda b: engine.frequency(a, active_indices=free_ids, batch_size=b))
    if ts.get("verify", True) or ts.get("connect", False):
        relaxation("downhill_batch", ends[:width]+starts[:width], 2*width, 5, .02)
    return report


def calibrate(engine, p, args):
    from catpipe_engine import batch_policy
    start = perf_counter()
    hp = p.backend == "hpnn2"
    if hp:
        engine._tuning = True
    try:
        with TemporaryDirectory() as tmp:
            report = sweep(engine, p, args, samples(p, Path(tmp), engine))
    finally:
        if hp:
            engine._tuning = False
            batch_policy.release(engine)
    report["elapsed_s"] = perf_counter() - start
    return report


def automatic(p, engine, stage):
    from types import SimpleNamespace
    args = SimpleNamespace(max_batch=64, max_paths=p.plan.get("parallel_reactions", 1),
                           repeats=1, stage=stage)
    report = calibrate(engine, p, args)
    report["effective"] = {**report["selected"], **p.plan.get("performance", {})}
    engine._auto_report = report
    engine._batch_bytes = report["bytes_per_atom"]
    engine.batch_size = report["selected"]["is_batch"]
    print("HPNN2 calibrated", report["selected"], flush=True)


def run(p, args):
    if p.backend not in ("turbomace", "hpnn2"):
        raise ValueError("GPU tuning currently requires a TurboMACE or HPNN2 project")
    if not (1 <= args.max_batch <= 4096 and 1 <= args.max_paths <= 128 and 1 <= args.repeats <= 20):
        raise ValueError("Expected max-batch 1..4096, max-paths 1..128, repeats 1..20")
    path = args.config.resolve()
    dest = path.with_name(path.stem+".tuned.toml")
    log = dest.with_suffix(".json")
    if dest.exists() or log.exists() or dest.is_symlink() or log.is_symlink():
        raise FileExistsError(f"Existing tuning output: {dest} or {log}")
    engine = project.campaign_engine(p, "search")
    report = calibrate(engine, p, args)
    save(path, dest, log, report)


def save(path, dest, log, report):
    from .menu import encode_toml
    data = project.config(path)
    selected = dict(report["selected"])
    if report.get("backend") == "hpnn2":
        data.setdefault("calculator", {})["batch_size"] = selected["is_batch"]
    if "parallel_reactions" in selected:
        data.setdefault("search", {})["parallel_reactions"] = selected.pop("parallel_reactions")
    data.setdefault("performance", {}).update(selected)
    output = project.output_path(path, data)
    target = output.with_name(output.name+"-tuned")
    i = 2
    while target.exists() or target.is_symlink():
        target = output.with_name(f"{output.name}-tuned-{i}")
        i += 1
    output_name = target.relative_to(path.parent) if target.is_relative_to(path.parent) else target
    data.setdefault("project", {})["output"] = str(output_name)
    with dest.open("x", encoding="utf-8") as stream:
        stream.write(encode_toml(data))
    try:
        project.load(dest)
        with log.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    except Exception:
        dest.unlink()
        raise
    print("Stage                batch   workload    nominal blocks")
    for key, row in report.get("schedule", {}).items():
        print(f"{key:20} {row['batch']:5} {row['items']:6} {row['unit']:6} {row['blocks']:6}")
    if "elapsed_s" in report:
        print(f"Calibration: {report['elapsed_s']:.2f} s. Sample estimates only; validate on real reactions.")
    print("Recommended:", report["selected"])
    print("Config:", dest, "\nReport:", log)
