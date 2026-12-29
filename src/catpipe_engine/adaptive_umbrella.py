"""Budgeted umbrella refinement. Report sampling diagnostics, never an automatic barrier."""
import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .free_energy import wham


@dataclass(frozen=True)
class Refinement:
    max_rounds: int = 3
    max_added: int = 33
    min_overlap: float = .10
    half_overlap: float = .05
    drift_tol: float = .10
    tail_width: float = .5
    plateau_tol: float = .03
    max_end: float | None = None
    bins: int = 160
    max_rise: float = 1.5

    def validate(self, end):
        for value, low in [(self.max_rounds, 0), (self.max_added, 0), (self.bins, 4)]:
            if type(value) is not int or value < low:
                raise ValueError("Invalid refinement budget or bin count")
        if not all(np.isfinite(x) and x > 0 for x in
                   (self.min_overlap, self.half_overlap, self.drift_tol,
                    self.tail_width, self.plateau_tol, self.max_rise)):
            raise ValueError("Expected positive finite refinement controls")
        if max(self.min_overlap, self.half_overlap) > 1:
            raise ValueError("Overlap fractions cannot exceed one")
        if self.max_end is not None and (not np.isfinite(self.max_end) or self.max_end < end):
            raise ValueError("max_end must cover the initial range")


def _state_data(batch):
    centers = np.asarray(batch["centers"], float)
    prod = batch["records"][int(batch["equil"])+1:]
    if (centers.ndim != 1 or len(centers) < 2 or np.any(np.diff(centers) <= 0)
            or prod.ndim != 3 or prod.shape[1:] != (len(centers), 7)
            or len(prod) < 4 or not np.isfinite(prod).all()):
        raise ValueError("Invalid umbrella batch or insufficient production steps")
    return centers, np.full_like(centers, float(batch["spring"])), prod.transpose(1,0,2)


def assess(batches, controls):
    """Use per-state samples and equal counts. All batches must share the physical system."""
    centers, springs, prod = zip(*map(_state_data, batches))
    controls.validate(centers[0][-1])
    temp = float(batches[0]["temperature"])
    if any(float(b["temperature"]) != temp for b in batches):
        raise ValueError("Temperature mismatch")
    if len({p.shape[1] for p in prod}) != 1:
        raise ValueError("Need equal production counts in every window")
    q = np.concatenate(centers)
    k = np.concatenate(springs)
    # Equal centers can have different springs. Use a deterministic tie-break.
    order = np.lexsort((k, q.round(10)))
    q, k = q[order].round(10), k[order]
    rows = np.concatenate(prod)[order]
    z = rows[:,:,0]
    fits = [wham(block, q, k, temp, controls.bins)
            for block in (z, *np.array_split(z, 2, axis=1))]
    overlaps = np.array([w["overlap"] for w in fits])
    ratio = np.minimum(overlaps[0]/controls.min_overlap,
                       overlaps[1:].min(axis=0)/controls.half_overlap)
    weak = [dict(left_A=float(q[i]), right_A=float(q[i+1]),
                 overlap=overlaps[:,i].tolist())
            for i in np.argsort(ratio, kind="stable") if ratio[i] < 1]
    # Compare WHAM fits at common physical coordinates rather than bin indices.
    # Never extrapolate or interpolate across unoccupied bins.
    grid = np.unique(q)
    curves = []
    for w in fits:
        y = np.interp(grid, w["grid"], w["pmf"], left=np.nan, right=np.nan)
        covered = (w["grid"] >= q[0]) & (w["grid"] <= q[-1])
        if not covered.any() or not np.isfinite(w["pmf"][covered]).all():
            y[:] = np.nan
        curves.append(y-y[0])
    full, early, late = curves
    valid = bool(np.isfinite(curves).all())
    drift = float(abs(early-late).max()) if valid else None
    tail = grid >= grid[-1]-controls.tail_width-1e-9
    span = None
    if (grid[-1]-grid[0] >= controls.tail_width-1e-9 and tail.sum() >= 3
            and np.isfinite(full).all()):
        span = float(np.ptp(full[tail]))
    tail_cn = float(rows[q == q[-1],:,1].mean())
    issues = []
    zero_exchanges = []
    for i, batch in enumerate(batches):
        if "exchange" in batch:
            attempts, accepted = batch["exchange"]
            zero_exchanges.extend([i,int(j)] for j in np.flatnonzero(
                (attempts > 0) & (accepted == 0)))
    if rows[:,:,3].max() > controls.max_rise:
        issues.append("metal_lift")
    if zero_exchanges:
        issues.append("exchange_blocked")
    if weak:
        issues.append("weak_overlap")
    if not all(w["solved"] for w in fits):
        issues.append("wham_failed")
    elif not valid:
        issues.append("incomplete_support")
    if drift is not None and drift > controls.drift_tol:
        issues.append("split_drift")
    if span is None or span > controls.plateau_tol or tail_cn > .1:
        issues.append("no_plateau")
    if len(z[0]) < 100:
        issues.append("short_production")
    report = dict(states=len(q), end_A=float(q[-1]), start_A=float(q[0]),
                  overlaps_min=overlaps.min(axis=1).tolist(), weak_pairs=weak,
                  solved=[w["solved"] for w in fits], max_split_drift_eV=drift,
                  endpoint_eV=[float(y[-1]) if np.isfinite(y).all() else None for y in curves],
                  plateau_span_eV=span, end_mean_cn=tail_cn, issues=issues,
                  max_metal_rise_A=float(rows[:,:,3].max()), zero_exchanges=zero_exchanges,
                  diagnostics_passed=not issues,
                  barrier_convergence_assessed=False)
    table = np.column_stack((q[:-1],q[1:],k[:-1],k[1:],overlaps.T))
    return report, table, np.column_stack((grid,full,early,late)), fits


def propose(report, controls, base_spacing, spring, added, previous):
    """One contiguous exchange ladder per round, targeting the weakest connection first."""
    if report["diagnostics_passed"]:
        return None, "diagnostics_passed"
    if "metal_lift" in report.get("issues", ()):
        return None, "inspect_surface"
    remaining = controls.max_added-added
    if len(previous) >= controls.max_rounds or remaining < 2:
        return None, "budget_exhausted"
    low, high = report["start_A"], report["end_A"]
    if report["weak_pairs"]:
        pair = report["weak_pairs"][0]
        mid = (pair["left_A"]+pair["right_A"])/2
        repeats = sum(p["reason"]=="weak_overlap" and p["centers"][0]<=mid<=p["centers"][-1]
                      for p in previous)
        spacing = base_spacing/(2**(1+repeats))
        n = min(11, remaining, int(np.floor((high-low)/spacing+1e-7))+1)
        left = np.clip(mid-spacing*(n-1)/2,low,high-spacing*(n-1))
        centers = left+np.arange(n)*spacing
        stiffness = spring*2.75*(2**repeats)
        reason = "weak_overlap"
    elif "wham_failed" in report["issues"] or "incomplete_support" in report["issues"]:
        return None, "inspect_histograms"
    elif {"short_production", "split_drift", "exchange_blocked"}.intersection(report["issues"]):
        return None, "increase_sampling"
    elif controls.max_end is not None and controls.max_end > high+1.e-8:
        # Anchor the extension to the previous tail, with a fresh seed.
        n = min(10, remaining-1, int(np.ceil((controls.max_end-high)/base_spacing-1.e-8)))
        if n < 1:
            return None, "range_limit"
        centers = np.linspace(high,min(controls.max_end,high+n*base_spacing),n+1)
        stiffness = spring
        reason = "extend_tail"
    else:
        return None, "range_limit"
    if np.any(np.diff(centers.round(10)) <= 0):
        return None, "spacing_limit"
    return dict(centers=centers.round(10).tolist(),spring=float(stiffness),reason=reason), None


def _json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def _digest(value):
    if isinstance(value, np.ndarray):
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported setting {type(value).__name__}")


@contextmanager
def _locked_run(folder, resume, settings):
    import fcntl
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
    if resume and not (folder/"settings.json").is_file():
        raise ValueError("No adaptive settings for resume")
    with (folder/".lock").open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = json.loads(json.dumps(settings, default=_digest, allow_nan=False))
        if resume:
            if json.loads((folder/"settings.json").read_text()) != signature:
                raise ValueError("Adaptive settings, model or input changed")
        else:
            _json(folder/"settings.json", signature)
        yield


def _round(engine, atoms, run, plan, options):
    run.mkdir(exist_ok=True)
    path = run/"plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError(f"Incompatible saved window plan in {run}")
    _json(path, plan)
    raw = run/"raw.npz"
    keys = ("centers","spring","temperature","equil","records","exchange","native_s")
    if raw.is_file():
        with np.load(raw,allow_pickle=False) as data:
            optional = ("contacts", "anchors", "bond_pairs", "bond_lengths")
            result = {k:data[k] for k in (*keys,*optional) if k in data}
        if (not np.array_equal(result["centers"],plan["centers"])
                or result["spring"]!=plan["spring"]
                or result["temperature"]!=options.get("temperature",300.)
                or result["equil"]!=options.get("equil",1000)
                or len(result["records"])!=int(result["equil"])+options["steps"]+1):
            raise ValueError(f"Unexpected saved trajectory in {run}")
        print(f"reusing {raw}",flush=True)
    else:
        args = {k:v for k,v in plan.items() if k!="reason"}
        result = engine.enhanced_sample(atoms,method="umbrella",**args,**options)
        tmp = run/"raw.tmp"
        with tmp.open("wb") as handle:
            np.savez(handle, **result)
        tmp.replace(raw)
    if "contacts" in result or "bond_lengths" in result:
        from .enhanced import save_monitors
        save_monitors(result, run)
    return {k:result[k] for k in keys}


def adaptive_umbrella(engine, atoms, folder, *, centers, controls=Refinement(), resume=False,
                      spring=8., swap=50, seed=42, metadata=None, **options):
    """Start a new run. Retain every batch and analysis, even on a budget stop."""
    centers = np.asarray(centers, float)
    if (centers.ndim != 1 or len(centers)<2 or not np.isfinite(centers).all()
            or centers[0]<=0 or np.any(np.diff(centers)<=0)
            or not np.allclose(np.diff(centers), centers[1]-centers[0])
            or type(options.get("steps")) is not int or options["steps"]<4):
        raise ValueError("Use uniform increasing positive centers and at least four steps")
    controls.validate(centers[-1])
    folder = Path(folder)
    if type(seed) is not int or not 0 <= seed < 2**63 or type(swap) is not int or swap < 0:
        raise ValueError("Invalid seed or exchange interval")
    settings = dict(metadata=metadata or {}, controls=asdict(controls), options=options,
                    centers=centers.tolist(), spring=spring, swap=swap, seed=seed)
    if atoms is not None:
        if controls.max_end is not None and atoms.pbc[2]:
            half = .5 / np.linalg.norm(np.linalg.inv(atoms.cell)[:,2])
            if controls.max_end >= half:
                raise ValueError("max_end reaches a periodic image, increase slab vacuum")
        from .constraints import selection, height_limit
        fixed, _ = selection(atoms, options.get("fixed_indices",()), options.get("active_indices"),
                             height_limit(options.get("fix_below"),None,options.get("fix_mode")))
        settings.update(positions=atoms.positions, numbers=atoms.numbers, pbc=atoms.pbc,
                        masses=atoms.get_masses(), cell=np.asarray(atoms.cell), fixed=fixed)
    if hasattr(engine, "model_path"):
        d3 = engine.dispersion
        settings.update(model_sha256=hashlib.sha256(Path(engine.model_path).read_bytes()).hexdigest(),
                        dispersion=None if d3 is None else [d3.xc,d3.damping])
    with _locked_run(folder,resume,settings):
        return _run(engine,atoms,folder,centers,controls,spring,swap,seed,options)


def _run(engine, atoms, folder, centers, controls, spring, swap, seed, options):
    base = float(centers[1]-centers[0])
    batches, plans = [], []
    added = 0
    plan = dict(centers=centers.tolist(), spring=spring, reason="initial")
    while True:
        i = len(batches)
        run = folder/f"round_{i:02d}"
        plan.update(seed=(seed+i) % 2**63, swap=max(1,swap//2) if i and swap else swap)
        print(f"round {i}: {plan['reason']}, {len(plan['centers'])} windows, "
              f"{plan['centers'][0]:.4f} to {plan['centers'][-1]:.4f} Å", flush=True)
        result = _round(engine,atoms,run,plan,options)
        options.pop("initial",None)
        batches.append(result)
        report, pairs, curves, fits = assess(batches, controls)
        for name, fit in zip(("all","early","late"), fits):
            np.savez(run/f"wham_{name}.npz", **fit)
        np.savetxt(run/"overlap.csv",pairs,delimiter=",",comments="",
                   header="left_A,right_A,k_left,k_right,all,early,late")
        np.savetxt(run/"profile.csv",curves,delimiter=",",comments="",
                   header="height_A,all_eV,early_eV,late_eV")
        plan, stop = propose(report,controls,base,spring,added,plans)
        report.update(round=i,added_windows=added,stop=stop,next_batch=plan,
                      batch_seconds=float(result["native_s"]))
        _json(run/"summary.json",report)
        _json(folder/"summary.json",report)
        print(f"round {i}: {report['issues']}, stop={stop}",flush=True)
        if plan is None:
            return report
        plans.append(plan)
        added += len(plan["centers"])
