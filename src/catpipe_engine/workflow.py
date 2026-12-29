"""Single-reaction dissociation with one resident Engine."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ._chem import ADS, GRAPH
from .ts_rules import write_arc
from .geometry import fingerprints
from .parallel_ts import cooperative, SharedReply
from .verification import archive_hit, write_indexes


def _ts_window(profile, window):
    if window is not None:
        return window
    return {"adaptive": 9, "co-fast": 3}.get(profile, 1)


def ts_controls(profile, overrides=None):
    """Return a fresh set of Auto-TS controls. Explicit overrides take precedence."""
    if profile not in ("default","co-screen","co-fast","adaptive"):
        raise ValueError("Expected default, co-screen, co-fast or adaptive TS profile")
    options = dict(full_check=False)
    if profile=="co-screen":
        options.update(endpoint_fmax=.05,n_images=3,max_images=7,neb_steps=90)
    if profile in ("co-fast","adaptive"):
        options.update(endpoint_fmax=.05, n_images=3, max_images=3, dynamic=False,
                       neb_steps=30, climb_after=10, handoff_fmax=1.5, segment_steps=20)
    if profile == "adaptive":
        options.update(retry="auto", dimer_steps=100, dimer_profile="fast")
    options.update(overrides or {})
    if options.get("mass_weighted_screen") is None:
        options["mass_weighted_screen"] = bool(options.get("verify", True))
    if "dimer_profile" in options:
        from .auto_ts import _dimer_settings
        _dimer_settings(options["dimer_profile"])
    if options.get("n_images") is not None:
        n = options["n_images"]
        if type(n) is not int or not 1 <= n <= 10000:
            raise ValueError("Expected 1 to 10000 internal images")
        if n < 3 and "min_images" not in (overrides or {}):
            options["min_images"] = n
        if n > options.get("max_images", 9) and "max_images" not in (overrides or {}):
            options["max_images"] = n
    return options


@dataclass
class DissociationRun:
    report: dict
    initial: object = None
    final: object = None
    selected: object = None

    @property
    def verified_hits(self):
        return [h for h in self.report.get("dissociation_hits",[]) if h.get("verified")]

    @property
    def good(self):
        return self.report["status"] == "good"


def _counts(out):
    return dict(candidates=len(out.frames), converged=sum(bool(x.converged) for x in out.results),
                clean=len(out.indices["clean"]), recognized=len(out.indices["recog"]))


def _json_default(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


def _archive(result, root):
    if result.segments:
        for i, child in enumerate(result.segments):
            folder = root/f"segment_{i:02d}"
            folder.mkdir()
            _archive(child, folder)
        return
    band = result.neb
    info = result.report
    if "reaction" in info:
        fixed = sorted(set(range(len(band.images[0]))) - set(info["active"]))
        metadata = dict(info["reaction"],fixed_indices=fixed,index_base=0)
        (root/"reaction.json").write_text(json.dumps(metadata,indent=2,default=_json_default)+"\n")
    if result.final is not None:
        (result.full or result.final).write_modecar(root/"MODECAR", 0)
    if info.get("barrier_reference") == "downhill":
        write_arc(root/"uncm.arc", result.downhill_pair())
        write_arc(root/"original_pair.arc", [(band.images[i],band.energies[i]) for i in (0,-1)])
    else:
        write_arc(root/"uncm.arc", [(band.images[i],band.energies[i]) for i in (0,-1)])
    write_arc(root/("TSstr.arc" if result.good else "candidate.arc"),
              [(result.dimer.structure,result.dimer.energy)])


def _energies(result):
    if result.segments:
        return dict(segments=[_energies(child) for child in result.segments])
    info = result.report
    if info.get("barrier_reference") == "downhill":
        return dict(info["verification"]["energies"], reference="downhill")
    initial, final = info["energies_eV"][0], info["energies_eV"][-1]
    return dict(initial_eV=initial, final_eV=final, reaction_eV=final-initial,
                ts_eV=info["energy_eV"], barrier_eV=info["barrier_eV"],
                reverse_barrier_eV=info["reverse_barrier_eV"])


class _VerifiedSaddles:
    """Only compare to previously archived Verified hits within this reaction."""
    def __init__(self, max_shift=.03):
        if type(max_shift) not in (int, float) or not np.isfinite(max_shift) or max_shift <= 0:
            raise ValueError("duplicate_max_shift must be positive and finite")
        self.max_shift = max_shift
        self.entries = []

    @staticmethod
    def signature(info):
        spec = info["reaction"]
        names = tuple(spec.get(k) for k in ("type", "X", "is_name", "fs_name1", "fs_name2",
                                            "A_is", "B_is", "A_fs", "B_fs"))
        return names, tuple(info["active"]), tuple(info["adsorbate"])

    def add(self, key, result):
        if result.good and result.verified and (result.full is not None or result.final is not None) and not result.segments:
            d = result.dimer
            self.entries.append((key, self.signature(result.report), d.energy, d.structure.copy(), d.mode.copy()))

    def match(self, d, info):
        from ase.geometry import find_mic
        a = d.structure
        signature = self.signature(info)
        for key, spec, energy, ref, mode in self.entries:
            if (spec != signature or abs(energy - d.energy) > .002
                    or not np.array_equal(ref.numbers, a.numbers)
                    or not np.array_equal(ref.pbc, a.pbc) or not np.array_equal(ref.cell, a.cell)):
                continue
            norm = np.linalg.norm(mode) * np.linalg.norm(d.mode)
            if not norm > 0 or abs(np.vdot(mode, d.mode)) < .98 * norm:
                continue
            dx = find_mic(a.positions - ref.positions, a.cell, a.pbc)[0]
            slab = np.setdiff1d(np.arange(len(a)), info["adsorbate"])
            if len(slab) and len(info["active"]) == len(a):
                dx -= dx[slab].mean(axis=0)
            if np.linalg.norm(dx, axis=1).max() <= self.max_shift:
                return key
        return None


TARGET_KEYS = ("good_target", "verified_target")


def search_targets(good_target=None, verified_target=None, *, default=1, ts_options=None):
    if verified_target is not None:
        if good_target is not None:
            raise ValueError("Choose either good_target or verified_target")
        if not (ts_options or {}).get("verify", True):
            raise ValueError("verified_target requires downhill verification")
    elif good_target is None:
        good_target = default
    count = good_target if verified_target is None else verified_target
    if type(count) is not int or count < 1:
        raise ValueError("TS target must be a positive integer")
    return dict(good_target=good_target, verified_target=verified_target)


def search_summary(report):
    fields = ("max_pairs", "target_kind", "target_count", "good_groups",
              "verified_groups", "strict_verified_groups", "target_met", "stop_reason")
    return {k: report[k] for k in fields if k in report}


def _search(engine, run, root, config, max_pairs, ts_options, save_details, emit=None, outputs=None):
    from .auto_ts_cli import save_auto_ts
    from .products import export_saddle
    ts_options = dict(ts_options)
    unique = ts_options.pop("unique_verified", False)
    if type(unique) is not bool:
        raise ValueError("unique_verified must be boolean")
    shift = ts_options.pop("duplicate_max_shift", .03)
    known = _VerifiedSaddles(shift) if unique else None
    if unique:
        ts_options["_known_saddles"] = known
    pairs = run.final.pairs
    report = run.report
    kind = "verified" if report.get("verified_target") is not None else "good"
    target, minimum = report[kind + "_target"], report["min_pairs"]
    groups = {"good": set(), "verified": set(), "strict_verified": set()}
    report.update(pair_count=len(pairs), max_pairs=max_pairs, target_kind=kind,
                  target_count=target, good_groups=0, verified_groups=0, strict_verified_groups=0,
                  target_met=False, stop_reason="queue_exhausted")
    if not pairs:
        return "no_pairs"
    from .pair_archive import save_queue
    report["pair_archive"] = save_queue(
        root, pairs[:max_pairs], {k: v for k, v in ts_options.items() if k != "_known_saddles"},
        backend=getattr(engine, "backend", None),
        d3=getattr(engine, "dispersion", None) is not None,
        d3_damping=getattr(getattr(engine, "dispersion", None), "damping", None))
    wide = target>1 or minimum>1
    hits = next(report[key] for key in ("transfer_hits", "diffusion_hits", "dissociation_hits") if key in report)
    representatives = []
    best = float("inf")
    from collections import deque
    queued = deque()
    window = report["ts_window"]
    for priority, pair in enumerate(pairs[:max_pairs]):
        if priority>=minimum and len(groups[kind])>=target:
            break
        row = dict(priority=priority, is_index=pair.is_index, fs_index=pair.fs_index,
                   is_member=pair.is_member, fs_member=pair.fs_member, total_move_A=pair.total_move,
                   permutation=pair.permutation, reaction=pair.reaction)
        report["attempts"].append(row)
        # Batch only the guaranteed prefix, so early stopping cannot discard
        # completed searches or spend more than the requested pair budget.
        # Each pair can contribute at most one complete single-step TS.
        needed = max(minimum - priority, target - len(groups[kind]))
        count = min(window, needed, len(pairs)-priority, max_pairs-priority)
        if not hasattr(engine, "auto_ts_batch"):
            count = 1
        if emit and not queued:
            for k in range(priority, priority + max(1, count)):
                emit("pair_start", priority=k, is_index=pairs[k].is_index, fs_index=pairs[k].fs_index)
        if not queued and count > 1:
            chunk = pairs[priority:priority+count]
            queued.extend(engine.auto_ts_batch(
                [(p.initial,p.final,p.reaction) for p in chunk], config=config, site_root=root,
                window=count, slots=report["ts_slots"], **ts_options))
        try:
            if queued:
                result = queued.popleft()
                if result.status=="path_collision":
                    row.update(status=result.status, reason=result.report["reason"])
                    if emit:
                        emit("pair_end", **row)
                    continue
            else:
                pause = perf_counter()
                result = yield pair.initial, pair.final, dict(reaction=pair.reaction,
                                                              config=config, site_root=root, **ts_options)
                if isinstance(result, SharedReply):
                    idle = perf_counter()-pause-result.seconds
                    report["parallel_wait_s"] = report.get("parallel_wait_s", 0.) + idle
                    result = result.value
                if isinstance(result, Exception):
                    raise result
                if result.status == "path_collision":
                    raise ValueError(result.report["reason"])
        except ValueError as error:
            if not str(error).startswith(("Endpoint collision", "Unresolved path collision")):
                raise
            row.update(status="path_collision", reason=str(error))
            if emit:
                emit("pair_end", **row)
            continue
        row.update(status=result.status, report=result.report)
        if "retry" in result.report:
            retry = result.report["retry"]
            if emit:
                emit("retry", priority=priority, first=retry["first_status"],
                     retry_status=retry["retry_status"], selected=retry["selected"])
        if unique:
            for attempt in (result.report, result.report.get("retry", {}).get("other_report", {})):
                if "duplicate_of" in attempt:
                    row["duplicate_of"] = attempt["duplicate_of"]
                    if emit:
                        emit("duplicate_saddle", priority=priority, representative=row["duplicate_of"])
        if save_details:
            save_auto_ts(result,root/f"attempt_{priority:03d}",categories=False)
        if result.good and wide and outputs is None:
            folder = root/f"good_{priority:03d}"
            folder.mkdir()
            _archive(result,folder)
        for index,child in enumerate(result.segments or [result]):
            if not child.good or child.report.get("reaction",pair.reaction)["type"]!=pair.reaction["type"]:
                continue
            if not result.good and outputs is None:
                folder = root/f"partial_{priority:03d}"/f"segment_{index:02d}"
                folder.mkdir(parents=True)
                _archive(child,folder)
                row.setdefault("verified_segments",[]).append(dict(
                    index=index, directory=str(folder.relative_to(root)), energies=_energies(child)))
            # Use a cheap online grouping test. Retain every hit for later review.
            v = fingerprints([child.dimer.structure],device="cpu")[0]
            energy = child.dimer.energy
            group = next((k for k,(e,x) in enumerate(representatives)
                          if abs(e-energy)<.05 and np.linalg.norm(v-x)<.2),None)
            if group is None:
                group = len(representatives)
                representatives.append((energy,v))
            # Match the network ranking rule. Archive fragments separately.
            if not result.segments and result.good:
                groups["good"].add(group)
                if child.verified:
                    groups["verified"].add(group)
                report.update(good_groups=len(groups["good"]), verified_groups=len(groups["verified"]))
            metadata = dict(priority=priority,segment=index if result.segments else None,
                            group=group,energy_eV=energy,complete_path=result.good,
                            is_index=pair.is_index,fs_index=pair.fs_index,
                            is_member=pair.is_member,fs_member=pair.fs_member)
            key = f"pair_{priority:03d}_segment_{index:02d}"
            metadata["frequency_scope"] = "full" if child.report.get("full_check") else "local"
            if outputs is not None:
                metadata.update(barrier_reference=child.report.get("barrier_reference","band"),
                                dimer_steps=int(child.dimer.steps), dimer_fmax=float(child.dimer.fmax),
                                direction=child.report["direction"],
                                imaginary_cm1=float((child.full or child.final).frequencies_cm1[0]))
            hit = archive_hit(root,key,child,metadata)
            hit["verified"] = child.verified
            if hit.get("strict_verified") and not result.segments and result.good:
                groups["strict_verified"].add(group)
                report["strict_verified_groups"] = len(groups["strict_verified"])
            hits.append(hit)
            if unique and not result.segments:
                known.add(key, child)
            if outputs is not None:
                export_saddle(root, key, child, outputs)
                write_indexes(root, hits)
            if emit:
                emit("saddle", key=key, verified=child.verified, energy_eV=energy, group=group,
                     good_groups=report["good_groups"], verified_groups=report["verified_groups"],
                     strict_verified_groups=report["strict_verified_groups"])
        if emit:
            emit("pair_end", priority=priority, status=result.status)
        if result.good:
            peak = max(s.dimer.energy for s in result.segments or [result])
            if peak < best:
                best = peak
                run.selected = result
                report.update(selected_priority=priority, energies=_energies(result),
                              connectivity=result.report.get("connectivity","not_run"))
        if (result.status == "final_rejected" and
                result.report["final"]["quality"] == "medium" and run.selected is None):
            run.selected = result
            report["selected_priority"] = priority
    met = len(groups[kind]) >= target and len(report["attempts"]) >= minimum
    retries = [row["report"]["retry"] for row in report["attempts"]
               if "retry" in row.get("report", {})]
    if unique:
        report["duplicate_saddles"] = sum("duplicate_of" in row for row in report["attempts"])
    report.update(retried_pairs=len(retries), retry_hits=sum(x["selected"] for x in retries))
    report.update(ts_groups=len(representatives),target_met=met,
                  stop_reason="target" if met else "queue_exhausted" if len(pairs)<=max_pairs else "budget")
    if run.selected is not None:
        _archive(run.selected,root)
        return "good" if run.selected.good else "medium"
    return "failed"


def _slab_constraints(gen, fixed, active):
    """Map slab indices past atoms inserted into existing element blocks."""
    from .constraints import _indices
    if not len(fixed) and active is None:
        return (), None
    original = gen.slab.element_num
    generated = gen.ads_stru[0].element_num
    mapping = []
    offset = 0
    for count, size in zip(original, generated):
        mapping.extend(range(offset, offset+count))
        offset += size
    fixed = [mapping[i] for i in _indices(fixed,len(mapping),"fixed indices")]
    if active is not None:
        active = [mapping[i] for i in _indices(active,len(mapping),"active indices")]
        active.extend(sorted(set(range(sum(generated))) - set(mapping)))
    return fixed, active


@cooperative
def run_dissociation(engine, slab, directory, *, reactant, products, max_pairs=3, min_pairs=1, good_target=None, verified_target=None,
                     steps=200, fmax=.03, fixed_indices=(), active_indices=None,
                     fix_below=None, fix_mode=None, is_region="auto", symprec=.001,
                     geometry_device="auto", overlap_factor=.7, ads=ADS, graph=GRAPH,
                     fs_options=None, ts_options=None, ts_profile="default", ts_window=None, ts_slots=3,
                     save_pairs=False, save_details=False, save_all=False, emit=None, outputs=None, prepared_initial=None, _batch_fs=False,
                     _overlap_pairing=False):
    """Use a POSCAR and a new directory. Stop on the requested number of TS groups or the pair budget."""
    from ._chem.is_generator import ads_generator
    start = perf_counter()
    fixed_indices = tuple(fixed_indices)
    active_indices = None if active_indices is None else tuple(active_indices)
    if type(max_pairs) is not int or max_pairs < 1:
        raise ValueError("max_pairs must be a positive integer")
    if type(min_pairs) is not int or not 1<=min_pairs<=max_pairs:
        raise ValueError("Require 1 <= min_pairs <= max_pairs")
    targets = search_targets(good_target, verified_target, ts_options=ts_options)
    ts_window = _ts_window(ts_profile, ts_window)
    if any(type(n) is not int or not 1<=n<=2**20 for n in (ts_window,ts_slots)):
        raise ValueError("Invalid TS window or slot count")
    if isinstance(products,str) or len(products)!=2:
        raise ValueError("Expected two products")
    db = json.loads(Path(ads).read_text())
    if any(name not in db for name in (reactant,*products)):
        raise ValueError("Unknown species")
    if Counter(a[3] for a in db[reactant]) != Counter(a[3] for p in products for a in db[p]):
        raise ValueError("Dissociation does not conserve elements")
    fs_options, ts_options = dict(fs_options or {}), ts_controls(ts_profile,ts_options)
    reserved = {"fixed_indices","active_indices","fix_below","fix_mode","max_height_to_fix"}
    if reserved.intersection(fs_options) or reserved.intersection(ts_options):
        raise ValueError("Specify constraints once on run_dissociation")
    if not Path(graph).is_file():
        raise FileNotFoundError(graph)
    if not 0 <= ts_options.get("climb_after",20) <= ts_options.get("neb_steps",60):
        raise ValueError("Invalid auto-ts controls")
    if not np.isfinite(fmax) or fmax<=0 or type(steps) is not int or steps<1:
        raise ValueError("Invalid optimization controls")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    config = root/"config.json"
    config.write_text(json.dumps(dict(adsjson=str(Path(ads).resolve()),
                                      graphjson=str(Path(graph).resolve())),indent=2)+"\n")
    report = dict(reactant=reactant,products=list(products),slab=str(slab),max_pairs=max_pairs,
                  min_pairs=min_pairs, **targets,
                  attempts=[],seconds={},ts_window=ts_window,ts_slots=ts_slots,
                  ts_profile=ts_profile,ts_options=ts_options,fs_options=fs_options,
                  controls=dict(steps=steps,fmax=fmax,fixed_indices=list(fixed_indices),
                                active_indices=None if active_indices is None else list(active_indices),
                                fix_below=fix_below,fix_mode=fix_mode,is_region=is_region,symprec=symprec,
                                overlap_factor=overlap_factor,geometry_device=geometry_device,
                                batch_size=getattr(engine,"batch_size",None),
                                d3=getattr(engine,"dispersion",None) is not None,
                                device=str(getattr(engine,"device","unknown"))))
    run = DissociationRun(report)

    report["dissociation_hits"] = []
    def finish(status):
        report["counts"] = write_indexes(root,report["dissociation_hits"])
        report.update(status=status,total_s=perf_counter()-start-report.get("parallel_wait_s", 0.)-report.get("fs_wait_s", 0.))
        (root/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False,default=_json_default)+"\n")
        return run

    common = dict(steps=steps,fmax=fmax,graph=graph,geometry_device=geometry_device,
                  overlap_factor=overlap_factor)
    if prepared_initial is not None:
        run.initial = prepared_initial
        report["initial_reused"] = True
        report["seconds"].update(enumeration=0., initial=0.)
    else:
        gen = ads_generator(str(slab),reactant,str(ads),str(root),mask=is_region,symprec=symprec,
                            fixed_indices=fixed_indices,active_indices=active_indices,
                            geometry_device=geometry_device,overlap_factor=overlap_factor)
        report["seconds"]["enumeration"] = perf_counter()-start
        if emit:
            emit("enumeration", candidates=len(gen.ads_stru))
        if not gen.ads_stru:
            return finish("no_candidates")
        t = perf_counter()
        fixed_indices, active_indices = _slab_constraints(gen,fixed_indices,active_indices)
        # Optimized Atoms carry the mapped constraint mask through FS and Auto-TS.
        run.initial = engine.optimize_catpipe(gen.ads_stru,root,species=reactant,
            fixed_indices=fixed_indices,active_indices=active_indices,fix_below=fix_below,
            fix_mode=fix_mode,save_all=save_all,**common)
        report["seconds"]["initial"] = perf_counter()-t
    report["initial"] = _counts(run.initial)
    if emit:
        emit("initial", **report["initial"])
    if not run.initial.indices["recog"]:
        return finish("no_initial")
    t = perf_counter()
    fs_options.setdefault("save_all", save_all)
    if _batch_fs or _overlap_pairing:
        fs_options = dict(fs_options, _defer_relax=True, _overlap_pairing=_overlap_pairing)
    run.final = engine.dissociate(run.initial,root,reactant=reactant,products=products,
                                  ads=ads,save_pairs=save_pairs,**common,**fs_options)
    if _batch_fs or _overlap_pairing:
        if _overlap_pairing and not _batch_fs:
            from .relax_queue import individual_relaxations
            run.final = yield from individual_relaxations(engine, run.final)
        else:
            run.final = yield from run.final
        report["fs_wait_s"] = run.final.relax_wait_s
    report["final"] = _counts(run.final)
    report["seconds"]["final_and_pairing"] = perf_counter()-t-report.get("fs_wait_s", 0.)
    if getattr(run.final, "generation_seconds", None) is not None:
        report["final"]["generation_seconds"] = run.final.generation_seconds
    if getattr(run.final, "fs_seconds", None):
        report["fs_seconds"] = run.final.fs_seconds
    if getattr(run.final, "rejections", None):
        report["final"]["rejected"] = len(run.final.rejections)
    if emit:
        emit("final", pairs=len(run.final.pairs), **report["final"])
    if not run.final.indices["recog"]:
        return finish("no_final")
    t = perf_counter()
    status = yield from _search(engine,run,root,config,max_pairs,ts_options,save_details,emit,outputs)
    report["seconds"]["search"] = perf_counter()-t-report.get("parallel_wait_s", 0.)
    return finish(status)
