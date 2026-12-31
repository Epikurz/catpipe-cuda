"""One mapped IS/FS pair, bounded CI-NEB and frequency-guided saddle search."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from catpipe_tools.quality import grade, strict_status
from .constraints import height_limit
from .dimer import _result_structure
from .neb import _band
from .ts_rules import CatPipeRules


@dataclass
class AutoTSResult:
    status: str = "started"
    report: dict = field(default_factory=dict)
    neb: object = None
    pre: object = None
    dimer: object = None
    final: object = None
    full: object = None
    connectivity: object = None
    segments: list = field(default_factory=list)
    dimer_seed: tuple | None = None

    @property
    def verified(self):
        """Whether any accepted dissociation step has verified chemical endpoints."""
        return (any(s.verified for s in self.segments) if self.segments else
                bool(self.report.get("verification",{}).get("verified")))

    @property
    def strict_verified(self):
        """Full-active evidence for one accepted elementary saddle."""
        return self.good and not self.segments and strict_status(self.report) == "passed"

    def downhill_pair(self):
        """Actual verified minima in reaction order, independent of the input sites."""
        c = self.connectivity
        if not self.report.get("verification", {}).get("verified") or c is None:
            raise ValueError("No verified downhill pair")
        ends = (c.plus,c.minus) if self.report["verification"]["initial_sign"] == 1 else (c.minus,c.plus)
        return [(e.structure, e.relaxation.energy) for e in ends]

    @property
    def good(self):
        return self.status == "good"


def image_count(distance, spacing, low, high):
    count = int(np.ceil(distance/spacing))-1
    return min(high,max(low,count if count%2 else count+1))


def _bond_seed(band, index, reaction, ads):
    """Use a stretch only for an identified, elongating two-atom adsorbate."""
    from .geometry import overlaps
    pair = reaction.get("broken_bond", list(ads))
    if (reaction.get("type") != "dissociate" or not isinstance(pair, (list, tuple))
            or len(pair) != 2 or not all(isinstance(x, (int, np.integer)) for x in pair)
            or pair[0] == pair[1] or sorted(pair) != sorted(ads)):
        return None
    i, j = pair
    a = band.images[index]
    start = band.images[0].get_distance(i, j, mic=True)
    end = band.images[-1].get_distance(i, j, mic=True)
    vector = a.get_distance(i, j, mic=True, vector=True)
    length = np.linalg.norm(vector)
    if not 0 < start < length < end or overlaps([a], reaction.get("overlap_factor", .7), device="cpu")[0]:
        return None
    mode = np.zeros_like(a.positions)
    mode[j] = vector / (np.sqrt(2.) * length)
    mode[i] = -mode[j]
    return a, mode, float(band.energies[index])


def _transfer_seed(band, reaction, max_shift):
    """Seed one O-H-O Dimer from the donor side of an actual bond switch."""
    from ase.geometry import find_mic
    from .geometry import overlaps
    candidates = []
    for center in reaction.get("centers", []):
        h, d, a = (center[k] for k in ("x", "donor", "acceptor"))
        if h not in reaction["is_atoms_A"] or d not in reaction["is_atoms_A"] or a not in reaction["is_atoms_B"]:
            continue
        if [band.images[0][i].symbol for i in (h,d,a)] != ["H","O","O"]:
            continue
        for i, image in enumerate(band.images[1:-1], 1):
            before = image.get_distances(h, [d,a], mic=True)
            after = band.images[i+1].get_distances(h, [d,a], mic=True)
            if not (before[0] <= 1.25 and before[0] < before[1] and after[1] < after[0]):
                continue
            vec = image.get_distance(d, a, vector=True, mic=True)
            length = np.linalg.norm(vec)
            if not 2.2 <= length <= 3.5:
                continue
            seed = image.copy()
            axis = np.zeros_like(seed.positions)
            axis[h] = vec / length
            # Center the proton in the closest periodic image. Shorten an
            # extended O...O contact symmetrically, without moving the slab.
            shift = find_mic(image.positions[d] + vec/2 - image.positions[h],
                             image.cell, image.pbc)[0]
            if np.linalg.norm(shift) > max_shift:
                continue
            seed.positions[h] += shift
            dr = max(0., length - 2.45) * axis[h] / 2
            seed.positions[d] += dr
            seed.positions[a] -= dr
            if overlaps([seed], reaction.get("overlap_factor", .7), device="cpu")[0]:
                continue
            candidates.append((np.linalg.norm(shift), i, seed, axis))
    return min(candidates, key=lambda x:x[0], default=None)


def _search(engine, initial, final, *, config, reaction, particle_rules=None, site_root=None, segment_reactions=None,
            fixed_indices=(), active_indices=None, fix_below=None, max_height_to_fix=None,
            fix_mode=None, n_images=None, spacing=.55, min_images=3, max_images=9,
            dynamic=True, refine_every=15, split_peaks=True, prominence=.05,
            max_segments=4, segment_steps=60, valley_steps=200, valley_fmax=.02,
            batch_size="auto", interpolation="idpp", min_distance=.6, endpoint_steps=400, endpoint_fmax=.02,
            neb_steps=60, neb_fmax=.05, climb_after=20, handoff_fmax=.4,
            dimer_steps=150, dimer_fmax=.01, delta=.003, imaginary_threshold=10.,
            strategy="screen", full_check=True, connect=False, tolerance=.2, verify=True,
            bond_handoff_fmax=0., full_batch_size="auto", _known_saddles=None,
            neb_parallel=True, _group_neb=False, _group_downhill=False,
            mass_weighted_screen=None, retry="off", retry_images=5, retry_steps=45, retry_max_shift=1.2):
    """Use ASE endpoints in CatPipe order. No remapping or stored saddle is used."""
    if mass_weighted_screen is None:
        mass_weighted_screen = bool(verify)
    if type(mass_weighted_screen) is not bool or (mass_weighted_screen and not verify):
        raise ValueError("mass_weighted_screen requires boolean input and downhill verification")
    if type(neb_parallel) is not bool:
        raise ValueError("neb_parallel must be boolean")
    if full_batch_size != "auto" and (type(full_batch_size) is not int or full_batch_size < 1):
        raise ValueError("Expected positive full_batch_size or auto")
    if (not np.isfinite(bond_handoff_fmax) or bond_handoff_fmax < 0 or
            not np.isfinite(retry_max_shift) or retry_max_shift <= 0 or
            retry not in ("off", "auto", "images", "tangent") or
            type(retry_images) is not int or not 1 <= retry_images <= 10000 or
            type(retry_steps) is not int or not 1 <= retry_steps <= 10**6):
        raise ValueError("Invalid Auto-TS retry controls")
    if (strategy not in ("screen","tangent","rescue") or
            any(type(i) is not int or not 1<=i<=10000 for i in
                (min_images,max_images,n_images if n_images is not None else 1)) or
            min_images>max_images or any(type(i) is not int or not 1<=i<=10**6
                                        for i in (endpoint_steps,neb_steps,dimer_steps)) or
            type(climb_after) is not int or not 0<=climb_after<=neb_steps or
            not all(np.isfinite(x) and x>0 for x in (spacing,min_distance,endpoint_fmax,
                    neb_fmax,handoff_fmax,dimer_fmax,delta,tolerance)) or
            not np.isfinite(imaginary_threshold) or imaginary_threshold<0):
        raise ValueError("Invalid auto-ts controls")
    if segment_reactions is not None and (
            not split_peaks or not isinstance(segment_reactions,(list,tuple)) or
            len(segment_reactions)<2 or not all(isinstance(x,dict) for x in segment_reactions)):
        raise ValueError("segment_reactions requires split_peaks and a list of reaction objects")
    start = perf_counter()
    r = AutoTSResult()
    timing = {}
    info = r.report
    info.update(reaction=reaction,strategy=strategy,seconds=timing,catpipe_good=False,
                mass_weighted_screen=mass_weighted_screen,
                full_check=full_check,connect=connect,connectivity="not_run")

    def run(name,fn,*args,**kwargs):
        t = perf_counter()
        value = fn(*args,**kwargs)
        timing[name] = perf_counter()-t
        return value

    def finish(status):
        r.status = status
        info.update(status=status,good=r.good,total_s=perf_counter()-start)
        return r

    height = height_limit(fix_below,max_height_to_fix,fix_mode)
    _,path,fixed = _band(initial,final,1,fixed_indices,active_indices,True,height)
    active = np.flatnonzero(~fixed)
    ends = [_result_structure(initial,x,fixed) for x in path[[0,-1]]]
    rules = particle_rules or run("rules",CatPipeRules,initial,final,config,reaction,site_root=site_root,
                mass_weighted_screen=mass_weighted_screen)
    if not np.isin(rules.ids,active).all():
        raise ValueError("Reaction atoms must be mobile")
    info.update(active=active.tolist(),adsorbate=rules.ids)
    relaxed, timing["endpoints"] = yield ("endpoints", ends, endpoint_steps, endpoint_fmax)
    info["endpoints"] = [dict(energy=x.energy,fmax=x.fmax,steps=x.steps) for x in relaxed]
    if not all(x.converged for x in relaxed):
        return finish("endpoint_limit")
    for a,x in zip(ends,relaxed):
        a.positions[:] = x.positions
    from ase.geometry import find_mic
    distance = float(find_mic(ends[1].positions-ends[0].positions,initial.cell,initial.pbc)[1].max())
    if distance < 1e-4:
        return finish("collapsed_endpoints")
    m = n_images or image_count(distance,spacing,min_images,max_images)
    opts = dict(strategy=strategy, handoff_fmax=handoff_fmax, dimer_steps=dimer_steps,
                dimer_fmax=dimer_fmax, delta=delta, imaginary_threshold=imaginary_threshold,
                full_check=full_check, connect=connect, tolerance=tolerance, verify=verify,
                full_batch_size=full_batch_size, group_downhill=_group_downhill)

    if batch_size == "auto":
        batch_size = getattr(engine, "rxn_batches", {}).get("neb_batch", "auto")

    def attempt(result, images, steps, delay, grow, limit):
        t = perf_counter()
        controls = dict(n_images=images, steps=steps, fmax=neb_fmax,
            climb_after=delay, interpolation=interpolation, min_distance=min_distance,
            dynamic=grow, refine_every=refine_every, spacing=spacing, max_images=limit,
            split_peaks=split_peaks, prominence=prominence, max_segments=max_segments,
            segment_steps=segment_steps, valley_steps=valley_steps, valley_fmax=valley_fmax,
            batch_size=batch_size)
        if _group_neb and neb_parallel and not grow:
            band, seconds, paths, capacity = yield ("neb", (ends, controls, tuple(x.energy for x in relaxed)), steps, neb_fmax)
            if isinstance(band, ValueError):
                raise band
            result.neb = band
            result.report.update(neb_paths=paths, neb_batch_size=capacity)
        else:
            result.neb = engine.neb(*ends, **controls)
            seconds = perf_counter()-t
            result.report["neb_paths"] = 1
        result.report["seconds"]["neb"] = seconds
        result.report.update(initial_images=images, max_displacement_A=distance,
                             **_band_info(result.neb))
        result.report["total_neb_steps"] = getattr(result.neb, "total_steps", result.neb.steps)
        return (yield from _evaluate_band(engine, result, rules, active, config, site_root,
                                          split_peaks, segment_reactions,
                                          dict(opts, known=_known_saddles,
                                               bond_limit=bond_handoff_fmax if result is r else 0.),
                                          start if result is r else t))

    first = yield from attempt(r, m, neb_steps, climb_after, dynamic, max_images)
    if (retry == "off" or segment_reactions is not None or first.status not in
            {"peak_force_limit", "no_climbing_peak", "screen_rejected", "dimer_failed",
             "final_rejected", "no_good_segment", "unverified_seed"} or
            first.report.get("pre", {}).get("reason") == "geometry"):
        return first

    # Reuse both relaxed endpoints. Only Dimer requests may be yielded now,
    # so retrying paths can share slots with peers still on their first pass.
    second = AutoTSResult()
    second.report.update(reaction=reaction, strategy=strategy, seconds={}, catpipe_good=False,
                         mass_weighted_screen=mass_weighted_screen,
                         active=active.tolist(), adsorbate=rules.ids, full_check=full_check,
                         connect=connect, connectivity="not_run", endpoints=info["endpoints"])
    if (retry == "tangent" and first.status == "screen_rejected"
            and strategy == "screen" and verify and reaction["type"] == "dissociate"):
        bond = reaction.get("broken_bond", ())
        if (isinstance(bond, (list, tuple)) and len(bond) == 2 and bond[0] != bond[1]
                and all(i in rules.ids for i in bond)
                and sorted(initial[i].symbol for i in bond) in (["C","C"], ["C","O"])):
            second.report["allow_tangent"] = True
    hydrogen = (reaction.get("type") == "transfer" and reaction.get("X") == "H"
                and all(k in reaction for k in ("A_is","A_fs","B_is","B_fs")))
    if retry in ("auto", "tangent") and hydrogen and any(
            initial[c["donor"]].symbol == initial[c["acceptor"]].symbol == "O"
            for c in reaction.get("centers", [])):
        if not (verify and first.status == "screen_rejected"
                and info["pre"]["imaginary_cm1"]):
            return first
        seed = _transfer_seed(first.neb, reaction, retry_max_shift)
        if seed is None:
            return first
        shift, index, structure, mode = seed
        second.neb = first.neb
        second.report.update(_band_info(first.neb), initial_images=m, max_displacement_A=distance,
                             total_neb_steps=info["total_neb_steps"], seed_image=index, seed_shift_A=float(shift))
        second.dimer_seed = structure, mode, float(engine.calculate(structure).energy)
        yield from _refine(engine, second, rules, active, known=_known_saddles, **opts)
    else:
        if retry in ("auto", "tangent") and retry_images <= len(first.neb.images)-2 and retry_steps <= neb_steps:
            return first
        try:
            yield from attempt(second, retry_images, retry_steps, retry_steps//3, False, retry_images)
        except ValueError as error:
            if not str(error).startswith(("Endpoint collision", "Unresolved path collision")):
                raise
            second.status = "path_collision"
            second.report.update(status=second.status, reason=str(error))
    use_retry = second.good or any(x.good and x.report["reaction"]["type"] == reaction["type"]
                                   for x in second.segments)
    chosen, other = (second, first) if use_retry else (first, second)
    chosen.report["retry"] = dict(policy=retry, selected=use_retry, first_status=first.status,
                                  retry_status=second.status, other_report=other.report)
    extra = 0 if second.dimer_seed is not None else second.report.get("total_neb_steps", 0)
    chosen.report["retry"].update(extra_neb_steps=extra, first_images=m, first_steps=neb_steps,
                                   method="hydrogen_transfer" if second.dimer_seed else "images")
    chosen.report["total_neb_steps"] = info["total_neb_steps"] + extra
    chosen.report["total_s"] = perf_counter()-start
    return chosen


def _evaluate_band(engine, r, rules, active, config, site_root, split_peaks,
                   segment_reactions, opts, start):
    band, info = r.neb, r.report
    reaction = info["reaction"]
    strategy, full_check, connect = opts["strategy"], opts["full_check"], opts["connect"]

    def finish(status):
        r.status = status
        info.update(status=status, good=r.good, total_s=perf_counter()-start)
        return r

    if segment_reactions is not None:
        info["segment_reactions"] = segment_reactions
        if len(segment_reactions)!=len(band.segments):
            return finish("segment_count_mismatch")
    if split_peaks and info["profile"].get("valleys"):
        if not band.segments:
            return finish(info["profile"]["split"])
        from .segments import infer_segment
        automatic = segment_reactions is None
        info["segment_source"] = "automatic" if automatic else "manual"
        specs = []
        for index,part in enumerate(band.segments):
            ends = part.images[0],part.images[-1]
            if automatic:
                spec,evidence = infer_segment(*ends,rules)
            else:
                spec,evidence = segment_reactions[index],{}
            specs.append(spec)
            classifier = None
            if spec["type"]!="unknown":
                classifier = CatPipeRules(*ends,config,spec,site_root=site_root)
                if not np.isin(classifier.ids,active).all():
                    raise ValueError("Segment reaction atoms must be mobile")
            child = AutoTSResult(neb=part)
            child.report.update(_band_info(part), segment=index, reaction=spec,
                                evidence=evidence, strategy=strategy, active=active.tolist(),
                                adsorbate=classifier.ids if classifier else [],
                                catpipe_good=False, seconds={}, connectivity="not_run",
                                full_check=full_check,connect=connect)
            if part.profile["valleys"] or classifier is None:
                child.status = "unresolved_peaks" if part.profile["valleys"] else "unclassified"
                child.report.update(status=child.status,good=False)
            else:
                yield from _refine(engine,child,classifier,active,**opts)
            r.segments.append(child)
        info["segment_reactions"] = specs
        info["segments"] = [x.report for x in r.segments]
        info["verified_segments"] = [k for k,x in enumerate(r.segments) if x.verified]
        info["good_segments"] = [k for k,x in enumerate(r.segments) if x.good]
        info["catpipe_good"] = all(x.report["catpipe_good"] for x in r.segments)
        if connect:
            info["connectivity"] = "per_segment"
        if automatic and not any(spec["type"]==reaction["type"] and
                                 spec.get("X")==reaction.get("X") for spec in specs):
            info["catpipe_good"] = False
            return finish("missing_target_reaction")
        if len(info["good_segments"]) == len(r.segments):
            return finish("good")
        return finish("partial" if info["good_segments"] else "no_good_segment")
    return (yield from _refine(engine,r,rules,active,start=start,**opts))


def _band_info(band):
    return dict(neb_status=band.status,neb_steps=band.steps,neb_fmax=band.fmax,
                n_images=len(band.images)-2, insertions=getattr(band,"insertions",[]),
                profile=getattr(band,"profile",{}), preparation=band.preparation.report,
                energies_eV=band.energies.tolist())


def _refine(engine,r,rules,active,*,strategy,handoff_fmax,dimer_steps,dimer_fmax,
            delta,imaginary_threshold,full_check,connect,tolerance,verify=True,start=None,known=None,bond_limit=0.,
            full_batch_size="auto", group_downhill=False):
    """Apply the requested reaction screen independently to each candidate."""
    start = perf_counter() if start is None else start
    band = r.neb
    info = r.report
    ends = [band.images[0],band.images[-1]]

    def run(name,fn,*args,**kwargs):
        t = perf_counter()
        value = fn(*args,**kwargs)
        info["seconds"][name] = perf_counter()-t
        return value

    def finish(status):
        r.status = status
        info.update(status=status,good=r.good,total_s=perf_counter()-start)
        return r

    i = band.climbing_index
    if i is None or i != band.peak_index or band.energies[i] <= max(band.energies[0],band.energies[-1]):
        return finish("no_climbing_peak")
    peak = band.images[i]
    force = float(np.linalg.norm(band.forces[i-1,active],axis=1).max())
    info.update(peak=i,peak_fmax=force)
    if (handoff_fmax < force <= bond_limit and verify and strategy == "screen"
            and "segment" not in info and r.dimer_seed is None):
        r.dimer_seed = _bond_seed(band, i, info["reaction"], rules.ids)
        if r.dimer_seed is not None:
            info["seed_method"] = "bond_stretch"
    if not np.isfinite(force) or (force>handoff_fmax and r.dimer_seed is None):
        return finish("peak_force_limit")

    def frequency(name,a,ids):
        size = full_batch_size if name == "full" else "auto"
        if size == "auto":
            key = "full_freq_batch" if name == "full" else "freq_batch"
            size = getattr(engine, "rxn_batches", {}).get(key, "auto")
        v = run(name,engine.frequency,a,active_indices=ids,
                batch_size=size,
                displacement=delta,imaginary_threshold=imaginary_threshold)
        if not np.isfinite(v.frequencies_cm1).all():
            raise FloatingPointError("Non-finite TS frequencies")
        info[name] = dict(indices=v.active_indices.tolist(),evaluations=v.evaluations,
                          batch_size=getattr(v,"batch_size",None),
                          imaginary_cm1=v.frequencies_cm1[v.imaginary_indices].tolist())
        return v

    def screen(name,a):
        ids = np.intersect1d(rules.indices(a),active)
        v = frequency(name,a,ids)
        info[name].update(run(name+"_rules",rules.classify,a,v))
        return v

    mode = band.mode
    info["direction"] = "tangent"
    if r.dimer_seed is not None:
        peak, mode, info["seed_energy_eV"] = r.dimer_seed
        info["direction"] = info.get("seed_method", "hydrogen_transfer")
    elif strategy!="tangent":
        r.pre = screen("pre",peak)
        check = info["pre"]
        if check.get("reason")=="geometry":
            return finish("screen_rejected")
        if len(r.pre.imaginary_indices) and check["quality"]=="good":
            mode = r.pre.mode()
            info["direction"] = "frequency"
            info["tangent_overlap"] = abs(float(np.vdot(mode,band.mode)))
        elif info.get("allow_tangent"):
            info["direction"] = "retry_tangent"
        elif (not len(r.pre.imaginary_indices) or strategy!="rescue"
              or check["frequency_cm1"]>=check["good_below_cm1"]):
            return finish("screen_rejected")
    d, info["seconds"]["dimer"] = yield ("dimer", (peak, mode), dimer_steps, dimer_fmax)
    r.dimer = d
    if hasattr(d, "evaluations"):
        info.update(dimer_evaluations=d.evaluations,
                    dimer_rotations=sum(row["rotations"] for row in d.history),
                    dimer_interpolations=sum(row.get("interpolated", False) for row in d.history))
    info.update(dimer_status=d.status,dimer_steps=d.steps,dimer_fmax=d.fmax,energy_eV=d.energy)
    if not d.converged:
        return finish("dimer_failed")
    info.update(barrier_eV=float(d.energy-band.energies[0]),reverse_barrier_eV=float(d.energy-band.energies[-1]))
    if known and "segment" not in info and verify and not connect:
        match = known.match(d, info)
        if match:
            info["duplicate_of"] = match
            return finish("duplicate_saddle")
    r.final = screen("final",d.structure)
    info["catpipe_good"] = info["final"]["quality"] == "good"
    if info["final"]["quality"]!="good" or len(r.final.imaginary_indices)!=1:
        return finish("final_rejected")
    if r.dimer_seed is None and min(info["barrier_eV"],info["reverse_barrier_eV"])<=0:
        return finish("below_endpoint")
    if full_check:
        r.full = (r.final if np.array_equal(active,r.final.active_indices)
                  else frequency("full",d.structure,active))
        if len(r.full.imaginary_indices)!=1:
            return finish("not_first_order")
        info["mode_overlap"] = abs(float(np.vdot(r.final.mode(),r.full.mode())))
    spec = info["reaction"]
    check_species = verify and (spec.get("type") == "dissociate" or
                                (spec.get("type") == "diffuse" and "is_name" in spec) or
                                (spec.get("type") == "transfer" and
                                 all(k in spec for k in ("A_is", "B_is", "A_fs", "B_fs"))))
    if connect or check_species:
        options = dict(initial=ends[0], final=ends[1], tolerance=tolerance,
                       imaginary_threshold=imaginary_threshold)
        if group_downhill:
            options["_defer"] = True
        elif "downhill_batch" in getattr(engine, "rxn_batches", {}):
            options["batch_size"] = min(2, engine.rxn_batches["downhill_batch"])
        c = run("connectivity", engine.connectivity, d, r.full or r.final, **options)
        if group_downhill and isinstance(c, tuple):
            request, classify = c
            relaxed, share = yield request
            t = perf_counter()
            c = classify(relaxed)
            info["seconds"]["connectivity"] += share + perf_counter()-t
        r.connectivity = c
        info.update(connectivity=c.status,distances=c.distances)
        if check_species:
            from .verification import verify_dissociation
            verify_fn = getattr(rules, "verify", verify_dissociation)
            info["verification"] = run("verify_species",verify_fn,c,rules,d.energy)
        if connect and not c.connected:
            return finish("connectivity_failed")
    if info["final"].get("mass_assisted"):
        evidence = info.get("verification", {})
        if not (r.verified and evidence.get("bond_matched")):
            if evidence.get("verified"):
                evidence.update(verified=False, reason="bond_mismatch", species_verified=True)
            return finish("unverified_bond")
    if info["direction"] == "retry_tangent" and not r.verified:
        return finish("unverified_seed")
    if r.dimer_seed is not None:
        # A projected seed may reach a different site. Only claim the
        # elementary reaction between the verified downhill minima.
        if not r.verified:
            return finish("unverified_seed")
        energies = info["verification"]["energies"]
        info.update(barrier_reference="downhill", barrier_eV=energies["barrier_eV"],
                    reverse_barrier_eV=energies["reverse_barrier_eV"])
    if full_check and r.verified:
        # Connectivity above followed this same full-active mode. Reuse the
        # local chemical verdict only when the displacement field is identical.
        verdict = (info["final"] if r.full is r.final else
                   run("full_rules", rules.classify, d.structure, r.full))
        info["strict_check"] = dict(
            active_indices=sorted(active.tolist()), frequency_indices=r.full.active_indices.tolist(),
            imaginary_cm1=r.full.frequencies_cm1[r.full.imaginary_indices].tolist(),
            threshold_cm1=float(imaginary_threshold), dimer_converged=bool(d.converged),
            mode_quality=verdict["quality"], mass_assisted=bool(verdict.get("mass_assisted")),
            mode_overlap=info["mode_overlap"], downhill_mode="full" if check_species else None)
    info.update(grade(info))
    return finish("good")


def _release_idle_memory(engine):
    """Trim idle CUDA blocks between paths if cached blocks alone fill half the GPU."""
    import torch
    device = getattr(engine, "device", None)
    if getattr(device, "type", None) != "cuda":
        return False
    idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if idle < torch.cuda.get_device_properties(device).total_memory // 2:
        return False
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
    return True


def _run_bands(engine, requests, slots):
    """Group compatible controls and solver layouts. Keep per-path preparation failures."""
    groups = {}
    for i, (_, (ends, controls, energies), _, _) in requests:
        key = (None if getattr(engine, "mixed_search", False) else len(ends[0].numbers),
               tuple(controls.items()))
        groups.setdefault(key, []).append((i, ends, energies))
    replies = {}
    for (_, settings), entries in groups.items():
        for off in range(0, len(entries), slots):
            part = entries[off:off+slots]
            t = perf_counter()
            bands = engine.neb_batch([entry[1] for entry in part], _isolate=True,
                                     _endpoint_energies=[entry[2] for entry in part], **dict(settings))
            seconds = (perf_counter()-t)/len(part)
            valid = sum(not isinstance(b,ValueError) for b in bands)
            capacity = next(row["batch_size"] for row in engine.last_neb if not row.get("overflow")) if valid else 0
            for (i, _, _), band in zip(part, bands, strict=True):
                replies[i] = band, seconds, valid, capacity
    return replies


def _dimer_settings(profile):
    if profile == "classic":
        return {}
    if profile == "fast":
        return dict(fast_rotation=True, alpha=25., memory=20)
    raise ValueError("Expected classic or fast Dimer profile")


def _drive(engine, jobs, slots, dimer_profile="classic", *, isolate=False):
    """Resume each path after its pending endpoint or Dimer request completes."""
    settings = _dimer_settings(dimer_profile)
    limits = getattr(engine, "rxn_batches", {})
    results = [None] * len(jobs)
    pending = dict.fromkeys(range(len(jobs)))
    releases = 0
    waiting = []
    while pending or waiting:
        requests, waiting = waiting, []
        for i, reply in pending.items():
            try:
                requests.append((i, jobs[i].send(reply)))
            except StopIteration as done:
                results[i] = done.value
            except Exception as exc:
                if (slots is not None and isinstance(exc, ValueError)
                        and str(exc).startswith(("Endpoint collision", "Unresolved path collision"))):
                    results[i] = AutoTSResult("path_collision", dict(status="path_collision", reason=str(exc)))
                elif isolate:
                    results[i] = exc
                else:
                    raise
            # A shrinking target window switches to serial auto_ts. Its
            # retired graph pools need the same pressure check as batches.
            releases += _release_idle_memory(engine)
        if not requests:
            break
        # While some peers request a retry band, hold Dimer requests for
        # one joint batch. Sorting preserves the original slot order.
        requests.sort(key=lambda item:item[0])
        bands = [entry for entry in requests if entry[1][0]=="neb"]
        if bands:
            waiting = [entry for entry in requests if entry[1][0]!="neb"]
            pending = _run_bands(engine,bands,slots)
            continue
        kind, _, steps, fmax, *extra = requests[0][1]
        # Distinct steps, tolerances and downhill step limits require separate calls.
        controls = requests[0][1][2:]
        compatible = []
        for entry in requests:
            request = entry[1]
            target = compatible if request[0] == kind and request[2:] == controls else waiting
            target.append(entry)
        requests = compatible
        inputs = [request[1] for _, request in requests]
        t = perf_counter()
        if kind in ("endpoints", "downhill"):
            ends = [a for pair in inputs for a in pair]
            options = {} if slots is None else dict(batch_size=slots)
            if kind == "downhill":
                options.update(maxstep=extra[0], batch_size=min(len(ends), 2*slots))
            key = "downhill_batch" if kind == "downhill" else "endpoint_batch"
            if key in limits:
                options["batch_size"] = min(len(ends), limits[key])
            optimized = engine.optimize(ends, steps=steps, fmax=fmax, **options)
            answers = [optimized[j:j+2] for j in range(0, len(ends), 2)]
        elif slots is None:
            answers = [engine.dimer(*inputs[0], steps=steps, fmax=fmax, **settings)]
        else:
            structures, modes = zip(*inputs)
            answers = engine.dimer_batch(structures, modes, steps=steps, fmax=fmax,
                                         batch_size=min(slots, limits.get("dimer_slots", slots)), **settings)
        share = (perf_counter()-t) / len(requests)
        pending = {i: (answer, share) for (i, _), answer in zip(requests, answers, strict=True)}
    for result in results:
        if isinstance(result, Exception):
            continue
        result.report["dimer_profile"] = dimer_profile
        if slots is not None:
            result.report["queue"] = dict(pairs=len(jobs), slots=slots, timing="equal_share",
                                          window_cache_releases=releases)
    return results


def auto_ts(engine, initial, final, *, dimer_profile="classic", **options):
    """Run one search, retaining the single-structure Dimer backend selection."""
    return _drive(engine, [_search(engine, initial, final, **options)], None, dimer_profile)[0]


def auto_ts_batch(engine, pairs, *, window=16, slots=3, dimer_profile="classic", **options):
    """Search mapped pairs with common Auto-TS controls on native CUDA.

    The result list follows input order. Static bands share inference slots. Frequencies remain per path.
    Shared stage timings are equal shares. total_s includes waiting for peers.
    Use a wall clock around this call for throughput. Pass (IS, FS) with a
    shared reaction or (IS, FS, reaction) per pair. Path collisions return
    path_collision for the affected pair. Other errors propagate.
    """
    from itertools import islice
    if any(type(n) is not int or not 1 <= n <= 2**20 for n in (window, slots)):
        raise ValueError("Expected positive integer window and slots")
    for name in ("active_indices", "fixed_indices"):
        if options.get(name) is not None:
            options[name] = tuple(options[name])
    iterator = iter(pairs)
    results = []
    while chunk := list(islice(iterator, window)):
        jobs = []
        if hasattr(engine, "neb_batch"):
            options["_group_neb"] = len(chunk)>1 and slots>1
        for pair in chunk:
            if "reaction" in options:
                a, b = pair
                jobs.append(_search(engine, a, b, **options))
            else:
                a, b, reaction = pair
                jobs.append(_search(engine, a, b, reaction=reaction, **options))
        results.extend(_drive(engine, jobs, slots, dimer_profile))
    return results
