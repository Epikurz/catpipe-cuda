"""Prepare short surface hops from the shared substrate/adsorbate pool."""
from collections import Counter
from itertools import combinations
from types import SimpleNamespace
from time import perf_counter

import numpy as np
from ase.io import read

from ._chem import ADS, GRAPH
from .pairing import ReactionPair, _member_validator, _mic, _save, _screen
from .pipeline import _write
from .verification import write_indexes
from .parallel_ts import cooperative
from .workflow import DissociationRun, _search, _ts_window, ts_controls


def adsorbate_ids(atoms, slab):
    from .roles import selected
    ids = selected(atoms)
    if ids is not None:
        if Counter(atoms.get_chemical_symbols()) != Counter(slab.get_chemical_symbols()) + Counter(atoms[i].symbol for i in ids):
            raise ValueError("Inconsistent substrate composition")
        return ids
    # Stable element grouping leaves the slab atoms first within each block.
    remaining = Counter(slab.get_chemical_symbols())
    ids = []
    for i, symbol in enumerate(atoms.get_chemical_symbols()):
        if remaining[symbol]:
            remaining[symbol] -= 1
        else:
            ids.append(i)
    if not ids or any(remaining.values()):
        raise ValueError("Inconsistent substrate composition")
    return ids


def migration_pairs(out, slab, name, factor, lower=.5, upper=4.):
    if not 0 < lower <= upper:
        raise ValueError("Invalid diffusion distance window")
    ids = adsorbate_ids(out.frames[0], slab)
    valid = _member_validator(GRAPH, factor)
    sites = []
    for rep in sorted(out.indices["recog"], key=lambda i: out.results[i].energy):
        for i in [rep] + [j for j in out.members[rep] if j != rep]:
            a = out.optimized(i)
            # Include different sites hidden in a symmetry-equivalent group.
            if any(np.max(_mic(a.positions[ids]-b.positions[ids], a.cell)[1]) < .2
                   for _, b in sites):
                continue
            if valid(out, i, rep):
                sites.append((i, a))
    pairs, checks = [], {}
    for (i, a), (j, b) in combinations(sites, 2):
        dx, _ = _mic(b.positions[ids]-a.positions[ids], a.cell)
        distance = np.linalg.norm(dx.mean(axis=0)[:2])
        if not lower <= distance <= upper:
            continue
        perm = np.arange(len(a))
        result = _screen(a, b, perm, ids, factor, None, checks=checks)
        if result is None:
            continue
        move, mapped = result
        spec = dict(type="diffuse", is_name=name, ads_indices=ids, overlap_factor=factor,
                    hop_A=float(distance), min_hop_A=lower)
        pairs.append(ReactionPair(a, mapped, i, j, spec, perm.tolist(), move, [], i, j,
                                  a.get_potential_energy(), b.get_potential_energy()))
    return sorted(pairs, key=lambda p: (max(p.is_energy, p.fs_energy), p.total_move))


@cooperative
def diffuse(engine, prepared, folder, name, initial, raw, opts, outputs, emit):
    start = perf_counter()
    folder.mkdir()
    config = folder/"config.json"
    _write(config, {})
    pairs = migration_pairs(initial, read(prepared, format="vasp"), name,
                            opts["overlap_factor"], raw.get("min_hop", .5), raw.get("max_hop", 4.))
    if opts["save_pairs"]:
        _save(folder, pairs, ADS, GRAPH)
    emit("migration_pairs", count=len(pairs))
    profile = opts["ts_profile"]
    controls = ts_controls(profile, opts["ts_options"])
    report = dict(min_pairs=opts["min_pairs"], good_target=opts.get("good_target"),
                  verified_target=opts.get("verified_target"),
                  ts_window=_ts_window(profile, opts["ts_window"]), ts_slots=opts["ts_slots"],
                  attempts=[], diffusion_hits=[], initial_reused=True, ts_options=controls)
    run = DissociationRun(report, initial, SimpleNamespace(pairs=pairs))
    ready = perf_counter()
    report["status"] = yield from _search(engine, run, folder, config, opts["max_pairs"], controls,
                               False, emit, outputs)
    report["seconds"] = dict(endpoints_and_pairing=ready-start, search=perf_counter()-ready-report.get("parallel_wait_s", 0.))
    report["counts"] = write_indexes(folder, report["diffusion_hits"])
    _write(folder/"summary.json", report)
    return report
