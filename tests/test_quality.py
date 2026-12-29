"""Evidence and ranking tests for full-active TS review."""
import csv
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from catpipe_engine import AutoTSResult, auto_ts, verification
from catpipe_engine.campaign_results import rebuild
from catpipe_tools.quality import grade, rank, strict_status


def evidence(**overrides):
    return {**dict(dimer_converged=True, active_indices=[0, 1, 2], frequency_indices=[0, 1, 2],
                   threshold_cm1=10., imaginary_cm1=[-500.], mode_quality="good",
                   downhill_mode="full"), **overrides}


def hit(key="x", energy=-3., **extra):
    return dict(key=key, ts_eV=energy, verification=dict(verified=True, matched=False), **extra)


@pytest.mark.parametrize("change,reason", [
    ({"frequency_indices": [1, 2]}, "incomplete_scope"),
    ({"imaginary_cm1": [-500., -27.]}, "not_first_order"),
    ({"imaginary_cm1": []}, "not_first_order"),
    ({"imaginary_cm1": [-10.]}, "invalid_frequency"),
    ({"imaginary_cm1": [float("nan")]}, "invalid_frequency"),
    ({"dimer_converged": False}, "missing_convergence"),
    ({"mode_quality": "medium"}, "mode_rejected"),
    ({"downhill_mode": "local"}, "missing_full_downhill"),
    ({"mass_assisted": True}, "bond_mismatch"),
])
def test_require_evidence(change, reason):
    h = hit(strict_check=evidence(**change))
    assert strict_status(h) == reason
    assert grade(h)["quality"] == "verified"


def test_legacy_and_segment():
    old = hit(frequency_scope="full", strict_verified=True)
    assert strict_status(old) == "not_checked"
    assert rank([old])["strict_verified"] is None
    for flags in (dict(segment=0), dict(complete_path=False)):
        assert not any(rank([hit(strict_check=evidence(), **flags)]).values())
    a = hit("a", strict_check=evidence())
    b = hit("b", strict_check=evidence())
    assert rank([b, a])["strict_verified"] is a


@pytest.mark.parametrize("scope,full_mode,expected", [
    (True, "good", "strict_verified"), (True, "bad", "verified"), (False, "good", "verified")
])
def test_refine_full_rules_and_downhill(monkeypatch, scope, full_mode, expected):
    a = Atoms("FeCO", positions=[[1, 1, 1], [3, 3, 3], [4.8, 3, 3]], cell=[10]*3, pbc=True)
    band = NS(images=[a]*3, energies=[0., 2., 1.], climbing_index=1, peak_index=1,
              forces=np.zeros((1, 3, 3)), mode=np.ones((3, 3)))
    r = AutoTSResult(neb=band, report=dict(reaction=dict(type="dissociate"), seconds={}))
    def vib(ids):
        return NS(active_indices=np.array(ids), frequencies_cm1=np.array([-520.]),
                  imaginary_indices=[0], evaluations=6*len(ids), mode=lambda: np.ones((3, 3))/3)
    local, full = vib([1, 2]), vib([0, 1, 2])
    rules = NS(indices=lambda a: [1, 2], classify=lambda a, v: dict(
        quality=full_mode if v is full else "good"))
    def down(d, v, **kw):
        assert v is (full if scope else local)
        return NS(status="mismatch", distances=[])
    engine = NS(frequency=lambda a, active_indices, **kw: full if len(active_indices)==3 else local,
                connectivity=down)
    monkeypatch.setattr(verification, "verify_dissociation", lambda *a: dict(verified=True, matched=False))
    job = auto_ts._refine(engine, r, rules, np.arange(3), strategy="tangent", handoff_fmax=1.5,
                          dimer_steps=100, dimer_fmax=.01, delta=.003, imaginary_threshold=10.,
                          full_check=scope, connect=False, tolerance=.2)
    assert next(job)[0] == "dimer"
    with pytest.raises(StopIteration):
        job.send((NS(status="converged", converged=True, structure=a, steps=20, fmax=.009, energy=1.5), .1))
    assert r.verified and r.good and r.report["quality"] == expected
    assert r.strict_verified == (expected == "strict_verified")


def test_three_distinct_minima(tmp_path):
    folder = tmp_path/"dissociate/CO"
    folder.mkdir(parents=True)
    (folder/"summary.json").write_text("{}")
    records = []
    for i, energy in enumerate([-5., -4., -3., -6.]):
        a = Atoms("CO", positions=[[1,1,1],[2.8,1,1]], cell=[10]*3, pbc=True)
        def endpoint(delta):
            return NS(structure=a, relaxation=NS(energy=energy-delta))
        report = dict(verification=dict(verified=i>0, matched=False, initial_sign=1))
        if i >= 2:
            report["strict_check"] = evidence(active_indices=[0,1], frequency_indices=[0,1])
        result = AutoTSResult(status="good", report=report, dimer=NS(energy=energy, structure=a),
                              connectivity=NS(plus=endpoint(1.), minus=endpoint(2.)))
        records.append(verification.archive_hit(folder, f"p{i}", result,
                                               dict(group=i, segment=0 if i==3 else None)))
    counts = verification.write_indexes(folder, records)
    assert [counts[k] for k in ("good","verified","strict_verified")] == [4,3,2]
    row = dict(name="CO", type="dissociate", state="verified", counts=counts)
    summary = dict(jobs=[row], species={}, surface=dict(energy=-8.))
    for _ in range(2):
        db = rebuild(tmp_path, summary)
        assert db["barrier"]["CO"] == dict(good=-5., verified=-4., strict_verified=-3.)
    assert row["strict_verified_groups"] == 1
    assert row["strict_review"] == "passed"
    assert len(read(folder/"strict_verified/p2/IS_TS_FS.arc", ":", format="dmol-arc")) == 3
    assert (folder/"best_strict_verified/TSstr.arc").exists()
    with (tmp_path/"results/best_strict_verified_ts.csv").open() as stream:
        assert [r["key"] for r in csv.DictReader(stream)] == ["p2"]
    assert json.loads((tmp_path/"results/quality.json").read_text())["coverage"]["strict_verified"] == 1
