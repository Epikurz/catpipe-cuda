"""TS distance relaxation applies only to the specified dissociating hydrogen."""
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from catpipe_engine.ts_rules import CatPipeRules


def classify(tmp_path, species, length, *, freq=-500., sign=-1):
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    x, y = species
    a = Atoms(species, positions=[[1,1,1],[2.0 if species=="OH" else 2.12,1,1]], cell=[12]*3, pbc=True)
    rules = CatPipeRules(a, a, cfg, dict(type="dissociate", is_name=species,
                         fs_name1=x, fs_name2=y, broken_bond=[1,0]))
    a.positions[1,0] = 1+length
    v = np.array([[.9,0.,0.],[sign,0.,0.]])
    return rules.classify(a, SimpleNamespace(frequencies_cm1=[freq], mode=lambda:v))


@pytest.mark.parametrize("species,cutoff", [("CH",1.819), ("OH",1.649)])
def test_target_hydrogen_limit(tmp_path, species, cutoff):
    hit = classify(tmp_path, species, cutoff-.001)
    assert hit["quality"] == "good"
    assert hit["target_bond_limit_A"] == pytest.approx(cutoff)
    assert hit["bonds"][0]["distance_A"] == pytest.approx(cutoff-.001)
    assert classify(tmp_path, species, cutoff+.001)["quality"] == "bad"


def test_other_ts_checks_unchanged(tmp_path):
    assert classify(tmp_path, "CO", 2.30)["quality"] == "bad"
    assert classify(tmp_path, "CO", 2.20)["quality"] == "good"
    assert classify(tmp_path, "CH", 1.73, freq=-400.)["reason"] == "weak_mode"
    assert classify(tmp_path, "CH", 1.73, sign=1)["quality"] != "good"


def test_only_target_pair_extended(tmp_path):
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    a = Atoms("HCHH", positions=[[3,3,4.1],[3,3,3],[4.1,3,3],[3,4.1,3]], cell=[12]*3, pbc=True)
    ts = a.copy()
    ts.positions[2,0] = 4.73
    v = np.array([[0.,0,0],[-.5,0,0],[1.,0,0],[0.,0,0]])
    for pair, expected in [([1,2],"good"), ([1,3],"bad")]:
        rules = CatPipeRules(a,a,cfg,dict(type="dissociate", is_name="CH3",
                             fs_name1="CH2",fs_name2="H",broken_bond=pair))
        verdict = rules.classify(ts,SimpleNamespace(frequencies_cm1=[-490.],mode=lambda:v))
        assert verdict["quality"] == expected
