import json
from types import SimpleNamespace as NS

import pytest
from ase import Atoms

from catpipe_engine import AutoTSResult, Engine
from catpipe_engine._chem import is_generator


@pytest.fixture
def workflow(monkeypatch,tmp_path):
    a = Atoms("CO",positions=[[1,1,1],[2.1,1,1]],cell=[10]*3,pbc=True)
    b = a.copy()
    b.positions[1,0] = 4
    pair = NS(initial=a,final=b,reaction={"type":"dissociate"},is_index=0,fs_index=1,
              is_member=3,fs_member=5,total_move=1.9,permutation=[0,1])
    def endpoint():
        return NS(frames=[a],results=[NS(converged=True)],indices={"clean":[0],"recog":[0]})
    initial,final = endpoint(),endpoint()
    final.pairs = [pair]*4
    monkeypatch.setattr(is_generator,"ads_generator",lambda *args,**kw:NS(ads_stru=[a]))
    def dissociate(inputs,*args,**kwargs):
        assert inputs is initial
        return final
    def execute(statuses,**kw):
        cases = iter(statuses)
        def auto_ts(x,y,**opts):
            assert x is a and y is b
            status = next(cases)
            if isinstance(status,Exception):
                raise status
            r = AutoTSResult(status=status,report={"status":status})
            if status in ("good","final_rejected"):
                r.neb = NS(images=[a,b],energies=[-3.,-2.])
                r.dimer = NS(structure=a,energy=-1.)
                r.report.update(energies_eV=[-3.,-2.],energy_eV=-1.,barrier_eV=2.,
                                reverse_barrier_eV=1.,final={"quality":"medium" if not r.good else "good"})
            return r
        engine = NS(optimize_catpipe=lambda *args,**kwargs:initial,dissociate=dissociate,auto_ts=auto_ts)
        return Engine.run_dissociation(engine,"slab",tmp_path/"run",reactant="CO",products=["C","O"],**kw)
    return execute,initial,final


def test_search_and_stop(workflow,tmp_path):
    run = workflow[0]([ValueError("Unresolved path collision: test"),"final_rejected","good"])
    assert run.good and run.selected.good
    root = tmp_path/"run"
    report = json.loads((root/"summary.json").read_text())
    assert report["selected_priority"] == 2 and report["energies"]["reaction_eV"] == 1
    assert report["attempts"][0]["status"] == "path_collision"
    assert (root/"TSstr.arc").exists() and not (root/"candidate.arc").exists()
    with pytest.raises(FileExistsError):
        workflow[0]([])


@pytest.mark.parametrize("status,expected",[("final_rejected","medium"),("screen_rejected","failed")])
def test_search_limit(workflow,tmp_path,status,expected):
    run = workflow[0]([status],max_pairs=1)
    assert not run.good and run.report["status"] == expected
    assert not (tmp_path/"run/TSstr.arc").exists()
    assert (tmp_path/"run/candidate.arc").exists() == (expected=="medium")


@pytest.mark.parametrize("status",["no_candidates","no_initial","no_final","no_pairs"])
def test_missing_structures(workflow,monkeypatch,status):
    execute,initial,final = workflow
    if status=="no_candidates":
        monkeypatch.setattr(is_generator,"ads_generator",lambda *args,**kw:NS(ads_stru=[]))
    elif status=="no_initial":
        initial.indices["recog"] = []
    elif status=="no_final":
        final.indices["recog"] = []
    else:
        final.pairs = []
    run = execute([])
    assert run.report["status"] == status and not run.report["attempts"]


def test_input_errors(workflow):
    with pytest.raises(ValueError,match="max_pairs"):
        workflow[0]([],max_pairs=0)
    with pytest.raises(ValueError,match="controls"):
        workflow[0]([ValueError("Invalid auto-ts controls")])


def test_slab_indices_past_inserted_carbon():
    from catpipe_engine.workflow import _slab_constraints
    gen = NS(slab=NS(element_num=[2,1,1]),ads_stru=[NS(element_num=[2,2,1,1])])
    assert _slab_constraints(gen,[3],[0,1,2]) == ([4],[0,1,2,3,5])


def test_connectivity_mismatch_moves_to_next_pair(workflow):
    run = workflow[0](["connectivity_failed","good"],ts_options={"connect":True})
    assert run.good and run.report["selected_priority"] == 1


def test_multipeak_archive(tmp_path):
    from catpipe_engine.workflow import _archive, _energies
    a = Atoms("CO",positions=[[1,1,1],[2.1,1,1]],cell=[10]*3,pbc=True)
    child = AutoTSResult(status="good",report=dict(reaction={"type":"dissociate"},
        active=[1],energies_eV=[-2.,-1.],energy_eV=0.,barrier_eV=2.,reverse_barrier_eV=1.),
        neb=NS(images=[a,a],energies=[-2.,-1.]),dimer=NS(structure=a,energy=0.))
    result = AutoTSResult(status="good",segments=[child,child])
    _archive(result,tmp_path)
    assert _energies(result)["segments"][1]["reaction_eV"] == 1.
    assert json.loads((tmp_path/"segment_00/reaction.json").read_text())["fixed_indices"] == [0]
    assert (tmp_path/"segment_01/TSstr.arc").exists()
    assert not (tmp_path/"TSstr.arc").exists()


def test_adaptive_repeated_saddle(workflow,tmp_path):
    run = workflow[0](["good","good","good"],max_pairs=3,good_target=2)
    assert run.good and run.report["ts_groups"]==1
    assert len(run.report["dissociation_hits"])==3
    assert not run.report["target_met"] and run.report["stop_reason"]=="budget"
    assert (tmp_path/"run/good_002/TSstr.arc").is_file()


def test_adaptive_minimum(workflow):
    run = workflow[0](["good","screen_rejected"],min_pairs=2)
    assert run.good and run.report["target_met"]
    assert len(run.report["attempts"])==2


def test_screen_profile(workflow):
    run = workflow[0](["good"],ts_profile="co-screen",ts_options={"neb_steps":100})
    assert run.report["ts_options"]==dict(full_check=False,endpoint_fmax=.05,n_images=3,max_images=7,neb_steps=100,mass_weighted_screen=True)


def test_fast_queue_respects_minimum(workflow, monkeypatch):
    from catpipe_engine import workflow as mod
    execute, _, final = workflow
    calls = []
    original = mod._search

    def intercept(engine, *args):
        def batch(pairs, **kw):
            calls.append((len(pairs),kw["slots"],kw["neb_steps"],kw["dynamic"]))
            return [AutoTSResult("path_collision",dict(reason="Endpoint collision: test")),
                    engine.auto_ts(*pairs[1][:2])]
        engine.auto_ts_batch = batch
        return original(engine,*args)

    monkeypatch.setattr(mod,"_search",intercept)
    result = execute(["good"],ts_profile="co-fast",min_pairs=2,max_pairs=4,ts_slots=3,ts_window=4)
    assert calls == [(2,3,30,False)]
    assert result.good and result.report["target_met"]
    assert [x["status"] for x in result.report["attempts"]]==["path_collision","good"]


@pytest.mark.parametrize("size,reason", [(310, "budget"), (7, "queue_exhausted")])
def test_verified_limit(workflow, size, reason):
    execute, _, final = workflow
    final.pairs = [final.pairs[0]] * size
    n = min(size, 300)
    report = execute(["screen_rejected"] * n, max_pairs=300, verified_target=5).report
    assert len(report["attempts"]) == n
    assert report["stop_reason"] == reason and not report["target_met"]


@pytest.mark.parametrize("kind,expected", [("verified", [5, 3]), ("good", [5, 2])])
def test_unique_target_batches(workflow, monkeypatch, kind, expected):
    import catpipe_engine.workflow as mod
    execute, _, final = workflow
    final.pairs *= 80
    original = mod._search
    calls = []
    sequence = iter([(1, False), (1, True), (1, True), (2, False),
                     (3, True), (4, True), (5, True), (2, True)])

    def hit():
        distance, verified = next(sequence)
        a = final.frames[0].copy()
        a.positions[1, 0] = 1 + distance * .8
        return NS(good=True, status="good", segments=[], verified=verified,
                  dimer=NS(energy=-1., structure=a), report={})

    def intercept(engine, *args):
        def batch(pairs, **kw):
            calls.append(len(pairs))
            return [hit() for _ in pairs]
        engine.auto_ts_batch = batch
        engine.auto_ts = lambda *a, **kw: batch([a])[0]
        return original(engine, *args)

    monkeypatch.setattr(mod, "_search", intercept)
    monkeypatch.setattr(mod, "_archive", lambda *a: None)
    monkeypatch.setattr(mod, "_energies", lambda *a: {})
    monkeypatch.setattr(mod, "archive_hit", lambda root, key, child, data: dict(data, key=key, verification=dict(verified=child.verified, matched=False)))
    report = execute([], max_pairs=300, ts_window=9, **{kind+"_target": 5}).report
    assert calls == expected
    assert report["target_met"] and report["stop_reason"] == "target"
    assert report["good_groups"] == 5
    assert report["verified_groups"] == (5 if kind == "verified" else 4)
    assert len(report["attempts"]) == sum(expected)


def test_replay_queue_survives_early_stop(workflow,tmp_path):
    import numpy as np
    from ase.constraints import FixAtoms
    from catpipe_engine.pair_archive import load_pair, replay_pair

    execute, _, final = workflow
    p = final.pairs[0]
    p.initial.set_constraint(FixAtoms(indices=[1]))
    p.final.positions[0,0] += 10.1234567890123
    p.permutation = [1,0]
    run = execute(["screen_rejected","good"],max_pairs=3,ts_options={"neb_steps":42})
    root = tmp_path/"run"
    assert len(run.report["attempts"]) == 2
    assert run.report["pair_archive"]["count"] == 3
    a,b,row,opts = load_pair(root,2)
    assert row["fs_member"] == 5 and row["permutation"] == [1,0]
    assert a.constraints[0].get_indices().tolist() == [1] and not b.constraints
    np.testing.assert_array_equal(b.positions,p.final.positions)
    np.testing.assert_array_equal(a.numbers,p.initial.numbers)
    np.testing.assert_array_equal(a.pbc,p.initial.pbc)
    np.testing.assert_array_equal(a.cell,p.initial.cell)
    engine = NS(auto_ts=lambda x,y,**opts:opts)
    result = replay_pair(engine,root,0,neb_steps=80)
    assert result["reaction"] == p.reaction and result["neb_steps"] == 80
    assert opts["neb_steps"] == 42
    assert opts["mass_weighted_screen"] is True
    assert replay_pair(engine,root,0,verify=False)["mass_weighted_screen"] is False
    assert replay_pair(engine,root,0,mass_weighted_screen=False)["mass_weighted_screen"] is False
    for index in [-1,3]:
        with pytest.raises(IndexError):
            load_pair(root,index)
