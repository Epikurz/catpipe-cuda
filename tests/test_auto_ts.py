from types import SimpleNamespace as NS

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from catpipe_engine import auto_ts as module
from catpipe_engine.ts_rules import _projection, write_arc


def test_images():
    assert module.image_count(.1,.55,3,9)==3
    assert module.image_count(2.37,.55,3,9)==5
    assert module.image_count(10,.55,3,9)==9


def test_arc_and_projection(tmp_path):
    a = Atoms("CFe",positions=[[0,0,0],[9,1,0]],cell=[10]*3,pbc=True)
    write_arc(tmp_path/"uncm.arc",[(a,0.),(a,1.)])
    ab = read(tmp_path/"uncm.arc",":",format="dmol-arc")
    assert len(ab)==2 and ab[0]==a
    v = np.array([[1.,-1.,0.],[0.,0.,0.]])/np.sqrt(2)
    assert _projection(a,v,[0],[1])[0] == pytest.approx(1.)
    assert _projection(a,v,[0],[]) == (0.,0.)


@pytest.mark.parametrize("case,expected",[
    ("pass","good"),("default","good"),("rescue","good"),("weak","screen_rejected"),("force","peak_force_limit"),
    ("reject","final_rejected"),("second","not_first_order"),
    ("wrong","connectivity_failed"),("tangent","good"),("dimer","dimer_failed"),
    ("endpoint","endpoint_limit"),("missing","no_climbing_peak")])
def test_auto_ts(monkeypatch,case,expected):
    a = Atoms("CCFe",positions=[[1,1,1],[2,1,1],[3,3,3]],cell=[12]*3,pbc=True)
    b = a.copy()
    b.positions[1,0] += 1.
    axis = np.zeros((3,3))
    axis[0,0] = 1
    calls = []
    def classify(x,v):
        fail = (case=="rescue" and not "dimer" in calls) or case=="weak" or (case=="reject" and "dimer" in calls)
        return dict(quality="bad" if fail else "good",frequency_cm1=-500.,good_below_cm1=-100)
    rules = NS(ids=[0,1],indices=lambda a:[0,1],classify=classify)
    monkeypatch.setattr(module,"CatPipeRules",lambda *args,**kwargs:rules)
    def optimize(ends,**opts):
        return [NS(converged=case!="endpoint",steps=2,energy=0.,fmax=.01,positions=x.positions) for x in ends]
    def neb(*ends,**kwargs):
        assert kwargs["steps"]==60
        return NS(images=[a,a,b],steps=60,fmax=.3,status="step_limit",
                  preparation=NS(report={}),energies=np.array([0.,1.,0.]),
                  climbing_index=None if case=="missing" else 1,peak_index=1,
                  forces=axis[None]*(.6 if case=="force" else .1),mode=-axis)
    def frequency(x,active_indices,**kw):
        calls.append("freq")
        values = np.array([-500.,-20.] if case=="second" and len(active_indices)==3 else [-500.])
        return NS(mode=lambda:axis,frequencies_cm1=values,imaginary_indices=np.arange(len(values)),
                  active_indices=active_indices,evaluations=len(active_indices)*6)
    def dimer(x,mode,**kw):
        np.testing.assert_array_equal(mode,-axis if case in ("tangent","rescue") else axis)
        calls.append("dimer")
        return NS(status="test",steps=5,energy=.9,converged=case!="dimer",structure=x,fmax=.001)
    engine = NS(neb=neb,optimize=optimize,frequency=frequency,dimer=dimer,
                connectivity=lambda *args,**kw:NS(status="test",connected=case!="wrong",distances={}))
    opts = {} if case=="default" else dict(connect=True)
    r = module.auto_ts(engine,a,b,config="",reaction={},**opts,strategy=case if case in ("tangent","rescue") else "screen")
    assert r.status==expected
    assert r.good == (expected=="good")
    if case=="weak":
        assert calls==["freq"]
    if case=="default":
        assert r.connectivity is None and r.report["connectivity"]=="not_run"
    if case=="wrong":
        assert r.report["catpipe_good"] and not r.good
    if case=="pass":
        assert calls==["freq","dimer","freq","freq"]


def test_catpipe_h_transfer(tmp_path):
    from catpipe_engine.ts_rules import CatPipeRules
    a = Atoms("CHO",positions=[[1,1,1],[2.1,1,1],[3.2,1,1]],cell=[10]*3,pbc=True)
    (tmp_path/"ads.json").write_text("{}")
    cfg = tmp_path/"config.json"
    cfg.write_text('{"adsjson":"ads.json"}')
    rules = CatPipeRules(a,a,cfg,dict(type="transfer",X="H",is_atoms_A=[0,1],is_atoms_B=[2]))
    v = np.zeros((3,3))
    v[1,0] = 1.
    vib = NS(mode=lambda:v,frequencies_cm1=np.array([-500.]))
    assert rules.classify(a,vib)["quality"]=="good"
    vib.frequencies_cm1[0] = -400.
    assert rules.classify(a,vib)["quality"]=="medium"
    v[1] = [0.,1.,0.]
    assert rules.classify(a,vib)["quality"]!="good"


def test_catpipe_o_transfer(tmp_path):
    from catpipe_engine.ts_rules import CatPipeRules
    a = Atoms("COC",positions=[[1,1,1],[2.3,1,1],[4.6,1,1]],cell=[12]*3,pbc=True)
    b = a.copy()
    b.positions[1,0] = 3.3
    (tmp_path/"ads.json").write_text("{}")
    cfg = tmp_path/"config.json"
    cfg.write_text('{"adsjson":"ads.json"}')
    rules = CatPipeRules(a,b,cfg,dict(type="transfer",X="O",is_atoms_A=[0,1],is_atoms_B=[2]))
    v = np.zeros((3,3))
    v[1,0] = 1.
    ts = a.copy()
    ts.positions[1,0] = 2.8
    vib = NS(mode=lambda i=0:v,frequencies_cm1=np.array([-200.,60.]))
    assert rules.classify(ts,vib)["quality"]=="good"
    vib.frequencies_cm1[1] = -80.
    assert rules.classify(ts,vib)["quality"]!="good"


@pytest.mark.parametrize("case",["all","partial","count","nested","valley_limit"])
def test_segment_dispatch(monkeypatch,case):
    a = Atoms("CC",positions=[[0,0,0],[1,0,0]],cell=[10]*3,pbc=True)
    b = a.copy()
    b.positions[1,0] += 1.
    def rules(initial,final,config,reaction,**kw):
        return NS(ids=[0,1],kind=reaction["type"])
    monkeypatch.setattr(module,"CatPipeRules",rules)
    def optimize(ends,**kw):
        return [NS(converged=True,steps=1,fmax=.01,positions=x.positions,energy=0.) for x in ends]
    def band():
        return NS(images=[a,a,b],status="converged",fmax=.01,steps=3,
                  energies=np.array([0.,1.,0.]),preparation=NS(report={}),
                  profile=dict(valleys=[]),segments=[])
    main = band()
    main.profile = dict(valleys=[2],split="completed")
    main.segments = [band(),band()]
    if case=="nested":
        main.segments[0].profile["valleys"]=[2]
    if case=="valley_limit":
        main.segments=[]
        main.profile["split"]="valley_limit"
    def refine(engine,child,rule,active,**kw):
        yield from ()  # No Dimer request in this dispatch-only fixture.
        assert rule.kind==child.report["reaction"]["type"]
        fail = case=="partial" and rule.kind=="diffuse"
        child.status = "screen_rejected" if fail else "good"
        child.report.update(status=child.status,catpipe_good=child.good)
    monkeypatch.setattr(module,"_refine",refine)
    specs = [dict(type="diffuse"),dict(type="dissociate")]
    if case=="count":
        specs.append(dict(type="diffuse"))
    e = NS(optimize=optimize,neb=lambda *args,**kwargs:main)
    result = module.auto_ts(e,a,b,config="",reaction=specs[1],
                            segment_reactions=None if case=="valley_limit" else specs)
    assert result.status==dict(all="good",partial="partial",count="segment_count_mismatch",
                               nested="partial",valley_limit="valley_limit")[case]
    if case in ("partial","nested"):
        assert result.report["good_segments"]==[1]


def test_queue_order_and_rejected_candidates(monkeypatch):
    frames = [Atoms("CC", positions=[[0,0,0],[1,0,0]], cell=[10]*3, pbc=True) for _ in range(5)]
    for i, a in enumerate(frames):
        a.info["key"] = i
    pairs = []
    for a in frames:
        b = a.copy()
        b.positions[1,0] += 1.
        pairs.append((a,b))
    calls = []
    rules = NS(ids=[0,1],indices=lambda a:[0,1],
               classify=lambda a,v:dict(quality="good",frequency_cm1=-500.,good_below_cm1=-100))
    monkeypatch.setattr(module,"CatPipeRules",lambda *args,**kwargs:rules)

    def optimize(ends,**opts):
        calls.append(("opt",len(ends),opts["batch_size"]))
        return [NS(converged=x.info["key"]!=2,steps=2,energy=0.,fmax=.01,positions=x.positions)
                for x in ends]

    def neb(a,b,**opts):
        peak = None if a.info["key"]==1 else 1
        return NS(images=[a,a,b],steps=60,fmax=.1,status="step_limit",preparation=NS(report={}),
                  energies=np.array([0.,1.,0.]),climbing_index=peak,peak_index=1,
                  forces=np.zeros((1,2,3)),mode=np.ones((2,3)))

    def dimer_batch(xs,modes,**opts):
        calls.append(("dimer",[x.info["key"] for x in xs],opts["batch_size"]))
        return [NS(status="converged",steps=1,energy=.9,converged=True,structure=x,fmax=.001)
                for x in xs]

    def frequency(x,active_indices,**opts):
        return NS(mode=lambda:np.ones((2,3)),frequencies_cm1=np.array([-500.]),
                  imaginary_indices=[0],active_indices=active_indices,evaluations=12)

    e = NS(optimize=optimize,neb=neb,dimer_batch=dimer_batch,frequency=frequency)
    r = module.auto_ts_batch(e,iter(pairs),window=4,slots=2,config="",reaction=dict(type="diffuse"))
    assert [x.status for x in r]==["good","no_climbing_peak","endpoint_limit","good","good"]
    assert calls==[("opt",8,2),("dimer",[0,3],2),("opt",2,2),("dimer",[4],2)]
    assert [x.dimer.structure.info["key"] for x in r if x.good]==[0,3,4]
    assert module.auto_ts_batch(e,[])==[]
    with pytest.raises(ValueError):
        module.auto_ts_batch(e,[],slots=0)


def test_batch_collision_and_multisegment_order(monkeypatch):
    def search(engine,a,b,*,reaction):
        ends, _ = yield "endpoints", (a,b), 20,.01
        assert ends==[a,b]
        if a==0:
            raise ValueError("Unresolved path collision: fixture")
        if a<0:
            raise ValueError("Other failure")
        items=[]
        for i in range(reaction["count"]):
            answer, _ = yield "dimer", (a,i), 50,.01
            items.append(answer)
        return module.AutoTSResult("good",dict(items=items))
    monkeypatch.setattr(module,"_search",search)
    engine=NS(optimize=lambda ends,**kw:ends,dimer_batch=lambda xs,ms,**kw:list(zip(xs,ms)))
    results=module.auto_ts_batch(engine,[(0,1,{}),(1,2,dict(count=2)),(3,4,dict(count=1))])
    assert results[0].status=="path_collision"
    assert results[1].report["items"]==[(1,0),(1,1)]
    assert results[2].report["items"]==[(3,0)]
    with pytest.raises(ValueError,match="Other failure"):
        module.auto_ts_batch(engine,[(-1,0,{})])


def test_queue_release_requires_idle_blocks(monkeypatch):
    import torch
    from contextlib import nullcontext
    engine = NS(device=torch.device("cuda:0"))
    released = []
    monkeypatch.setattr(torch.cuda,"get_device_properties",lambda device:NS(total_memory=100))
    monkeypatch.setattr(torch.cuda,"memory_reserved",lambda device:80)
    monkeypatch.setattr(torch.cuda,"memory_allocated",lambda device:40)
    monkeypatch.setattr(torch.cuda,"device",lambda device:nullcontext())
    monkeypatch.setattr(torch.cuda,"empty_cache",lambda:released.append(True))
    assert not module._release_idle_memory(engine)
    assert released==[]
    monkeypatch.setattr(torch.cuda,"memory_allocated",lambda device:29)
    assert module._release_idle_memory(engine)
    assert released==[True]


@pytest.mark.parametrize("single", [True, False])
def test_idle_cuda_reclaim_after_window_shrinks(monkeypatch, single):
    """The last required TS uses auto_ts, even after a batched prefix."""
    engine = NS()
    releases = []
    def finish(engine, a, b, **kw):
        yield from ()
        return module.AutoTSResult("screen_rejected", {})
    monkeypatch.setattr(module, "_search", finish)
    monkeypatch.setattr(module, "_release_idle_memory",
                        lambda e: releases.append(e) or True)
    if single:
        result = module.auto_ts(engine, 0, 1)
    else:
        result, = module.auto_ts_batch(engine, [(0, 1, {})])
    assert result.status == "screen_rejected"
    assert releases == [engine]


def test_mass_screen_only_reweights_heavy_bond_with_mobile_hydrogen():
    from catpipe_engine.ts_rules import _heavy_bond_mode
    atoms = Atoms("COH")
    ids = [0,1,2]
    v = np.array([[.6,0,0],[-.3,0,0],[1.,0,0]])
    def weighted(pair):
        return _heavy_bond_mode(atoms, {"broken_bond":pair}, ids, v, atoms.get_masses())
    w = weighted([0,1])
    assert np.linalg.norm(w,axis=1).argmax() == 0
    assert v[0,0] == .6
    assert weighted([0,2]) is None
    assert weighted([0,3]) is None
    v[2,0] = 6.
    assert weighted([0,1]) is None
    v[2,0] = .1
    assert weighted([0,1]) is None


def test_mass_screen_requires_verification():
    with pytest.raises(ValueError,match="downhill verification"):
        module.auto_ts(None,None,None,config="",reaction={},mass_weighted_screen=True,verify=False)


@pytest.mark.parametrize("bond_matched", [True, False])
def test_mass_assisted_needs_exact_bond(monkeypatch,bond_matched):
    from catpipe_engine import verification
    a = Atoms("COH",positions=[[1,1,1],[2.8,1,1],[1,2,1]],cell=[10]*3,pbc=True)
    mode = np.array([[.4,0,0],[-.3,0,0],[.6,0,0]])
    band = NS(images=[a,a,a], energies=np.array([0.,2.,1.]), climbing_index=1,
              peak_index=1, forces=np.zeros((1,3,3)), mode=mode)
    r = module.AutoTSResult(neb=band,report=dict(reaction=dict(type="dissociate"),seconds={}))
    ids = np.arange(3)
    rules = NS(ids=ids,indices=lambda a:ids,classify=lambda *args:dict(quality="good",mass_assisted=True))
    vib = NS(active_indices=ids,frequencies_cm1=np.array([-430.]),imaginary_indices=[0],
             evaluations=18,mode=lambda:mode)
    engine = NS(frequency=lambda *a,**k:vib,connectivity=lambda *a,**k:NS(status="mismatch",distances=[]))
    monkeypatch.setattr(verification,"verify_dissociation",
                        lambda *a:dict(verified=True,bond_matched=bond_matched))
    job = module._refine(engine,r,rules,ids,strategy="screen",handoff_fmax=1.5,
                         dimer_steps=100,dimer_fmax=.01,delta=.003,imaginary_threshold=10.,
                         full_check=False,connect=False,tolerance=.2)
    what,(_,axis),*_ = next(job)
    assert what == "dimer"
    np.testing.assert_array_equal(axis,mode)
    with pytest.raises(StopIteration):
        job.send((NS(status="converged",converged=True,structure=a,steps=20,fmax=.009,energy=1.5),.1))
    assert r.good == r.verified == bond_matched
