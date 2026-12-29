import json
import numpy as np
import pytest

from catpipe_engine.adaptive_umbrella import (
    Refinement, assess, propose, adaptive_umbrella,
)
from catpipe_engine.slow_growth import KB


def batch(centers=None, spring=8., steps=3000, seed=11, **options):
    if centers is None:
        centers = np.linspace(.65,1.65,11)
    q = np.asarray(centers)
    rec = np.zeros((steps+1,len(q),7))
    rec[:,:,0] = np.random.default_rng(seed).normal(
        q, np.sqrt(KB*300/spring), size=rec.shape[:2])
    return dict(centers=q, temperature=300., spring=spring, equil=0, records=rec,
                native_s=1., exchange=np.full((2,len(q)-1),10))


def test_flat_profile_passes_and_weak_half_fails():
    controls = Refinement(bins=80)
    good = batch()
    report, pairs, curves, fits = assess([good],controls)
    assert report["diagnostics_passed"] and not report["barrier_convergence_assessed"]
    assert pairs.shape == (10,7) and curves.shape == (11,4)
    assert np.allclose(curves[0,1:],0.)
    assert propose(report,controls,.1,8.,0,[]) == (None,"diagnostics_passed")
    good["records"][1501:,6:,0] += .5
    report = assess([good],controls)[0]
    assert not report["diagnostics_passed"]
    assert report["weak_pairs"][0]["overlap"][2]==0.
    assert report["endpoint_eV"][2] is None


def test_refinement_plan_and_limits():
    config = Refinement(max_end=6.15)
    report = dict(diagnostics_passed=False,start_A=.65,end_A=4.65,
                  weak_pairs=[dict(left_A=3.15,right_A=3.25)],issues=["weak_overlap"])
    plan,reason = propose(report,config,.1,8.,0,[])
    assert reason is None and plan["spring"] == 22.
    np.testing.assert_allclose(plan["centers"],np.linspace(2.95,3.45,11))
    smaller,_ = propose(report,config,.1,8.,30,[plan])
    assert len(smaller["centers"])==3
    assert propose(report,config,.1,8.,32,[])[1]=="budget_exhausted"
    assert propose(report,config,.1,8.,0,[plan]*3)[1]=="budget_exhausted"
    report.update(weak_pairs=[], issues=["no_plateau"])
    assert propose(report,Refinement(),.1,8.,0,[])[1]=="range_limit"
    tail,_ = propose(report,config,.1,8.,0,[])
    assert tail["centers"][-1]==5.65 and tail["reason"]=="extend_tail"
    report.update(end_A=5.65)
    tail,_ = propose(report,config,.1,8.,0,[])
    assert tail["centers"][-1]==6.15
    report.update(issues=["split_drift"])
    assert propose(report,config,.1,8.,0,[])[1]=="increase_sampling"


def test_different_spring_and_mismatch():
    extra = batch(np.linspace(1.,1.3,7),spring=22.,seed=33)
    report = assess([batch(),extra], Refinement(bins=60))[0]
    assert report["states"]==18 and all(report["solved"])
    with pytest.raises(ValueError,match="counts"):
        assess([batch(steps=1000),extra],Refinement())
    extra["temperature"] = 200.
    with pytest.raises(ValueError,match="Temperature"):
        assess([batch(),extra],Refinement())


def test_reject_drift_and_contact():
    run = batch()
    run["records"][1501:,:,0] += .03
    run["records"][:,-1,1] = 1.
    report = assess([run],Refinement(bins=70))[0]
    assert "split_drift" in report["issues"] and "no_plateau" in report["issues"]
    assert not report["diagnostics_passed"]


def test_loop_writes_and_respects_budget(tmp_path):
    class Fake:
        def __init__(self):
            self.calls=[]
        def enhanced_sample(self, atoms, **kw):
            self.calls.append(kw)
            data=batch(**kw)
            data["records"][:,-1,1]=2.
            return data

    engine=Fake()
    dst=tmp_path/"auto"
    kw=dict(centers=np.linspace(.65,1.65,11),steps=3000,seed=5,
            controls=Refinement(max_added=5,max_end=3.,bins=60))
    final=adaptive_umbrella(engine,None,dst,**kw)
    assert len(engine.calls)==2 and engine.calls[1]["seed"]==6
    assert final["stop"]=="budget_exhausted" and final["added_windows"]==5
    assert (dst/"round_01"/"raw.npz").is_file()
    assert json.loads((dst/"summary.json").read_text())==final
    with pytest.raises(FileExistsError):
        adaptive_umbrella(engine,None,dst,**kw)


@pytest.mark.parametrize("options",[dict(max_rounds=-1),dict(max_added=-5),dict(min_overlap=2),
                                    dict(half_overlap=0),dict(max_end=.3),dict(bins=0)])
def test_bad_controls(options):
    with pytest.raises(ValueError):
        Refinement(**options).validate(4.)


def test_resume_at_batch_boundary(tmp_path):
    class Interrupt:
        calls = 0
        def enhanced_sample(self, atoms, **kw):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("interrupted")
            data = batch(**kw)
            data["records"][:,-1,1] = 1.
            return data

    e = Interrupt()
    path = tmp_path/"run"
    kw = dict(centers=np.linspace(.65,1.65,11),steps=3000,equil=0,
              controls=Refinement(max_added=5,max_end=3.,bins=60))
    with pytest.raises(RuntimeError,match="interrupted"):
        adaptive_umbrella(e,None,path,**kw)
    with pytest.raises(ValueError,match="changed"):
        adaptive_umbrella(e,None,path,**kw,resume=True,seed=9)
    result = adaptive_umbrella(e,None,path,**kw,resume=True)
    assert result["added_windows"]==5 and e.calls==3
    assert adaptive_umbrella(e,None,path,**kw,resume=True)==result
    assert e.calls==3


def test_metal_rise_and_exchange():
    data=batch()
    data["records"][123,1,3]=1.8
    data["exchange"][1,2]=0
    controls=Refinement()
    report=assess([data],controls)[0]
    assert report["zero_exchanges"]==[[0,2]]
    assert "metal_lift" in report["issues"]
    assert propose(report,controls,.1,8.,0,[])[1]=="inspect_surface"


def test_invalid_extension_fails_before_sampling(tmp_path):
    from ase import Atoms
    slab=Atoms("FeC", positions=[[0,0,2],[0,0,4]], cell=[8,8,12],pbc=True)
    with pytest.raises(ValueError,match="periodic"):
        adaptive_umbrella(None, slab, tmp_path/"unsafe", centers=[1.,2.],
                          controls=Refinement(max_end=6.), steps=200)
    assert not (tmp_path/"unsafe").exists()
