from types import SimpleNamespace as NS

import numpy as np
import pytest
from ase import Atoms

from catpipe_engine import auto_ts as ts
from catpipe_engine.workflow import ts_controls, _energies


def test_controls():
    assert "retry" not in ts_controls("co-fast")
    assert ts_controls("adaptive")["retry"] == "auto"
    assert ts_controls("adaptive", {"n_images": 2})["min_images"] == 2
    assert ts_controls("adaptive", {"n_images": 7})["max_images"] == 7
    with pytest.raises(ValueError, match="retry controls"):
        ts.auto_ts(None, None, None, reaction={}, config="", retry_steps=0)


def test_seed_periodic_switch():
    a = Atoms("OOHH", positions=[[9,2,2],[2,2,2],[0,2,2],[3,2,2]], cell=[10]*3,pbc=True)
    b = a.copy()
    b.positions[2,0] = 1.0
    band = NS(images=[a,a,b])
    spec = dict(centers=[dict(x=2,donor=0,acceptor=1)],is_atoms_A=[0,2],is_atoms_B=[1,3])
    shift, index, seed, axis = ts._transfer_seed(band, spec, 1.2)
    assert index == 1 and shift == pytest.approx(.5)
    np.testing.assert_allclose(seed.get_distances(2,[0,1],mic=True), [1.225,1.225])
    np.testing.assert_allclose(axis[2], [1,0,0])
    assert np.count_nonzero(axis) == 1
    assert a.positions[2,0] == 0
    assert ts._transfer_seed(band, spec, .4) is None
    assert ts._transfer_seed(NS(images=[a,a,a]), spec, 1.2) is None


@pytest.mark.parametrize("case", ["success","collision","failed","first_good"])
def test_image_retry_reuses_endpoints(monkeypatch,case):
    a = Atoms("CO",positions=[[1.,1,1],[2.,1,1]],cell=[10]*3,pbc=True)
    b=a.copy()
    b.positions[1,0]+=1
    calls=[]
    monkeypatch.setattr(ts,"CatPipeRules",lambda *args,**kwargs:NS(ids=[0,1]))
    def relax(ends,**kwargs):
        calls.append("relax")
        return [NS(positions=x.positions,steps=1,converged=True,energy=0.,fmax=.01) for x in ends]
    def neb(*ends,**kw):
        calls.append((kw["n_images"],kw["steps"]))
        if len(calls)==3 and case=="collision":
            raise ValueError("Unresolved path collision: test")
        return NS(images=[a,a,b],energies=np.array([0.,1.,0.]),steps=1,
                  status="step_limit",fmax=.1,preparation=NS(report={}))
    def refine(engine,r,*args,**kw):
        yield from ()
        r.status = "good" if case=="first_good" or (case=="success" and len(calls)==3) else "screen_rejected"
        r.report["status"]=r.status
        return r
    monkeypatch.setattr(ts,"_refine",refine)
    engine=NS(optimize=relax,neb=neb)
    result=ts.auto_ts(engine,a,b,config="",reaction={"type":"dissociate"},**ts_controls("adaptive"))
    if case=="first_good":
        assert calls==["relax",(3,30)] and "retry" not in result.report
    else:
        assert calls==["relax",(3,30),(5,45)]
        assert result.good == result.report["retry"]["selected"] == (case=="success")
        assert result.report["initial_images"] == (5 if case=="success" else 3)
        if case=="collision":
            assert result.report["retry"]["retry_status"]=="path_collision"


def test_energy_reference_is_actual_downhill_pair():
    values = dict(initial_eV=-3.,ts_eV=-2.,final_eV=-4.,barrier_eV=1.,reverse_barrier_eV=2.)
    r = ts.AutoTSResult(report=dict(energies_eV=[-1.,-5.],barrier_reference="downhill",
                                     verification=dict(energies=values)))
    assert _energies(r) == dict(values,reference="downhill")


def test_dissociation_stretch_seed():
    a = Atoms("CO", positions=[[9,2,2],[.2,2,2]], cell=[10]*3, pbc=True)
    peak, end = a.copy(), a.copy()
    peak.positions[1,0] = .8
    end.positions[1,0] = 2.
    band = NS(images=[a,peak,end], energies=[0.,2.,1.])
    spec = dict(type="dissociate", broken_bond=[0,1])
    frame, mode, energy = ts._bond_seed(band, 1, spec, [0,1])
    assert frame is peak and energy == 2.
    np.testing.assert_allclose(mode, np.array([[-1.,0,0],[1.,0,0]])/np.sqrt(2))
    assert ts._bond_seed(band, 1, spec, [0,1,2]) is None
    assert ts._bond_seed(band, 1, dict(type="transfer"), [0,1]) is None
    assert ts._bond_seed(band, 1, dict(spec, broken_bond=[0,2]), [0,1]) is None
    end.positions[1,0] = .4
    assert ts._bond_seed(band, 1, spec, [0,1]) is None


def test_verified_only_and_mode_sensitive():
    from catpipe_engine.workflow import _VerifiedSaddles
    cache = _VerifiedSaddles()
    a = Atoms("FeCO",positions=[[1,1,1],[2,2,2],[3,2,2]],cell=[10]*3,pbc=True)
    mode = np.array([[0.,0,0],[1.,0,0],[-1.,0,0]])
    d = NS(energy=-5., structure=a, mode=mode)
    info = dict(reaction=dict(type="dissociate", is_name="CO"),active=[0,1,2],adsorbate=[1,2])
    r = ts.AutoTSResult(status="good", dimer=d, full=object(), report=info)
    cache.add("bad",r)
    assert cache.match(d,info) is None
    info["verification"] = dict(verified=True)
    cache.add("ref",r)
    b = a.copy()
    b.positions += .1
    b.positions[1,0] += 10
    candidate = NS(energy=-5.001, structure=b, mode=-mode)
    assert cache.match(candidate,info) == "ref"
    assert cache.match(candidate,dict(info,active=[1,2])) is None
    assert cache.match(candidate,dict(info,reaction=dict(type="transfer"))) is None
    candidate.mode = np.roll(mode,1,axis=1)
    assert cache.match(candidate,info) is None
    candidate.mode = mode
    candidate.energy = -5.01
    assert cache.match(candidate,info) is None
    candidate.energy = -5.
    b.positions[2,1] += .04
    assert cache.match(candidate,info) is None


def test_fast_controls_invalid():
    for opts in [dict(bond_handoff_fmax=-1.), dict(full_batch_size=0)]:
        with pytest.raises(ValueError):
            ts.auto_ts(None,None,None,config="",reaction={},**opts)


@pytest.mark.parametrize("full_check",[True,False])
def test_bond_handoff_requires_verified_downhill(monkeypatch,full_check):
    from catpipe_engine import verification
    a = Atoms("CO",positions=[[1,1,1],[2.2,1,1]],cell=[10]*3,pbc=True)
    peak, end = a.copy(), a.copy()
    peak.positions[1,0] += .5
    end.positions[1,0] += 1.
    band = NS(images=[a,peak,end], energies=np.array([0.,2.,1.]), climbing_index=1,
              peak_index=1, forces=np.array([[[2.,0,0],[0,0,0]]]), mode=None)
    spec = dict(type="dissociate", broken_bond=[0,1])
    r = ts.AutoTSResult(neb=band, report=dict(reaction=spec, seconds={}))
    ids = np.array([0,1])
    rules = NS(ids=ids, indices=lambda a:ids, classify=lambda *a:dict(quality="good"))
    vib = NS(active_indices=ids,frequencies_cm1=np.array([-600.]), imaginary_indices=[0],
             evaluations=12,mode=lambda:np.ones((2,3)))
    engine = NS(frequency=lambda *a,**k:vib, connectivity=lambda *a,**k:NS(status="mismatch",distances=[]))
    monkeypatch.setattr(verification,"verify_dissociation",lambda *a:dict(verified=False))
    job = ts._refine(engine,r,rules,ids,strategy="screen",handoff_fmax=1.5,bond_limit=3.5,
                     dimer_steps=150,dimer_fmax=.01,delta=.003,imaginary_threshold=10.,
                     full_check=full_check,connect=False,tolerance=.2)
    assert next(job)[0] == "dimer"
    assert r.report["direction"] == "bond_stretch"
    with pytest.raises(StopIteration):
        job.send((NS(status="converged",converged=True,structure=peak,steps=20,fmax=.009,energy=1.5),.1))
    assert not r.good and r.status == "unverified_seed"

def test_workflow_frequency_scope():
    for profile in ("default", "adaptive", "co-fast", "co-screen"):
        assert ts_controls(profile)["full_check"] is False
        assert ts_controls(profile, {"full_check":True})["full_check"] is True


def test_diffusion_neighbors_include_surface_carbon_and_exclude_spectator():
    rules = object.__new__(ts.CatPipeRules)
    rules.kind = "diffuse"
    rules.ids = [0]
    rules.reaction = {"spectator_indices":[3]}
    atoms = Atoms("OFeCHFe",positions=[[0,0,0],[2,0,0],[0,1.6,0],[1,0,0],[6,6,6]],
                  cell=[15]*3,pbc=True)
    assert rules.indices(atoms) == [0,1,2]
    for rules.kind in ("dissociate", "transfer"):
        assert rules.indices(atoms) == [0]


def test_neb_queue_mixed_retries_and_collision():
    a = Atoms("CO")
    calls = []
    def batch(pairs, **kw):
        calls.append((kw["n_images"],len(pairs)))
        assert kw["_endpoint_energies"] == [(0.,1.)]*len(pairs)
        if len(pairs)==3:
            return ["ok","retry",ValueError("Endpoint collision below min_distance")]
        return ["ok"]
    def dimer(structures,modes,**kw):
        calls.append(("dimer",tuple(structures)))
        return list(structures)
    engine=NS(neb_batch=batch,dimer_batch=dimer,last_neb=[dict(batch_size=9)])
    def job(k):
        for n in (3,5):
            value, _, _, _ = yield ("neb",([a,a],dict(n_images=n),(0.,1.)),30,.1)
            if isinstance(value,ValueError):
                raise value
            if value=="ok":
                break
        d,_ = yield ("dimer",(k,None),100,.01)
        return ts.AutoTSResult("good",dict(index=d))
    result=ts._drive(engine,[job(i) for i in range(3)],3)
    assert calls==[(3,3),(5,1),("dimer",(0,1))]
    assert [r.status for r in result]==["good","good","path_collision"]
    assert [r.report["index"] for r in result[:2]]==[0,1]


def test_neb_capacity_and_window():
    from catpipe_engine.neb import _capacity
    from catpipe_engine.workflow import _ts_window
    assert _capacity(144,64,3,3,8<<30)==9
    assert _capacity(144,64,3,3,1<<30)==2
    assert _capacity(144,64,3,3,0)==1
    assert _ts_window("adaptive",None)==9 and _ts_window("adaptive",1)==1
    assert _ts_window("default",None)==1


def test_dimer_profiles_and_call_dispatch():
    assert ts_controls("adaptive")["dimer_profile"] == "fast"
    assert ts_controls("adaptive",{"dimer_profile":"classic"})["dimer_profile"] == "classic"
    with pytest.raises(ValueError,match="Dimer profile"):
        ts_controls("adaptive",{"dimer_profile":"oops"})
    calls = []
    def job():
        yield ("dimer",("frame","axis"),90,.01)
        return ts.AutoTSResult("good")
    def one(*args, **kw):
        calls.append(kw)
    def batch(*args, **kw):
        calls.append(kw)
        return [None]
    engine=NS(dimer=one,dimer_batch=batch)
    for profile,alpha in (("classic",None),("fast",25.)):
        for slots in (None,3):
            r=ts._drive(engine,[job()],slots,profile)[0]
            assert r.report["dimer_profile"]==profile
            assert calls[-1].get("alpha")==alpha
            assert calls[-1].get("fast_rotation",False)==(profile!="classic")
            assert calls[-1]["steps"]==90 and calls[-1]["fmax"]==.01


@pytest.mark.parametrize("geometry,verified,expected", [
    (True,True,"screen_rejected"), (False,False,"unverified_seed"), (False,True,"good")])
def test_tangent_fallback_checks_geometry_and_downhill(monkeypatch,geometry,verified,expected):
    from catpipe_engine import verification
    a = Atoms("CO",positions=[[1,1,1],[2.2,1,1]],cell=[10]*3,pbc=True)
    mode = np.array([[-1.,0,0],[1.,0,0]])/np.sqrt(2)
    band = NS(images=[a,a,a], energies=np.array([0.,2.,1.]), climbing_index=1,
              peak_index=1, forces=np.zeros((1,2,3)), mode=mode)
    r = ts.AutoTSResult(neb=band,report=dict(reaction=dict(type="dissociate"),
                                            seconds={},allow_tangent=True))
    ids = np.array([0,1])
    classes = iter([dict(quality="bad",reason="geometry" if geometry else "weak_mode"),
                    dict(quality="good")])
    rules = NS(ids=ids, indices=lambda a:ids, classify=lambda *args:next(classes))
    vib = NS(active_indices=ids,frequencies_cm1=np.array([-60.]), imaginary_indices=[0],
             evaluations=12,mode=lambda:np.ones((2,3)))
    engine = NS(frequency=lambda *a,**k:vib, connectivity=lambda *a,**k:NS(status="mismatch",distances=[]))
    monkeypatch.setattr(verification,"verify_dissociation",lambda *a:dict(verified=verified))
    job = ts._refine(engine,r,rules,ids,strategy="screen",handoff_fmax=1.5,
                     dimer_steps=100,dimer_fmax=.01,delta=.003,imaginary_threshold=10.,
                     full_check=False,connect=False,tolerance=.2)
    with pytest.raises(StopIteration):
        if geometry:
            next(job)
        else:
            assert next(job)[0] == "dimer"
            assert r.report["direction"] == "retry_tangent"
            job.send((NS(status="converged",converged=True,structure=a,steps=20,fmax=.009,energy=1.5),.1))
    assert r.status == expected


@pytest.mark.parametrize("profile", ["default", "adaptive", "co-fast", "co-screen"])
def test_mass_screen_defaults(profile):
    assert ts_controls(profile)["mass_weighted_screen"] is True
    assert ts_controls(profile, {"verify": False})["mass_weighted_screen"] is False
    assert ts_controls(profile, {"mass_weighted_screen": False})["mass_weighted_screen"] is False
