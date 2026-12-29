import json
from types import SimpleNamespace as NS

from ase import Atoms
import pytest

from catpipe_engine._chem import ADS
from catpipe_engine.segments import infer_segment
from catpipe_engine.ts_rules import CatPipeRules


def co_rules():
    return NS(ids=[2,3],factor=.7,ads=json.loads(ADS.read_text()),
              reaction=dict(type="dissociate",is_name="CO",fs_name1="C",fs_name2="O"))


def test_three_segments(tmp_path):
    a = Atoms("Fe2CO",positions=[[1,1,1],[4,1,1],[1,1,3],[1,1,4.17]],cell=[12]*3,pbc=True)
    b = a.copy()
    b.positions[2:,0] += 3
    c = b.copy()
    c.positions[3] = [4,2,2.6]
    c.positions[2] = [2.5,1,2.6]
    d = c.copy()
    d.positions[2,0] = 1
    rules = co_rules()
    spec,_ = infer_segment(a,b,rules)
    assert spec["type"]=="diffuse" and spec["ads_indices"]==[2,3]
    spec,_ = infer_segment(b,c,rules)
    assert spec["type"]=="dissociate" and spec["broken_bond"]==[2,3]
    spec,_ = infer_segment(c,d,rules)
    assert spec["type"]=="diffuse" and spec["ads_indices"]==[2]
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    local = CatPipeRules(c,d,cfg,spec)
    assert local.ids==[2] and 3 not in local.indices(c)
    assert infer_segment(c,b,rules)[0]["type"]=="unknown"
    wrapped = a.copy()
    wrapped.positions[2:,0] += 12
    assert infer_segment(a,wrapped,rules)[1]["reason"]=="no_clear_site_change"


@pytest.mark.parametrize("symbol",["H","O"])
def test_transfer(symbol):
    a = Atoms("CC"+symbol,positions=[[1,1,2],[5,1,2],[2.1,1,2]],cell=[12]*3,pbc=True)
    b = a.copy()
    b.positions[2,0] = 3.9
    rules = NS(ids=[0,1,2],factor=.7,reaction=dict(type="transfer",X=symbol),
               settings={"o_transfer_bond_factor":1.25})
    spec,_ = infer_segment(a,b,rules)
    assert spec["type"]=="transfer" and spec["X"]==symbol
    assert spec["is_atoms_A"]==[0,2] and spec["is_atoms_B"]==[1]
    assert spec["centers"]==[dict(x=2,donor=0,acceptor=1)]


def test_automatic_dispatch(tmp_path,monkeypatch):
    from catpipe_engine import auto_ts as module
    import numpy as np
    a = Atoms("Fe2CO",positions=[[1,1,1],[4,1,1],[1,1,3],[1,1,4.17]],cell=[12]*3,pbc=True)
    b = a.copy()
    b.positions[2:,0] += 3
    c = b.copy()
    c.positions[3] = [4,2,2.6]
    c.positions[2] = [2.5,1,2.6]
    def band(x,y):
        return NS(images=[x,x,y],status="converged",fmax=.01,steps=2,
                  energies=np.array([0.,1.,0.]),preparation=NS(report={}),
                  profile=dict(valleys=[]),segments=[])
    main = band(a,c)
    main.profile = dict(valleys=[2])
    main.segments = [band(a,b),band(b,c)]
    calls = []
    def refine(engine,child,rule,active,**kwargs):
        yield from ()  # No Dimer request in this dispatch-only fixture.
        calls.append(rule.kind)
        child.status="good"
        child.report.update(status="good",catpipe_good=True)
    monkeypatch.setattr(module,"_refine",refine)
    def optimize(ends,**opts):
        return [NS(converged=True,steps=1,fmax=.01,positions=x.positions,energy=0.) for x in ends]
    engine = NS(optimize=optimize,neb=lambda *args,**kwargs:main)
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    def run():
        return module.auto_ts(engine,a,c,config=cfg,reaction=co_rules().reaction)
    assert run().good and calls==["diffuse","dissociate"]
    main.segments[0] = band(a,a)
    partial = run()
    assert partial.status=="partial" and partial.segments[0].status=="unclassified"
    main.segments = [band(a,b),band(b,a)]
    assert run().status=="missing_target_reaction"
