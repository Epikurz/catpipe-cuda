import json

from ase import Atoms
from ase.io import write
import pytest

from catpipe_app import adsorbates, sketch
from catpipe_tools import library


def formyl():
    return Atoms("FeCOH",positions=[[3,3,1],[3,3,2.8],[4.2,3,2.8],[3,4.08,2.8]],
                 cell=[10,10,15],pbc=True)


def test_select_connected_and_require_convergence():
    a = formyl()
    result = sketch.inspect(dict(frame=sketch.frame(a),selected=[3]))
    assert result["group"] == [1,2,3]
    assert len([b for b in result["edges"] if b["ads"]]) == 2
    group = set(result["group"])
    assert not sketch.outcome(a,a,group,False)["accepted"]
    assert sketch.outcome(a,a,group,True)["accepted"]
    with pytest.raises(ValueError):
        sketch.outcome(a,a,{1,2},True)
    with pytest.raises(ValueError):
        sketch.inspect(dict(frame=sketch.frame(a),selected=[0]))


def test_bond_change_even_with_same_composition():
    a = formyl()
    b = a.copy()
    b.positions[3] = [4.2,3.98,2.8]
    r = sketch.outcome(a,b,{1,2,3},True)
    assert r["lost"] == [(2,4)] and r["gained"] == [(3,4)]
    assert not r["accepted"] and r["hit"] is None
    b.positions[3] = [8,8,2]
    assert not sketch.outcome(a,b,{1,2,3},True)["accepted"]


def test_periodic_translation_and_new_substrate_carbon_bond():
    a = formyl()
    b = a.copy()
    b.positions[2] += a.cell[0]
    assert sketch.outcome(a,b,{1,2,3},True)["accepted"]
    a += Atoms("C",positions=[[8,8,2]])
    b += Atoms("C",positions=[[1.6,3,2.8]])
    assert not sketch.outcome(a,b,{1,2,3},True)["accepted"]


def test_cho_hco_alias_and_isomer(tmp_path,monkeypatch):
    monkeypatch.setenv("CATPIPE_LIBRARY",str(tmp_path))
    monkeypatch.setattr(library,"active",library.BUILTIN)
    from catpipe_engine.campaign import normalize
    file=tmp_path/"HCO.extxyz"
    a=formyl()[[3,1,2]]
    write(file,a)
    req=dict(file=str(file),name="HCO",composition="CHO")
    data=adsorbates.preview(req)
    assert data["hits"][0]["matches"]==["CHO"]
    with pytest.raises(ValueError,match="CHO"):
        adsorbates.save(dict(req,token=data["token"],mode="new",confirm=True,candidate=1))
    a.positions[0]=[4.2,3.98,2.8]
    write(file,a)
    assert adsorbates.preview(req)["hits"][0]["matches"]==["COH"]
    graphs=adsorbates.audit_graphs()
    graphs["HCO"]=graphs["CHO"]
    ads=json.loads(library.ADS.read_text())
    adsorbates.publish(ads,graphs,library.BUILTIN)
    assert ["CHO","HCO"] in adsorbates.audit()["duplicates"]
    with pytest.raises(ValueError,match="CHO / HCO"):
        normalize(dict(adsorption=["CHO"]))


def test_optimized_import_takes_only_verified_component(tmp_path,monkeypatch):
    monkeypatch.setenv("CATPIPE_LIBRARY",str(tmp_path))
    monkeypatch.setattr(library,"active",library.BUILTIN)
    a=formyl()
    a+=Atoms("COH",positions=[[7,7,4],[8.2,7,4],[7,8.08,4]])
    result=sketch.outcome(a,a,{1,2,3},True)
    result.update(frame=sketch.frame(a))
    req=dict(name="CHO",composition="CHO")
    data,_,_=adsorbates.inspect(req,result)
    assert [h["indices"] for h in data["hits"]]==[[2,3,4]]
    out=adsorbates.save(dict(req,mode="append",candidate=1,confirm=True,token=data["token"]),result)
    assert out["key"]=="CHO__conf1"


def test_overlap_rejected_before_gpu():
    a=formyl()
    a.positions[3]=a.positions[2]
    with pytest.raises(ValueError,match="重叠"):
        sketch.reject_overlap(a)


@pytest.mark.parametrize("switch",["y","n"])
def test_menu_d3(tmp_path,monkeypatch,switch):
    path=tmp_path/"co.extxyz"
    write(path,formyl())
    model=tmp_path/"model.pth"
    model.write_bytes(b"dummy")
    answers=iter([str(model),"",switch,"","","","y"])
    monkeypatch.setattr("builtins.input",lambda *_:next(answers))
    captured={}
    def fake(req):
        captured.update(req)
        return dict(accepted=False,energy=-1.,steps=1,fmax=.4,converged=False,lost=[],gained=[])
    monkeypatch.setattr(sketch,"optimize",fake)
    assert adsorbates.relax_candidate(dict(file=str(path)),dict(indices=[2,3,4]),None) is None
    assert captured["d3"] == (switch=="y")
