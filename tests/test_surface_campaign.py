import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write

from catpipe_app import surfaces, project, workbench
from catpipe_app.__main__ import main
from catpipe_engine import surface_campaign as sc


@pytest.fixture
def case(tmp_path):
    project.init(tmp_path/"project", template="co")
    d = tmp_path/"slabs"
    d.mkdir()
    for name,n in [("first", 56), ("second",100)]:
        a = Atoms(f"Fe{n}", positions=np.column_stack([np.zeros(n),np.zeros(n),np.arange(n)]),
                  cell=[10,10,130],pbc=True)
        if n == 100:
            a.set_constraint(FixAtoms(indices=[99]))
        write(d/(name+".vasp"), a, format="vasp")
    path = tmp_path/"surfaces.json"
    data = dict(project="project/catpipe.toml", surfaces_dir="slabs",
                surfaces=[dict(file="first.vasp"),dict(file="second.vasp")])
    surfaces.save(path, data)
    return path, data


def test_preview(case):
    path, data = case
    p, root, jobs = surfaces.prepare(path)
    assert not root.exists() and len(p.tasks)==1
    a,b = jobs
    assert a.plan["fixed_indices"]==list(range(17))
    assert b.plan["fixed_indices"]==list(range(30))+[99]
    assert b.preview["active"]==69 and b.preview["auto"]==30
    assert a.plan["fixbelow"] is None
    data["surfaces"][1].update(fix_mode="off")
    data.update(adsorption_only=["CO","H"], defaults=dict(fix_mode="relative",fixbelow=4))
    r=surfaces.preview(path,data)
    assert r["reactions"]==0 and r["species"]==["CO","H"]
    assert [j["fixed"] for j in r["rows"]]==[5,1]
    assert len(surfaces.prepare(path,names=["second"])[2])==1


@pytest.mark.parametrize("change", [dict(name=".."),dict(name="FIRST"),dict(fixbelow=1),
                                     dict(fix_mode="relative"),dict(fix_mode="mistake"),dict(fixbelow=-.1)])
def test_bad_row(case,change):
    path,data=case
    data["surfaces"][1].update(change)
    with pytest.raises(ValueError):
        surfaces.preview(path,data)


def test_additive():
    a=dict(adsorption=["CO"])
    b=dict(dissociate=[dict(is_name="CO",fs_name1="C",fs_name2="O")])
    assert sc.additive(a,b)
    assert not sc.additive(b,a)
    assert not sc.additive(a,dict(b,fixed_indices=[3]))
    assert not sc.additive(a,dict(a,diffuse=[dict(is_name="CO")]))


def test_isolation_and_lock(case,monkeypatch):
    path,data=case
    _,root,jobs=surfaces.prepare(path)
    def run(engine, slab, directory, plan, **kw):
        if directory.name=="first":
            raise ValueError("broken")
        directory.mkdir()
        (directory/"tasks.json").write_text('{"tasks":[]}')
        result=dict(errors=0,species={"CO":dict(state="empty",energy=None)})
        (directory/"summary.json").write_text(json.dumps(result))
        return result
    monkeypatch.setattr(sc,"run_network",run)
    results=sc.run_surfaces(None,jobs,root)
    assert [r["state"] for r in results]==["failed","done"]
    assert "second,CO,empty," in (root/"adsorption.csv").read_text()
    with pytest.raises(FileExistsError):
        sc.run_surfaces(None,jobs,root)
    with sc.locked(root/".surface-locks","first"):
        with pytest.raises(ValueError,match="busy"):
            sc.run_surfaces(None,jobs[:1],root)


def test_workbench(case):
    path,data=case
    request=dict(manifest=str(path),action="surface-open")
    result=surfaces.workbench(request)
    req=dict(request,action="surface-run",revision=result["report"]["revision"],
             names=["first"],stage="prepare",confirm=True)
    assert workbench.arguments(req)==["surfaces",str(path),"--stage","prepare","--surface","first"]
    data.update(defaults=dict(fixbelow=.5))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="改变"):
        workbench.arguments(req)
    with pytest.raises(FileExistsError):
        surfaces.workbench(dict(request,action="surface-save",data=data))


def test_menu(case,monkeypatch,capsys):
    path,_=case
    target=path.parent/"new.json"
    answers=iter(["29","1",str(target),str(path.parent/"project/catpipe.toml"),
                  str(path.parent/"slabs"),str(path.parent/"runs"),"CO H","","",
                  "2","off","","","0","0"])
    monkeypatch.setattr("builtins.input",lambda _:next(answers))
    main(["menu"])
    assert "17/56" in capsys.readouterr().out
    report=surfaces.preview(target)
    assert report["reactions"]==0 and report["rows"][1]["indices"]==[99]
