"""Check paired LASP records, frame identity and CatPipe in-memory selection."""
import os
from pathlib import Path

from ase import Atoms
from ase.io import read
import numpy as np
import pytest
import torch

from catpipe_engine import Engine,Relaxation,export_catpipe,write_lasp


def sample(energy=-3.,converged=True):
    a = Atoms("CO",positions=[[1.,2.,3.],[2.12,2.,3.]],cell=[9.,10.,11.],pbc=True)
    f = np.array([[1.,2.,3.],[-1.,-2.,-3.]])
    return a,Relaxation(a.positions+.1,energy,f,0.,1,2,converged,np.array([1]),np.arange(1.,7.))


def test_lasp_pair(tmp_path):
    a,r = sample()
    write_lasp(tmp_path,[a],[r],forces=True)
    data = (tmp_path/"allstr.arc").read_text().splitlines()
    assert data[2].split()==["Energy","0","0.0000","-3.0000000000"]
    np.testing.assert_allclose(read(tmp_path/"allstr.arc",format="dmol-arc").positions,r.positions)
    f = (tmp_path/"allfor.arc").read_text().splitlines()
    assert f[0].split()==["For",*data[2].split()[1:]]
    np.testing.assert_allclose(np.fromstring(f[1],sep=" "),[1,6,5,2,4,3])
    np.testing.assert_allclose(np.loadtxt(f[2:]),r.forces)


def test_rotation(tmp_path):
    a,r = sample()
    q = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    a.cell = np.asarray(a.cell)@q
    r.positions = r.positions@q
    r.forces = r.forces@q
    write_lasp(tmp_path,[a],[r],forces=True)
    forces = (tmp_path/"allfor.arc").read_text().splitlines()
    np.testing.assert_allclose(np.loadtxt(forces[2:]),sample()[1].forces)
    np.testing.assert_allclose(np.fromstring(forces[1],sep=" "),[2,-6,4,1,-5,3])
    np.testing.assert_allclose(read(tmp_path/"allstr.arc",format="dmol-arc").positions,sample()[1].positions)


def test_no_overwrite_or_partial_pair(tmp_path):
    a,r = sample()
    with pytest.raises(ValueError):
        write_lasp(tmp_path,[a,a],[r])
    r.stress = None
    with pytest.raises(ValueError,match="stress"):
        write_lasp(tmp_path,[a],[r],forces=True)
    assert not list(tmp_path.iterdir())
    (tmp_path/"allfor.arc").write_text("old")
    with pytest.raises(FileExistsError):
        write_lasp(tmp_path,[a],[sample()[1]],forces=True)
    assert (tmp_path/"allfor.arc").read_text()=="old"
    assert not (tmp_path/"allstr.arc").exists()


@pytest.fixture
def graph():
    from catpipe_engine._chem import GRAPH
    return GRAPH


def test_selection_and_force_alignment(tmp_path,graph):
    from catpipe_engine._chem.lasptools import readfor,readstr
    frames,results = zip(sample(-2.),sample(-3.),sample(-3.01),sample(-4.,False))
    for i,r in enumerate(results):
        r.forces *= i+1
    kwargs = dict(species="CO",graph=graph)
    out = export_catpipe(tmp_path,frames,results,**kwargs)
    assert list(tmp_path.iterdir())==[tmp_path/"CO_recog.dmol-arc"]
    assert out.indices["recog"]==out.indices["clean"]==[2,0]
    assert out.recognized[0].get_potential_energy()==-3.01
    np.testing.assert_allclose(out.recognized[0].get_forces(apply_constraint=False),results[2].forces)
    out = export_catpipe(tmp_path/"all",frames,results,**kwargs,forces=True,
                          save_initial=True,save_clean=True,save_all=True)
    assert len(out.files)==7
    assert all(x[0].startswith("Generated") for x in readstr(out.files["initial"]))
    for stage in ("all","clean","recog"):
        for idx,s,f in zip(out.indices[stage],readstr(out.files[stage]),
                           readfor(out.files[stage+"_forces"]),strict=True):
            assert s[0].split()[1:]==f[0].split()[1:]
            assert int(s[0].split()[1])==idx
            np.testing.assert_allclose(np.loadtxt(f[2:]),results[idx].forces)
    empty = export_catpipe(tmp_path/"none",frames,results,species="H2O",graph=graph,forces=True)
    assert not empty.files and not empty.indices["recog"]


@pytest.mark.skipif(not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"),
                    reason="needs CUDA and CATPIPE_MODEL")
def test_last_step_d3(tmp_path):
    from catpipe_engine.engine import Structure
    a,_ = sample()
    frames = [a.copy() for _ in range(3)]
    for i,x in enumerate(frames):
        x.positions[1,0] += i*.12
    engine = Engine(os.environ["CATPIPE_MODEL"],d3=True,batch_size=2)
    results = engine.optimize(frames,steps=4,fixed_indices=[0])
    check = engine.calculate_batch([Structure(a.numbers,r.positions,a.cell) for r in results])
    write_lasp(tmp_path,frames,results,forces=True)
    for pred,r in zip(check,results,strict=True):
        assert r.energy==pytest.approx(pred.energy,abs=1.e-4)
        np.testing.assert_allclose(r.forces,pred.forces,atol=2.e-4)
        np.testing.assert_allclose(r.stress,pred.stress,atol=1.e-5)


def test_each_stage_independent(tmp_path,graph):
    a,r = sample()
    for stage in ("initial","all","clean","recog_forces"):
        switches = {"forces":True} if stage=="recog_forces" else {"save_"+stage:True}
        out = export_catpipe(tmp_path/stage,[a],[r],species="CO",graph=graph,**switches)
        assert set(out.files)=={"recog",stage}
        assert set((tmp_path/stage).iterdir())==set(out.files.values())


def test_strict_multiplicity_and_unconverged_mapping(tmp_path):
    frames,results = zip(sample(-1.),sample(-4.,False),sample(-1.01),sample(-1.01))
    out = export_catpipe(tmp_path,frames,results,species=["CO","CO"])
    assert out.indices["clean"]==[2]
    assert out.representatives==[2,None,2,2]
    assert out.members=={2:[0,2,3]}
    assert out.labels=={2:["CO"]}
    assert not out.files
    loose = export_catpipe(tmp_path,frames,results,species=["CO","CO"],exact_labels=False)
    assert loose.indices["recog"]==[2]
    assert loose.representatives==out.representatives


def test_no_converged_frames(tmp_path):
    a,r = sample(converged=False)
    out = export_catpipe(tmp_path,[a],[r],species="CO")
    assert out.representatives==[None]
    assert out.members==out.labels==out.files=={}
