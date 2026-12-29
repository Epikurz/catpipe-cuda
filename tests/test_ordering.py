from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from catpipe_engine import AtomOrder, Engine, Relaxation, export_catpipe, order_atoms
from catpipe_engine._chem.lasptools import readfor, readstr
from catpipe_engine.ts_rules import CatPipeRules


def test_stable_and_reversible():
    a = Atoms("KCHFeONCAl", positions=np.arange(24).reshape(8,3))
    a.set_constraint(FixAtoms(indices=[0,6]))
    x, order = order_atoms(a)
    assert x.get_chemical_symbols()==["Fe","C","C","O","H","K","Al","N"]
    assert order.new_to_old==(3,1,6,4,2,0,7,5)
    assert set(x.constraints[0].get_indices())=={2,5}
    modes = np.stack([a.positions, -a.positions])
    np.testing.assert_array_equal(order.vectors(order.vectors(modes),inverse=True), modes)
    np.testing.assert_array_equal(order.indices(order.indices([0,6]),inverse=True), [0,6])
    assert order_atoms(a,["K","Fe"])[0].get_chemical_symbols()[:2]==["K","Fe"]
    with pytest.raises(ValueError):
        AtomOrder.from_symbols(["Fe"],["Fe","Fe"])


def test_optimized_export(tmp_path):
    a = Atoms("OC",positions=[[2.12,1,1],[1,1,1]],cell=[9]*3,pbc=True)
    f = np.arange(6).reshape(2,3)
    r = Relaxation(a.positions,-1.,f,0.,1,2,True,np.array([0]),np.zeros(6))
    out = export_catpipe(tmp_path,[a],[r],species="CO",forces=True)
    assert readstr(out.files["recog"])[0][3].split()[0]=="C"
    np.testing.assert_allclose(np.loadtxt(readfor(out.files["recog_forces"])[0][2:]),f[::-1])
    np.testing.assert_array_equal(out.results[0].active_indices,[1])
    np.testing.assert_array_equal(out.orders[0].vectors(out.results[0].forces,inverse=True),f)


def test_mixed_inputs_and_explicit_constraints(tmp_path):
    a = Atoms("OC",positions=[[2.12,1,1],[1,1,1]],cell=[9]*3,pbc=True)
    class Stub:
        def optimize(self,frames,fixed_indices,active_indices):
            assert len(frames)==1+fixed_indices[0] and all(x.get_chemical_symbols()==["C","O"] for x in frames)
            assert active_indices==(1-fixed_indices[0],)
            return [Relaxation(frame.positions,-1.,np.zeros((2,3)),0.,1,1,True,
                               np.array(active_indices),np.zeros(6)) for frame in frames]
    out = Engine.optimize_catpipe(Stub(),[a,a[::-1],a],tmp_path,species="CO",
                                  fixed_indices=[0],active_indices=[1])
    assert [r.active_indices.tolist() for r in out.results]==[[0],[1],[0]]


def test_interleaved_arc_mode(tmp_path):
    a = Atoms("COC",positions=[[5,5,1],[2.12,1,1],[1,1,1]],cell=[12]*3,pbc=True)
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    rules = CatPipeRules(a,a,cfg,dict(type="dissociate",is_name="CO",fs_name1="C",fs_name2="O"))
    assert rules.ids==[1,2]
    v = np.array([[0.,0,0],[1.,0,0],[-1.,0,0]])
    info = rules.classify(a,SimpleNamespace(frequencies_cm1=[-400.],mode=lambda:v))
    assert info["quality"]=="good"
    assert set(info["bonds"][0]["pair"])=={1,2}
