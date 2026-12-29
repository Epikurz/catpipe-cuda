"""Group transfer regressions without a potential or a GPU."""
import json

import numpy as np
import pytest
from ase import Atoms

from catpipe_engine import transfer as tr
from catpipe_engine.campaign import normalize
from catpipe_engine.segments import infer_segment
from catpipe_engine.ts_rules import CatPipeRules
from catpipe_engine._chem.transfer_validation import classify_oxygen_mode


@pytest.mark.parametrize("ai,af,bi,bf,x", [
    ("CC","C","H","CH","C"),
    ("CH2CH2OH","C2H4","C","COH","OH"),
    ("CH2OH","CH2","H","H2O","OH"),
    ("CH3CO","CO","COH","CH3COH","CH3"),
    ("CH3OH","OH","C","CH3C","CH3"),
    ("CHOCHO","CHO","CO","COCHO","CHO"),
    ("NH2NH2","NH2","NO","ONNH2","NH2"),
    ("NHNH","NH","N","NNH","NH"),
    ("OOH","O","C","COH","OH"),
])
def test_mapped_transfer(tmp_path, ai, af, bi, bf, x):
    row = dict(A_is=ai,A_fs=af,B_is=bi,B_fs=bf,X=x)
    normalize({"transfer":[row]})
    parts = tr._templates(json.loads(tr.ADS.read_text()),(ai,af),(bi,bf),x)
    assert tr._template_centers(parts,x)
    def frame(i):
        a,b = parts[i],parts[i+2]
        atoms = a+b
        atoms.positions[len(a):,0] += 6.
        atoms.set_cell([20]*3)
        atoms.pbc = True
        return atoms,[list(range(len(a))),list(range(len(a),len(atoms)))]
    a,ig = frame(0)
    b,fg = frame(1)
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    variants = list(tr._variants(a,b,ig,fg,x,False))
    assert variants
    if x=="CH3":
        assert len(variants)>=6
    for perm,rx in variants:
        assert sorted(perm)==list(range(len(a)))
        assert a.get_chemical_symbols() == b[perm].get_chemical_symbols()
        end = b[perm]
        rules = CatPipeRules(a,end,cfg,rx)
        assert rules.metadata["centers"]==rx["centers"]
        spec,_ = infer_segment(a,end,rules)
        assert spec["X"]==x and spec["transferred_atoms"]==rx["transferred_atoms"]


def test_oh_internal_bond_and_projection(tmp_path):
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    a = Atoms("COHH", positions=[[0,0,0],[1.4,0,0],[1.4,1,0],[3.1,0,0]],cell=[12]*3,pbc=True)
    b = a.copy()
    b.positions[1:3,0] = 2.13
    rx = dict(type="transfer", X="OH", is_atoms_A=[0,1,2], is_atoms_B=[3])
    rules = CatPipeRules(a,b,cfg,rx)
    with pytest.raises(ValueError,match="mismatched"):
        CatPipeRules(a,b,cfg,dict(rx,X="NH"))
    ts = a.copy()
    ts.positions[1:3,0] = 1.8
    mode = np.zeros((4,3))
    mode[1:3,0] = 1.
    def classify():
        return classify_oxygen_mode(ts,[(mode,-220.)],rules.metadata,rules.settings)
    assert classify()[0]=="good"
    ts.positions[2,1] = 2.
    assert classify()[2]["reason"]=="fragment_connectivity_changed"


def test_explicit_group_in_equation():
    from catpipe_app.menu import reaction
    _,row = reaction("CH3CO + COH = CH3COH + CO X=CH3")
    assert row["X"]=="CH3" and row["A_fs"]=="CO"
