"""Role-aware species recognition on light-element substrates."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from catpipe_engine import Relaxation, export_catpipe, dissociation
from catpipe_engine._chem import ADS, GRAPH
from catpipe_engine._chem.vasptools import struct
from catpipe_engine.campaign_state import load_pool, save_pool
from catpipe_engine.catpipe_output import _candidate_atoms
from catpipe_engine.roles import mark, selected
from catpipe_engine.ts_rules import CatPipeRules
from catpipe_engine.verification import verify_dissociation


def result(a):
    return Relaxation(a.positions.copy(),-1.,np.zeros_like(a.positions),0.,1,1,True,
                      np.arange(len(a)),np.zeros(6))


@pytest.mark.parametrize('symbol', list('CHON'))
def test_existing_element_block(tmp_path,symbol):
    path=tmp_path/'base.vasp'
    base=Atoms([symbol,'Fe'],positions=[[3,3,3],[6,6,4]],cell=[16]*3,pbc=True)
    write(path,base,format='vasp',direct=True)
    g=struct(str(path))
    atom=_candidate_atoms(g.add_atoms([[.65,.65,.65,symbol]]))
    assert selected(atom)==[1]
    out=export_catpipe(tmp_path,[atom],[result(atom)],species=symbol,geometry_device='cpu')
    assert out.labels=={0:[symbol]} and out.indices['recog']==[0]
    restored=load_pool(tmp_path,save_pool(tmp_path,out))
    assert selected(restored.optimized(0))==[2]


def test_cross_boundary_and_explicit_reactive_carbon(tmp_path):
    a=Atoms('CCC',positions=[[1,1,1],[2.4,1,1],[6,1,1]],cell=[13]*3,pbc=True)
    mark(a,[1])
    out=export_catpipe(tmp_path,[a],[result(a)],species='C',geometry_device='cpu')
    assert out.labels=={0:['substrate_bond']} and not out.indices['recog']
    mark(a,[0,1])
    out=export_catpipe(tmp_path,[a],[result(a)],species='CC',geometry_device='cpu')
    assert out.labels=={0:['CC']} and out.indices['recog']==[0]


@pytest.mark.parametrize("strategy",["rmsd","fingerprint"])
def test_two_isolated_c_reach_pair_queue(tmp_path,monkeypatch,strategy):
    a=Atoms("FeCCC",positions=[[3,3,1],[2,2,4],[7,7,5],[8.4,7,5]],
            cell=[16]*3,pbc=True,info={'energy':-2.})
    mark(a,[2,3])
    def generate(frame,*args):
        b=frame.copy()
        b.positions[3,0]+=1.2
        b.info.update(ads_indices=[2,3],broken_bond=(2,3))
        return [b],1
    monkeypatch.setattr(dissociation,'_generate',generate)
    engine=NS(optimize=lambda frames,**kw:[result(x) for x in frames])
    out=dissociation.dissociate(engine,[a],tmp_path,reactant='CC',products=['C','C'],
                                 ads=ADS,graph=GRAPH,fs_dedup=strategy,geometry_device='cpu')
    assert out.labels=={0:['C','C']} and out.pair_groups=={0:[0]}
    assert out.pairs and out.pairs[0].reaction['ads_indices']==[2,3]


def test_competing_substrate_molecule_and_interleaved_arc(tmp_path):
    # Identical substrate CO and reacting CO, interleaved by symbol in ARC input.
    a=Atoms('COFeCO',positions=[[1,1,2],[2.15,1,2],[5,5,3],[6,6,6],[7.15,6,6]],
            cell=[16]*3,pbc=True)
    b=a.copy()
    b.positions[4,0]+=2.
    config=tmp_path/'config.json'
    config.write_text(json.dumps({}))
    r=dict(type='dissociate',is_name='CO',fs_name1='C',fs_name2='O',ads_indices=[3,4])
    rules=CatPipeRules(a,b,config,r)
    assert rules.ids==[3,4]
    def end(sign,x):
        return NS(sign=sign,structure=x,relaxation=result(x))
    c=NS(plus=end(1,a),minus=end(-1,b),status='distinct',connected=False)
    got=verify_dissociation(c,rules,0.)
    assert got['verified'] and got['endpoints'][1]['labels']==['C','O']


@pytest.mark.parametrize("flip", [False, True])
def test_role_aware_dedup_is_order_independent(tmp_path, flip):
    a = Atoms("CCC", positions=[[1,1,1],[2.4,1,1],[6,1,1]], cell=[13]*3, pbc=True)
    mark(a, [1])
    b = a.copy()
    mark(b, [2])
    frames = [b, a] if flip else [a, b]
    out = export_catpipe(tmp_path, frames, list(map(result, frames)), species="C",
                         geometry_device="cpu")
    good = 0 if flip else 1
    assert out.indices["recog"] == [good]
    assert out.labels[1-good] == ["substrate_bond"]
    assert out.members == {0: [0], 1: [1]}


def test_role_fingerprints_and_unmarked_frames():
    from catpipe_engine.geometry import deduplicate
    a = Atoms("CCC", positions=[[1,1,1],[2.4,1,1],[6,1,1]], cell=[13]*3, pbc=True)
    legacy = a.copy()
    mark(a, [1])
    swapped = a.copy()
    swapped.positions[[1,2]] = swapped.positions[[2,1]]
    frames = [a, swapped, legacy, a[[2,1,0]]]
    assert deduplicate(frames, [0.]*4, device="cpu") == [0,1,2]


@pytest.mark.parametrize("mode", ["alpha", "probe"])
def test_surface_omits_insertions_before_scan_and_updates_ids(tmp_path, mode):
    from ase.build import fcc111
    a = fcc111("Cu", size=(2,2,4), vacuum=9)
    a[0].symbol = "C"
    path = tmp_path/"base.vasp"
    write(path, a, direct=True)
    base = struct(str(path))
    added = base.add_atoms([[.5,.5,.9,"C"],[.4,.4,.9,"H"]])
    assert added.ads_indices == [1,17]
    expected = base.getsurface(mode, indices=True)
    assert added.getsurface(mode, indices=True) == [i+1 for i in expected]
    if mode == "probe":
        for area in added.surface_selection.areas:
            assert len(area) == 18 and area[1] == area[17] == 0.
    x = added.remove(added.all[0])
    assert selected(_candidate_atoms(x)) == [0,16]
    x = x.remove(x.all[0])
    assert x.ads_indices == [15]
    assert not hasattr(x.remove(x.all[15]), "ads_indices")


def test_mask_only_downhill_and_conflicts(tmp_path):
    a = Atoms('COFeCO',positions=[[1,1,2],[2.15,1,2],[5,5,3],[6,6,6],[7.15,6,6]],
              cell=[16]*3,pbc=True)
    mark(a, [3,4])
    b = a.copy()
    b.positions[4,0] += 2.
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    r = dict(type="dissociate",is_name="CO",fs_name1="C",fs_name2="O")
    rules = CatPipeRules(a,b,cfg,r)
    assert rules.reaction["ads_indices"] == [3,4] and "ads_indices" not in r
    c = NS(plus=NS(sign=1, structure=a, relaxation=result(a)),
           minus=NS(sign=-1, structure=b, relaxation=result(b)), status="distinct",connected=False)
    assert verify_dissociation(c,rules,0.)["verified"]
    with pytest.raises(ValueError, match="Conflicting adsorbate"):
        CatPipeRules(a,b,cfg,dict(r,ads_indices=[0,1]))
    mark(b,[0,1])
    with pytest.raises(ValueError, match="Conflicting adsorbate"):
        CatPipeRules(a,b,cfg,r)


@pytest.mark.parametrize('flat', [True, False])
def test_vacancies_skip_reactive_carbon(tmp_path, flat):
    from catpipe_engine.surface import surface_carbons
    from ase.build import fcc111
    a = fcc111("Cu", size=(2,2,1 if flat else 4), vacuum=9)
    a[-1].symbol = "C"
    a += Atoms("C", positions=[a[-1].position + [0,0,2]])
    mark(a, [len(a)-1])
    path = tmp_path/"vacancy.vasp"
    write(path, a, direct=True)
    assert surface_carbons(a,path) == [len(a)-2]


def test_diffusion_segment_retains_parent_spectator(tmp_path):
    from catpipe_engine.segments import infer_segment
    a = Atoms("FeFeFeCO", positions=[[2,2,2],[5,2,2],[8,2,2],[2,2,3.8],[8,2,3.8]],
              cell=[16]*3, pbc=True)
    mark(a, [3,4])
    b = a.copy()
    b.positions[3] = [5,2,3.8]
    parent = NS(ids=[3,4], reaction=dict(type="dissociate", is_name="CO",
                fs_name1="C", fs_name2="O"), ads=json.loads(ADS.read_text()), factor=.7)
    spec, _ = infer_segment(a, b, parent)
    assert spec["type"] == "diffuse" and spec["spectator_indices"] == [4]
    cfg = tmp_path/"config.json"
    cfg.write_text("{}")
    rules = CatPipeRules(a,b,cfg,spec)
    assert rules.ids == [3] and 4 not in rules.indices(a)
    assert selected(a) == selected(b) == [3,4]
    c = NS(plus=NS(sign=1, structure=a, relaxation=result(a)),
           minus=NS(sign=-1, structure=b, relaxation=result(b)), status="distinct",connected=False)
    assert verify_dissociation(c,rules,0.)["verified"]
    implicit = dict(spec)
    del implicit["ads_indices"]
    assert CatPipeRules(a,b,cfg,implicit).ids == [3]
    for spectators in ([], [3], [4,4], [2], [5], [-1]):
        with pytest.raises(ValueError):
            CatPipeRules(a,b,cfg,dict(spec, spectator_indices=spectators))
    mark(b, [2,3])
    with pytest.raises(ValueError, match="Conflicting"):
        CatPipeRules(a,b,cfg,spec)
