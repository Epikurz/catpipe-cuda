from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.mep.neb import IDPP

from catpipe_engine import Engine
from catpipe_engine.native import check, neb_library
from catpipe_engine.path import _geometry
from catpipe_engine.relax import _ptrs


def endpoints():
    a = Atoms("CHH", positions=[[0,0,0],[1,0,2],[3,0,2]], cell=[9]*3, pbc=True)
    b = a[[0,2,1]]
    b.positions[1,1] += .2
    return a,b


def test_mapping():
    e = Engine.__new__(Engine)
    a,b = endpoints()
    for mode in ("identity", "validate", "hungarian", [0,2,1]):
        r = e.prepare_path(a,b,n_images=2,mapping=mode,fixed_indices=[0])
        if mode in ("identity","validate"):
            assert r.mapping.tolist() == [0,1,2]
        else:
            assert r.mapping.tolist() == [0,2,1]
        if mode == "validate":
            assert r.report["candidate_sum_A"] < r.report["sum_A"]
        np.testing.assert_allclose(r.images[-1].positions,b.positions[r.mapping])
    assert b.positions[1,0] == 3
    r = e.prepare_path(a,b,n_images=2,mapping="hungarian",protected_indices=[1])
    assert r.mapping.tolist() == [0,1,2]
    for mode in ([0,1,1], [0,1], [0,2,1], [1,0,2]):
        with pytest.raises(ValueError):
            e.prepare_path(a,b,mapping=mode,protected_indices=[1])
    c = b[[1,0,2]]
    with pytest.raises(ValueError,match="element"):
        e.prepare_path(a,c)
    assert e.prepare_path(a,c,mapping=[1,2,0]).mapping.tolist()==[1,2,0]


def test_collision_guard():
    e = Engine.__new__(Engine)
    a,b = endpoints()
    with pytest.raises(ValueError,match="Unresolved"):
        e.prepare_path(a,b)
    b.positions[1] = b.positions[2]+[9,0,0]
    with pytest.raises(ValueError,match="Endpoint collision"):
        e.prepare_path(a,b,interpolation="auto")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_exchange():
    e = Engine.__new__(Engine)
    e.model = SimpleNamespace(z_emb=SimpleNamespace(weight=torch.empty(1,device="cuda")))
    a,b = endpoints()
    b.positions[1,1] = 0.
    r = e.prepare_path(a,b,n_images=3,interpolation="auto",fixed_indices=[0])
    assert r.report["before"]["collisions"] == 1
    assert r.report["after"]["collisions"] == 0
    assert r.report["converged"]
    np.testing.assert_array_equal(r.images[0].positions,a.positions)
    np.testing.assert_array_equal(r.images[-1].positions,b.positions)
    for x in r.images:
        np.testing.assert_array_equal(x.positions[0],a.positions[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_idpp_vs_ase():
    cell = [[4.,0.,0.],[1.8,4.,0.],[.1,.2,7.]]
    a = Atoms("CHO",positions=[[.1,0,0],[3.8,1,0],[1.,3.4,.5]],cell=cell,pbc=True)
    target = a.get_all_distances(mic=True)
    a.positions[1] += [.3,.1,.2]
    a.calc = IDPP(target,mic=True)
    geom = _geometry(a)
    x,t,g = [torch.tensor(v,device="cuda",dtype=torch.float64).contiguous()
             for v in (np.stack([a.positions]*3),np.stack([target]*2,-1),geom)]
    energy = torch.zeros(3,device="cuda",dtype=torch.float64)
    forces = torch.empty((3,3),device="cuda",dtype=torch.float32)
    status = torch.zeros(4,device="cuda",dtype=torch.int32)
    lib = neb_library(torch.cuda.get_device_capability())
    check(lib.idpp_force(torch.cuda.current_stream().cuda_stream,3,1,len(g)-6,
                         *_ptrs(x,t,g,energy,forces,status)))
    assert not status.any()
    assert energy[1].item() == pytest.approx(a.get_potential_energy(),rel=1e-10)
    np.testing.assert_allclose(forces.cpu(),a.get_forces(),atol=1.e-7)


def test_auto_keeps_safe_band_and_uses_initial_height():
    e = Engine.__new__(Engine)
    a,b = endpoints()
    b.positions[1,2] = 1.
    r = e.prepare_path(a,b,mapping="hungarian",fix_mode="relative",fix_below=1.,
                       interpolation="auto")
    assert r.report["interpolation"] == "linear"
    assert r.active_indices.tolist() == [1,2]
    assert r.images[-1].constraints[0].get_indices().tolist() == [0]
    assert r.images[-1].positions[2,2] == 1.


@pytest.mark.parametrize("pbc", [True, [True,True,False]])
def test_skew_distances_match_full_image_search(pbc):
    from catpipe_engine.path import _distances, _mic
    a = Atoms("Fe", cell=[[7.,0,0],[3.,6.,0],[1.,2.,10.]],pbc=pbc)
    geom = _geometry(a)
    dx = np.random.default_rng(456).normal(size=(80,90,3))*20
    dx[0,:3] = geom[:3]*.5
    np.testing.assert_allclose(_distances(dx,geom),np.linalg.norm(_mic(dx,geom),axis=-1),
                               atol=1e-12,rtol=1e-12)
