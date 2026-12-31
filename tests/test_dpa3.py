import os
import numpy as np
import pytest
import torch
from catpipe_engine.backends import resolve_backend, create_engine
from catpipe_engine.dpa3 import DPA3Engine, _Activate
from catpipe_app import project


def test_dpa3_route(tmp_path):
    assert resolve_backend("model.pt", "dpa3") == "dpa3"
    assert resolve_backend("model.pt", "eqv2") == "eqv2"
    with pytest.raises(ValueError):
        resolve_backend("model.pth", "dpa3")
    m = tmp_path/"model.pt"
    m.write_bytes(b"x")
    project.init(tmp_path, model=m, example_surface=True, template="co")
    p = tmp_path/"catpipe.toml"
    p.write_text(p.read_text().replace("[calculator]", '[calculator]\nbackend = "dpa3"')
                 .replace('dispersion = "d3"', 'dispersion = "none"'))
    cfg = project.load(p)
    assert cfg.backend == "dpa3" and not cfg.plan["with_D3"]
    assert cfg.dpa3_head == "FT2DP"
    p.write_text(p.read_text().replace("[calculator]", '[calculator]\ndpa3_head = "OC20M"'))
    assert project.load(p).dpa3_head == "OC20M"


def test_layout_splits_frames():
    eng = object.__new__(DPA3Engine)
    eng.device = torch.device("cpu")
    eng.types = {26: 1, 6: 0}
    eng.batch_size = 2
    layout = eng._layout([26,6,6,26,26,6,6],np.tile(np.eye(3),(4,1,1)),[2,2,2,1],
                         [[True]*3]*3+[[False]*3])
    assert len(layout.groups)==3
    assert layout.groups[0][1].tolist()==[[1,0],[0,1]]
    assert layout.groups[2][2] is None
    with pytest.raises(ValueError,match="periodic"):
        eng._layout([26],[np.eye(3).tolist()],[1],[True,True,False])
    with pytest.raises(ValueError,match="numbers"):
        eng._layout([1],[np.eye(3).tolist()],[1],True)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_silut_cuda():
    x = torch.linspace(-10.,10.,2001,device="cuda",requires_grad=True)
    slope,offset = 1.0881041,2.8577224
    ref = torch.where(x>=3.,torch.tanh((x-3.)*slope)+offset,x*torch.sigmoid(x))
    y = _Activate.apply(x,3.,slope,offset)
    torch.testing.assert_close(y,ref)
    torch.testing.assert_close(torch.autograd.grad(y.sum(),x)[0],torch.autograd.grad(ref.sum(),x)[0])


@pytest.mark.skipif(not os.getenv("CC_DPA3_MODEL"),reason="Set CC_DPA3_MODEL in cc-gpu")
def test_dpa3_model():
    from ase.io import read
    eng = create_engine(os.environ["CC_DPA3_MODEL"], backend="dpa3", fused=False, batch_size=2,
                        head=os.getenv("CC_DPA3_HEAD", "FT2DP"))
    a = read(project.DATA/"Fe_bcc_100_2x2.vasp")
    b = a.copy()
    b.positions[-1,2] += .05
    ref = [eng.calculate(x) for x in (a,b)]
    assert eng.implementation == "native"
    eng.model.fused = True
    for actual,expected in zip(eng.calculate_batch([a,b]),ref,strict=True):
        assert abs(actual.energy-expected.energy)<1e-4
        np.testing.assert_allclose(actual.forces,expected.forces,atol=2.e-4,rtol=1.e-5)


def test_sparse_graph_skew_and_multiple_images():
    from itertools import product
    from catpipe_engine.dpa3_native import _neighbors, _angles
    cfg = dict(e_rcut=4.2, e_sel=1200, a_rcut=3.5, a_sel=300)
    box = torch.tensor([[2., 0., 0.], [1.5, 3., 0.], [0., 0., 12.]], dtype=torch.double)
    pos = torch.tensor([[[0., 0., 0.], [6.2, 1.1, 1.]]], dtype=torch.double)
    i, j, rank, delta = _neighbors(pos, box[None], cfg)
    expected = []
    for a, b in product(range(2), repeat=2):
        for u, v in product(range(-7, 8), repeat=2):
            r = pos[0, b] - pos[0, a] + u*box[0] + v*box[1]
            if 0 < r.norm() < cfg["e_rcut"]:
                expected.append((a, b, *r.tolist()))
    actual = [(a, b, *r) for a, b, r in zip(i.tolist(), j.tolist(), delta.tolist())]
    np.testing.assert_allclose(sorted(actual), sorted(expected), atol=1.e-6)
    d = delta.norm(dim=1, keepdim=True)
    owner, ij, ik = _angles(i, d, rank, cfg, 2)
    valid = (d[:, 0] < cfg["a_rcut"]).nonzero().flatten().tolist()
    assert list(zip(owner.tolist(), ij.tolist(), ik.tolist())) == [
        (i[a].item(), a, b) for a, b in product(valid, repeat=2) if i[a] == i[b]
    ]


def test_isolated_empty_graph():
    from catpipe_engine.dpa3_native import _neighbors, _angles
    cfg = dict(e_rcut=6., e_sel=1200, a_rcut=4., a_sel=300)
    i, j, rank, delta = _neighbors(torch.zeros(2, 1, 3), None, cfg)
    assert delta.shape == (0, 3)
    assert all(x.numel() == 0 for x in _angles(i, delta.norm(dim=1, keepdim=True), rank, cfg, 2))


@pytest.mark.skipif(not os.getenv("CC_DPA3_MODEL"), reason="Set CC_DPA3_MODEL with DeepMD installed")
def test_against_official_dpa3():
    pytest.importorskip("deepmd")
    from ase import Atoms
    path = os.environ["CC_DPA3_MODEL"]
    frames = [
        Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.15]]),
        Atoms("FeCH", positions=[[.2, .3, 1], [2.2, .9, .5], [2., 1.7, 1.4]],
              cell=[[4, 0, 0], [1.1, 4.6, 0], [.1, 1., 8]], pbc=True),
    ]
    for head in os.getenv("CC_DPA3_HEAD", "FT2DP,MatPES,OC22").split(","):
        native = create_engine(path, backend="dpa3", head=head)
        official = create_engine(path, backend="dpa3", head=head, implementation="deepmd", fused=False)
        for a, b in zip(native.calculate_batch(frames), official.calculate_batch(frames)):
            assert abs(a.energy-b.energy) < 1.e-4
            np.testing.assert_allclose(a.forces, b.forces, atol=2.e-4, rtol=1.e-5)


@pytest.mark.parametrize("n", [64, 65, 88, 129])
def test_angle_pairs_never_cross_frame_or_chunk(n):
    from catpipe_engine.dpa3_native import _neighbors, _angles
    cfg = dict(e_rcut=6., e_sel=1200, a_rcut=4., a_sel=300)
    pos = torch.rand((3, n, 3), generator=torch.Generator().manual_seed(62)) * 10.
    i, j, rank, delta = _neighbors(pos, None, cfg)
    assert (i[1:] >= i[:-1]).all()
    assert (i // n == j // n).all()
    dist = delta.norm(dim=1, keepdim=True)
    owner, ij, ik = _angles(i, dist, rank, cfg, 3*n)
    assert torch.equal(i[ij], owner)
    assert torch.equal(i[ik], owner)
    assert len(ij) == torch.bincount(i[dist[:, 0] < 4]).square().sum()
