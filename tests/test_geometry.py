import itertools

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.data import covalent_radii

from catpipe_engine import geometry as geo
from catpipe_engine._chem.lasptools import ALLSTR
from catpipe_engine._chem.structure_filter import has_overlap
from catpipe_engine.lasp_output import _block


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def device(request):
    return request.param


def pair(length, energy=0.):
    return Atoms("CO", positions=[[0,0,0],[length,0,0]], cell=[12]*3, pbc=True,
                 info={"energy":energy})


@pytest.mark.parametrize("pbc", [(True,True,True), (True,True,False), (False,True,False),
                                 (False,False,False)])
def test_skew_mic(device,pbc):
    cell = np.array([[4.,0.,0.],[3.6,1.3,0.],[.7,.8,5.]])
    rng = np.random.default_rng(101)
    frames = [Atoms("FeCOH",scaled_positions=rng.uniform(-1,2,(4,3)),cell=cell,pbc=pbc)
              for _ in range(6)]
    shifts = np.array(list(itertools.product(*(range(-7,8) if v else (0,) for v in pbc)))) @ cell
    for a, actual in zip(frames,geo.distances(frames,device=device)):
        diff = a.positions[:,None]-a.positions
        expected = np.linalg.norm(diff[:,:,None]+shifts,axis=-1).min(-1)
        np.testing.assert_allclose(actual,expected,atol=1e-12)


def test_overlap_and_boundaries(device):
    cutoff = .7 * (covalent_radii[6]+covalent_radii[8])
    frames = [pair(cutoff),pair(cutoff-1e-9),pair(11.9),pair(2.),pair(0.),Atoms("O")]
    slab = pair(0.)
    slab.positions[1,2] = 11.9
    slab.pbc = [True,True,False]
    frames.append(slab)
    np.testing.assert_array_equal(geo.overlaps(frames, device=device),
                                  [False,True,True,False,True,False,False])
    np.testing.assert_array_equal(geo.overlaps(frames, device=device),[has_overlap(f) for f in frames])
    slab.cell[2] = 0.
    assert not geo.overlaps([slab],device=device)[0]


def test_fingerprint_conventions(device):
    a = Atoms("COC", scaled_positions=[[0,0,0],[.49,.49,0],[.5,.25,0]],
              cell=[[4,0,0],[3,2,0],[0,0,10]],pbc=[True,True,False])
    f = geo.fingerprints([a,a[[2,1,0]]],device=device)
    np.testing.assert_allclose(f[0],f[1],atol=1e-12)
    assert geo.distances([a],device=device)[0,0,1] < 1.5
    assert f[0][-1] > 1.
    a.positions[2,2] = 9.9
    assert geo.distances([a],device=device)[0,0,2] > 9.
    assert geo.fingerprints([a],device=device).max() < 4.


def test_stable_greedy_and_strict_thresholds(device):
    # B is near both A and C. Rejected B must never suppress C.
    a,b,c = map(pair,[1.,1.2,1.4])
    assert geo.deduplicate([b,c,a],[.01,.02,0],device=device)==[2,1]
    assert geo.deduplicate([a,a,a],[0,.1,0],device=device)==[0,1]
    threshold = np.linalg.norm(np.subtract(*geo.fingerprints([a,b],device="cpu")))
    assert geo.deduplicate([a,b],[1,1],dist_dif=threshold,device=device)==[0,1]


def test_archive_parity(device):
    from catpipe_engine._chem.lasptools import carblocklist2strulist
    frames = [pair(x) for x in [1.,1.01,1.11,2.,2.41,2.01,2.42]]
    archive = ALLSTR([])
    blocks = [_block(x,None,i)[0] for i,x in enumerate(frames)]
    archive.allstr = carblocklist2strulist(blocks)
    structures = [r[0] for r in archive.allstr]
    np.testing.assert_allclose(geo.fingerprints(structures,device=device),
                               [s.vect_dist() for s in structures],atol=1e-12)
    archive.delsame(device="reference")
    expected = [r[2] for r in archive.cleanstr]
    archive.allstr = carblocklist2strulist(blocks)
    archive.delsame(device=device)
    assert [r[2] for r in archive.cleanstr]==expected


def test_invalid_and_empty():
    assert geo.deduplicate([],[])==[]
    assert geo.overlaps([]).shape==(0,)
    with pytest.raises(ValueError):
        geo.deduplicate([pair(1.)],[np.nan])
    with pytest.raises(ValueError):
        geo.overlaps([pair(1.)],factor=0)
    with pytest.raises(ValueError):
        geo.fingerprints([pair(1.),pair(1.)[::-1]])
    with pytest.raises(ValueError):
        geo.distances([Atoms("CO",pbc=True)])


def test_package_has_no_external_catpipe_imports():
    import ast
    from pathlib import Path
    for path in Path(geo.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for name in modules:
                assert name.split(".")[0] not in {"catpipe", "catpipe_dev"}, (path, name)


def test_mapping_uses_first_kept_match_and_full_input_indices():
    a,b,c = map(pair,[1.,1.2,1.4])
    keep,reps = geo.deduplicate([b,c,a],[.02,.01,0],return_mapping=True)
    assert keep==[2,1] and reps==[2,1,2]
    keep,reps = geo.deduplicate([b,c,a],[.01,.02,0],return_mapping=True)
    assert keep==[2,1] and reps==[2,1,2]
    assert geo.deduplicate([],[],return_mapping=True)==([],[])
