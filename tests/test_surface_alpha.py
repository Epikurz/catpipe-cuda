import numpy as np
import pytest
from ase.build import fcc111
from ase.io import write

from catpipe_engine._chem.surface_alpha import plateau, scan, select_surface
from catpipe_engine._chem.vasptools import struct


def test_membership_not_count_and_empty_mesh():
    ids = [(0,1)]*2 + [(0,2)]*3 + [()]*7 + [(1,2)]*6
    seq = list(zip(np.arange(20,38)/100, ids))
    r = plateau(seq, 0)
    assert (r.indices, r.alpha, r.interval) == ((0,2), .23, (.22,.24))
    assert plateau(seq[:2], 0) is None


def test_widest_stable_set():
    seq = list(zip(np.arange(30,38)/100, [(0,)]*5 + [(0,2)]*3))
    assert plateau(seq, 0).alpha == .32


def test_flat_periodic_cell(tmp_path):
    atoms = fcc111("Cu",size=(1,1,1),vacuum=7)
    r = select_surface(atoms.positions, atoms.cell.array)
    assert r.indices == (0,) and r.method == "height_fallback" and r.alpha is None
    path = tmp_path/"slab.vasp"
    write(path, atoms, direct=True)
    assert struct(str(path)).delaunaysites(periodic_fallback=True)


@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
def test_scan_matches_fixed_mesh_and_is_stable(tmp_path):
    pytest.importorskip("alphashape")
    atoms = fcc111("Cu",size=(2,2,4),vacuum=8)
    atoms.positions += np.random.default_rng(173).normal(0,.02,atoms.positions.shape)
    path = tmp_path/"slab.vasp"
    write(path, atoms, direct=True)
    g = struct(str(path))
    selected = g.getsurface("alpha", indices=True)
    r = g.surface_selection
    assert selected == [12,13,14,15]
    assert r.method == "plateau" and r.interval[0] < r.alpha < r.interval[1]
    for a in (r.alpha-.01, r.alpha, r.alpha+.01):
        assert g.getsurface(a,indices=True) == selected
    points = np.asarray([g.tran2c(a)[:3] for a in g.all])
    for a, ids in scan(points,g.D2C,[.2,.35,.45]):
        assert g.getsurface(a,indices=True) == list(ids)


def test_open_slab_fixed_alpha_misses_surface():
    atoms = fcc111("Cu",size=(2,2,4),vacuum=8)
    atoms.set_cell(atoms.cell.array*1.85,scale_atoms=True)
    points, cell = atoms.positions, atoms.cell.array
    assert scan(points,cell,[.45])[0][1] == ()
    r = select_surface(points,cell)
    assert r.method == "plateau" and r.alpha < .45
    assert r.indices == (12,13,14,15)
