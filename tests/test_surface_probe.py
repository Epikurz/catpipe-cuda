import numpy as np
import pytest
from ase.build import fcc111
from ase.io import write

from catpipe_engine._chem.surface_probe import rolling_surface, _from_top
from catpipe_engine._chem.vasptools import struct


def test_reachable_wraps_both_lateral_seams_only():
    free = np.zeros((5, 6, 5), bool)
    free[0, 0, 2:] = True
    free[4, 0, 2] = free[4, 5, 2] = True
    free[2, 2, 2] = free[0, 0, 0] = True
    connected = _from_top(free)
    assert connected[4, 5, 2] and connected.sum() == 5
    assert not connected[2, 2, 2] and not connected[0, 0, 0]


def test_side_access_but_no_tunneling_through_roof():
    # The target sits directly below a roof atom and above the slab midpoint.
    # In the small cell periodic roof images close the entire top face.
    p = [[0,0,-8], [0,0,0], [0,0,4]]
    def run(width):
        return rolling_surface(p, np.diag([width,width,22]), [1,1,1], probes=(.6,))
    assert run(2).indices == (2,)
    open_slab = run(10)
    assert open_slab.indices == (1,2)
    assert open_slab.areas[0][1] == pytest.approx(4*np.pi*1.6**2, rel=.01)
    both = rolling_surface(p, np.diag([3,3,22]), [1,1,1])
    assert both.areas[0][1] > 1 and both.areas[1][1] == 0
    assert both.indices == (2,)


def test_oblique_cell_periodic_images_and_atom_order():
    a = fcc111("Cu", size=(2,2,4), vacuum=9)
    def run(pos):
        return rolling_surface(pos, a.cell.array, [1.32]*len(a))
    r = run(a.positions)
    assert r.indices == (12,13,14,15)
    shifted = a.positions + [1.1, -2, 4]
    shifted[12] += 2*a.cell[0] - a.cell[1]
    t = run(shifted)
    assert r.indices == t.indices
    np.testing.assert_allclose(r.areas, t.areas, atol=.12)
    assert run(shifted[::-1]).indices == (0,1,2,3)


def test_dispatch_and_cache(tmp_path,monkeypatch):
    a = fcc111("Cu", size=(2,2,4), vacuum=9)
    path = tmp_path/"slab.vasp"
    write(path, a, direct=True)
    g = struct(str(path))
    monkeypatch.delenv("CATPIPE_SURFACE_METHOD",raising=False)
    assert g.getsurface(indices=True)==[12,13,14,15]
    first = g.surface_selection
    assert first.method=="probe"
    assert g.delaunaysites(periodic_fallback=True)
    assert g.surface_selection is first
    monkeypatch.setenv("CATPIPE_SURFACE_METHOD","alpha")
    g.getsurface()
    assert g.surface_selection.method=="plateau"
    g.getsurface("probe")
    assert g.surface_selection is first
    monkeypatch.setenv("CATPIPE_SURFACE_METHOD","typo")
    with pytest.raises(ValueError, match="CATPIPE_SURFACE_METHOD"):
        g.getsurface()


def test_invalid_settings():
    with pytest.raises(ValueError):
        rolling_surface([[0,0,0]],np.eye(3),[1],probes=())
    with pytest.raises(ValueError):
        rolling_surface([[0,0,0]],np.zeros((3,3)),[1])


def test_anchor_depth_and_elements(monkeypatch):
    from catpipe_engine._chem import surface_probe as sp
    points = np.array([[0., 0., 5.], [1., 1., 6.], [2., 2., 4.]])
    outer = sp.ProbeSelection((0,), (.6,), ((2., 0., 0.),))
    seen = []
    def accessible(xyz, cell, radii, element):
        seen.append(element)
        return sp.ProbeSelection((1, 2), (.31,), ((0., 2., 2.),))
    monkeypatch.setattr(sp, "_element_area", accessible)
    result = sp.anchor_surface(points, np.eye(3), np.ones(3), "HCHON", outer)
    assert seen == list("CHNO")
    assert result.indices == (0, 1)
    assert sp.anchor_surface(points, np.eye(3), np.ones(3), ["Fe"], outer) is outer
