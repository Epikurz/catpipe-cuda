import argparse
import inspect
import os

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from catpipe_engine import Engine
from catpipe_engine.constraints import add_constraint_args, constraint_args, height_limit, selection
from catpipe_engine.neb import _band


def test_public_interface():
    for name in ("optimize", "prepare_path", "neb", "dimer", "dimer_batch", "frequency", "connectivity"):
        params = inspect.signature(getattr(Engine, name)).parameters
        for key in ("fixed_indices", "active_indices", "fix_below", "max_height_to_fix", "fix_mode"):
            assert params[key].kind == inspect.Parameter.KEYWORD_ONLY
    parser = argparse.ArgumentParser()
    add_constraint_args(parser)
    for flag in ("--fix-below", "--max-height-to-fix"):
        args = parser.parse_args([flag,"2","--fixed-indices","0","--active-indices","1","2"])
        assert constraint_args(args) == dict(fix_below=2., fixed_indices=[0], active_indices=[1,2])
    with pytest.raises(ValueError):
        height_limit(1., 2.)
    with pytest.raises(ValueError):
        height_limit(None, np.nan)


def test_mask_union_and_threshold():
    a = Atoms("H5", positions=[[0., 0., z] for z in range(5)])
    a.set_constraint(FixAtoms(indices=[4]))
    mask, active = selection(a, fixed_indices=[2], fix_below=1.)
    assert mask.tolist() == [True,False,True,False,True]
    assert active.tolist() == [1,3]
    assert selection(a, active_indices=[3], fix_below=1.)[0].tolist() == [True]*3+[False,True]
    for forbidden in (0,2,4):
        with pytest.raises(ValueError, match="overlap"):
            selection(a, [2], [forbidden], 1.)


def test_neb_height_is_from_first_image():
    a = Atoms("CO", positions=[[0.,0.,0.],[0.,0.,2.]], cell=[10]*3, pbc=True)
    b = a.copy()
    b.positions[1,2] = .9
    _, path, fixed = _band(a, b, 3, (), None, True, fix_below=1.)
    assert fixed.tolist() == [True,False]
    np.testing.assert_array_equal(path[:,0], 0.)
    b.positions[0,2] = .2
    with pytest.raises(ValueError, match="Fixed atoms"):
        _band(a, b, 3, (), None, True, fix_below=1.)


@pytest.mark.skipif(not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"),
                    reason="needs CUDA and CATPIPE_MODEL")
def test_all_cuda_interfaces():
    engine = Engine(os.environ["CATPIPE_MODEL"])
    a = Atoms("CO", positions=[[0.,0.,.1],[0.,0.,1.3]], cell=[12]*3, pbc=True)
    b = a.copy()
    b.positions[:,2] = [1.4, .1]
    results = engine.optimize([a,b], max_height_to_fix=.5, steps=1)
    assert [r.active_indices.tolist() for r in results] == [[1],[0]]
    for i, r in enumerate(results):
        np.testing.assert_array_equal(r.positions[i], [0.,0.,.1])
    mode = np.ones((2,3))
    dimers = engine.dimer_batch([a,b], [mode,mode], fix_below=.5, steps=0)
    assert [r.active_indices.tolist() for r in dimers] == [[1],[0]]
    c = a.copy()
    c.positions[1,2] += .1
    for kw in (dict(active_indices=[1]), dict(fix_below=.5)):
        out = (engine.optimize([a], steps=0, **kw)[0],
               engine.dimer(a, mode, steps=0, backend="python", **kw),
               engine.neb(a,c,n_images=1,steps=0,**kw),
               engine.frequency(a, **kw),
               engine.connectivity(a, mode, ts_fmax=1.e6, steps=0, **kw))
        assert all(r.active_indices.tolist()==[1] for r in out)
        assert out[3].evaluations == 6
        np.testing.assert_array_equal(out[-1].plus.structure.positions[0], a.positions[0])


@pytest.mark.parametrize("mode,value,expected", [
    ("absolute", 3, [1,2,3]), ("relative", 1, [1,2,3]),
    ("percent", .5, [1,2]), ("percent", .01, [1]),
    ("percent", 1, []), ("relative", 0, []), (None, 3, [1])])
def test_catpipe_height(mode, value, expected):
    a = Atoms("H4", positions=[[0.,0.,z] for z in (6.,2.,3.,3.)])
    mask, _ = selection(a, fix_below=height_limit(None, value, mode))
    assert np.flatnonzero(mask).tolist() == expected
