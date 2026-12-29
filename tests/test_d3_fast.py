"""D3 fast/reference parity on image remainders, skewed cells and mixed batches."""
import os

import numpy as np
import pytest
import torch

from catpipe_engine import Engine, Structure
from catpipe_engine.d3 import Dispersion, _XC


@pytest.fixture(scope="module")
def engine():
    if not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"):
        pytest.skip("requires CUDA and CATPIPE_MODEL")
    return Engine(os.environ["CATPIPE_MODEL"], d3=True)


def structures():
    # Odd total size, over 1024 images for the first frame, a tilted cell
    # for the second, and more than 256 atoms for the third.
    a = Structure(np.array([6, 8]), np.array([[.1,.3,.5], [1.3,.5,.7]]), np.diag([4., 5., 6.]))
    b = Structure(np.array([26, 1, 8, 6]), np.array([[.3, .3, .2], [2.1, .7, .1],
                  [.3, 2.5, .4], [1.5, 2.3, .9]]), np.array([[7.,0.,0.], [2.,8.,0.], [-1.,3.,16.]]))
    xyz = np.indices((7, 7, 6)).reshape(3, -1).T[:257]*2.5
    c = Structure(np.full(257, 26), xyz, np.diag([20., 20., 20.]))
    return [a, b, c]


@pytest.mark.parametrize("damping", ["zero", "bj"])
def test_mixed(engine, damping):
    batch = engine.prepare_batch(structures())
    layout = batch._layout
    assert layout.bias[0].prod() > 1024
    wrapped = layout.wrap(batch.positions)
    for xc in _XC:
        ref = Dispersion(engine.device, xc, damping, "reference")
        fast = Dispersion(engine.device, xc, damping, "fast")
        a = ref(layout, wrapped)
        b = fast(layout, wrapped)
        for expected, actual, tol in zip(a, b, (2e-5, 1e-5, 1e-6)):
            torch.testing.assert_close(expected, actual, atol=tol, rtol=2e-6)
        e, f, s = fast(layout, wrapped, with_stress=False)
        assert s is None
        torch.testing.assert_close(e, b[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(f, b[1], atol=1e-6, rtol=1e-6)


def test_d3_stress_fd(engine):
    frame = structures()[1]
    def prediction(strain):
        transform = np.diag([1.+strain, 1., 1.])
        a = Structure(frame.numbers, frame.positions @ transform, frame.cell @ transform)
        return engine.calculate_tensors(engine.prepare_batch([a]), d3_only=True)
    step = 2e-3
    fd = (prediction(step).energy - prediction(-step).energy)/(2*step*np.linalg.det(frame.cell))
    torch.testing.assert_close(prediction(0.).stress[:,0,0].double(), fd, atol=2e-6, rtol=1e-3)


def test_d3_backend_name(engine):
    with pytest.raises(ValueError, match="d3_backend"):
        Dispersion(engine.device, "pbe", "zero", "unknown")
