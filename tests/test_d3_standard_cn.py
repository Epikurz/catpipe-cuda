"""Protect the CC-D3 convention and fixed-cell CUDA pointer ABI."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from catpipe_engine.campaign_state import signature
from catpipe_engine.d3 import Dispersion
from catpipe_engine.turbo_d3 import PackedD3


def test_d3_checkpoint_revision(tmp_path):
    model = tmp_path / "dummy"
    model.write_text("x")
    engine = SimpleNamespace(model_path=model)
    for name in ("fast", "reference", "cc-d3-fast", "cc-d3-reference", "turbomace"):
        engine.dispersion = SimpleNamespace(backend=name, xc="pbe", damping="zero")
        stamp = signature(engine, model, {})
        assert ("cc_d3_revision" in stamp) == (name != "turbomace")
    engine.dispersion = None
    assert "cc_d3_revision" not in signature(engine, model, {"with_D3": False})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not os.getenv("CATPIPE_D3_TABLE"), reason="External D3 parameters required")
@pytest.mark.parametrize("backend", ["fast", "reference"])
def test_packed_wrap_and_precision(backend):
    kernel = Dispersion(torch.device("cuda:0"), "pbe", "zero", backend)
    cell = np.array([[7.123456789, 0, 0], [2.4, 8.456789123, 0], [1., 3., 17.]])
    layout = PackedD3(kernel, [26, 26, 6, 8], cell[None], [4], True)
    assert layout.cell.dtype == layout.inv.dtype == torch.float64
    xyz = torch.tensor([[1, 1, 1], [3.2, 1, 1], [1, 1, 3], [1, 1, 4.15]],
                       device=kernel.table.device, dtype=torch.float64)
    moved = xyz.clone()
    moved[2] += 5 * layout.cell[0, 1] - 3 * layout.cell[0, 2]
    for a, b in zip(layout(xyz, True), layout(moved, True)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
