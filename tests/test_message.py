"""SphConv3 neighbor aggregation, including duplicates, masked slots and partial tiles."""
from types import SimpleNamespace

import pytest
import torch

from catpipe_engine.message import aggregate, select_message


def test_message_fallback():
    model = SimpleNamespace(z_emb=SimpleNamespace(weight=torch.empty(1)))
    assert select_message(model, "auto") == "torch"
    assert select_message(model, "torch") == "torch"
    for name in ("unknown", "cuda"):
        with pytest.raises(ValueError):
            select_message(model, name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width,h", [(1, 5), (7, 9), (9, 13), (64, 13), (129, 9)])
@pytest.mark.parametrize("first_layer", [True, False])
def test_aggregation(width, h, first_layer):
    n = 5
    torch.manual_seed(13)
    # A non-contiguous layout and repeated images of the same sender.
    def data(rows, cols, grad=True):
        return torch.randn(cols, rows, device="cuda").T.requires_grad_(grad)

    d = data(n, 128, not first_layer)
    r, a, b = data(n*width, 128), data(n*width, 3), data(n*width, h)
    edges = torch.randint(0, n, (width, n), device="cuda").T
    edges[0] = -1
    edges[-1] = 1
    edges[2, ::3] = -1
    pair = d[edges.clamp_min(0)] * r.reshape(n, width, 128)
    pair = pair * (edges >= 0).unsqueeze(-1)
    expected = (pair.sum(1), *(torch.bmm(y.reshape(n, width, -1).transpose(1, 2), pair)
                               for y in (a, b)))
    actual = aggregate(d, r, edges, a, b)
    upstream = [torch.randn_like(v) for v in actual]
    inputs = (r, a, b) if first_layer else (d, r, a, b)
    ref = torch.autograd.grad(expected, inputs, upstream)
    result = torch.autograd.grad(actual, inputs, upstream)
    for x, y in zip((*expected, *ref), (*actual, *result)):
        torch.testing.assert_close(x, y, rtol=2e-5, atol=6e-5)
    for x in actual:
        assert not x[0].any()
    with pytest.raises(ValueError):
        aggregate(d.double(), r, edges, a, b)
    with pytest.raises(ValueError):
        aggregate(d, r, edges.int(), a, b)
