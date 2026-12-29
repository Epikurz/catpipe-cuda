"""Real spherical grid factorization and packed SO(2) layout."""
import torch


def layout(lmax, mmax):
    """Return signed orders in l-major order, then the permutation to m-major."""
    orders = [m for l in range(lmax + 1)
              for m in range(-min(l, mmax), min(l, mmax) + 1)]
    signed = [0] + [s for m in range(1, mmax + 1) for s in (m, -m)]
    permutation = [i for m in signed for i, value in enumerate(orders) if value == m]
    return orders, permutation


def _factor(matrix, orders):
    k = len(orders)
    if matrix.shape != (18, 18, k) or matrix.dtype != torch.float32:
        raise ValueError(f'Expected FP32 18x18x{k} S2 grid')
    x = matrix.detach().cpu().double()
    maximum = max(orders)
    indices = torch.tensor(orders) + maximum
    lon = torch.empty(18, 2 * maximum + 1, dtype=x.dtype)
    lat = torch.empty(18, k, dtype=x.dtype)
    for m in range(lon.shape[1]):
        mask = indices == m
        y = x[:, :, mask].permute(0, 2, 1).reshape(-1, 18)
        row, pivot = divmod(int(y.abs().argmax()), 18)
        lon[:, m] = y[row] / y[row, pivot]
        lat[:, mask] = x[:, pivot, mask]
    if not torch.allclose(lat[:, None] * lon[:, indices], x, rtol=2e-6, atol=1e-8):
        raise ValueError("Non-separable S2 grid")
    return torch.cat([lat.flatten(), lon.flatten()]).float()
