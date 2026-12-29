"""Factor the OC20 31M spherical grid into latitude and longitude tables."""
import torch


def _factor(matrix):
    # For each signed order, columns share a longitude basis. Normalize
    # at its largest sample and verify against the actual checkpoint grid.
    if matrix.shape != (18, 18, 19) or matrix.dtype != torch.float32:
        raise ValueError('Expected FP32 18x18x19 S2 grid')
    x = matrix.detach().cpu().double()
    orders = torch.tensor([2, 1, 2, 3] + list(range(5))*3)
    lon = torch.empty(18, 5, dtype=x.dtype)
    lat = torch.empty(18, 19, dtype=x.dtype)
    for m in range(5):
        mask = orders == m
        y = x[:, :, mask].permute(0, 2, 1).reshape(-1, 18)
        row, pivot = divmod(int(y.abs().argmax()), 18)
        lon[:, m] = y[row] / y[row, pivot]
        lat[:, mask] = x[:, pivot, mask]
    torch.testing.assert_close(lat[:, None] * lon[:, orders], x, rtol=2e-6, atol=1e-8)
    return torch.cat([lat.flatten(), lon.flatten()]).float()
