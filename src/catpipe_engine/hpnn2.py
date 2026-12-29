"""Opt-in CUDA HPNN inference with spline radial weights and their derivatives."""
from pathlib import Path

import torch

from .engine import Engine


class HPNN2Engine(Engine):
    """Reuse the HPNN solver stack with the CUDA Hermite spline operator."""

    backend = "hpnn2"

    def __init__(self, model, device="cuda:0", batch_size=8, cuda_graph=True, *,
                 radial="auto", **options):
        if Path(model).suffix.lower() != ".pth":
            raise ValueError("hpnn2 requires a compatible .pth model")
        if torch.device(device).type != "cuda":
            raise ValueError("hpnn2 requires CUDA. Use hpnn for CPU inference.")
        if radial not in ("auto", "spline"):
            raise ValueError("hpnn2 requires radial='spline' or 'auto'")
        super().__init__(model, device, batch_size, cuda_graph, radial="spline", **options)
