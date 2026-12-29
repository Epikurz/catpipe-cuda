"""ARC to packed NumPy predictions."""
import argparse
from pathlib import Path

import numpy as np

from .backends import add_backend_args, cli_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_backend_args(parser)
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--message", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--radial", choices=("auto", "torch", "cuda", "spline"), default="auto")
    parser.add_argument("--harmonics", choices=("auto", "torch", "cuda"), default="auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--d3", action="store_true", help="Add periodic CUDA D3")
    parser.add_argument("--d3-xc", default="pbe")
    parser.add_argument("--d3-damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--skin", type=float, default=0.3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    try:
        from ase.io import iread
    except ImportError:
        parser.error("ARC input requires ASE. Install catpipe-cuda[arc].")
    engine = cli_engine(args, parser)
    results = engine.calculate_batch(iread(args.input, index=":", format="dmol-arc"))
    if not results:
        parser.error("No input frames")
    offsets = np.cumsum([0] + [len(r.forces) for r in results])
    with args.output.open("xb") as stream:
        np.savez(stream, energy=np.array([r.energy for r in results]),
                 forces=np.concatenate([r.forces for r in results]), offsets=offsets,
                 stress=np.stack([r.stress if r.stress is not None else np.full(6, np.nan) for r in results]))
    print(f"{len(results)} frames written to {args.output}")


if __name__ == "__main__":
    main()
