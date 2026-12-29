"""Lossless, budget-limited Auto-TS inputs, stored before the first search."""
import json
from pathlib import Path

import numpy as np

from .constraints import selection


def save_queue(root, pairs, options, *, d3=None, d3_damping=None, backend=None):
    from .workflow import _json_default

    path = Path(root) / "pair_inputs.npz"
    frames = [(p.initial, p.final) for p in pairs]
    rows = [dict(priority=i, reaction=p.reaction, permutation=p.permutation,
                 is_index=p.is_index, fs_index=p.fs_index, is_member=p.is_member,
                 is_rep_eV=getattr(p, "is_energy", None), fs_rep_eV=getattr(p, "fs_energy", None),
                 fs_member=p.fs_member, total_move_A=p.total_move)
            for i, p in enumerate(pairs)]
    metadata = json.dumps(dict(version=1, pairs=rows, ts_options=options, backend=backend, d3=d3, d3_damping=d3_damping),
                          allow_nan=False, default=_json_default)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, metadata=metadata,
            numbers=[[a.numbers for a in pair] for pair in frames],
            positions=[[a.positions for a in pair] for pair in frames],
            cell=[[a.cell.array for a in pair] for pair in frames],
            pbc=[[a.pbc for a in pair] for pair in frames],
            fixed=[[selection(a, allow_frozen=True)[0] for a in pair] for pair in frames])
    tmp.replace(path)
    return dict(file=path.name, count=len(rows), version=1)


def load_pair(directory, priority):
    """Return mapped ASE endpoints, pair metadata and single-path Auto-TS controls."""
    from ase import Atoms
    from ase.constraints import FixAtoms

    with np.load(Path(directory) / "pair_inputs.npz", allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta["version"] != 1:
            raise ValueError("Unsupported pair archive version")
        if type(priority) is not int or not 0 <= priority < len(meta["pairs"]):
            raise IndexError("Pair priority outside the archived queue")
        row = meta["pairs"][priority]
        if row["priority"] != priority:
            raise ValueError("Inconsistent pair priority")
        arrays = {key: data[key][priority] for key in ("numbers", "positions", "cell", "pbc")}
        ends = [Atoms(**{key: v[i] for key, v in arrays.items()},
                      constraint=FixAtoms(mask=mask) if mask.any() else None)
                for i, mask in enumerate(data["fixed"][priority])]
    return ends[0], ends[1], row, meta["ts_options"]


def replay_pair(engine, directory, priority, **overrides):
    """Recompute a single path without enumeration or cross-pair deduplication."""
    root = Path(directory)
    initial, final, row, options = load_pair(root, priority)
    if overrides.get("verify") is False and "mass_weighted_screen" not in overrides:
        overrides["mass_weighted_screen"] = False
    return engine.auto_ts(initial, final, config=root/"config.json", site_root=root,
                          reaction=row["reaction"], **{**options, **overrides})


def main():
    """Run one archived pair into a separate output directory."""
    import argparse
    from .auto_ts_cli import save_auto_ts
    from .backends import create_engine, add_backend_args

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path, help="reaction folder containing pair_inputs.npz")
    parser.add_argument("priority", type=int, help="zero-based queue position")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--d3", action=argparse.BooleanOptionalAction, default=None)
    add_backend_args(parser)
    parser.set_defaults(backend=None)
    parser.add_argument("--d3-damping", choices=("zero", "bj"))
    parser.add_argument("--options", type=json.loads, default={}, help="JSON Auto-TS overrides")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    if not isinstance(args.options, dict):
        parser.error("--options must be a JSON object")
    with np.load(args.directory/"pair_inputs.npz", allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
    d3 = meta.get("d3") if args.d3 is None else args.d3
    damping = meta.get("d3_damping")
    if isinstance(damping, int):  # Older HPNN archives stored the kernel enum.
        damping = ("zero", "bj")[damping]
    damping = args.d3_damping or damping or "zero"
    if d3 is None:
        parser.error("Choose --d3 or --no-d3 for an archive without dispersion metadata")
    backend = args.backend or ("hpnn2" if meta.get("backend") == "hpnn2" and args.model.suffix.lower() == ".pth" else "auto")
    engine = create_engine(args.model, backend=backend, device=args.device, batch_size=args.batch_size,
                           stage="search", d3=d3, d3_damping=damping, d3_backend=args.d3_backend)
    result = replay_pair(engine, args.directory, args.priority, **args.options)
    save_auto_ts(result, args.output)
    print(result.status, "verified", result.verified)


if __name__ == "__main__":
    main()
