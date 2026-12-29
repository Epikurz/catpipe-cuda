"""Optional comparison on the same final eight interior OC20NEB images."""
import argparse
import csv
import io
from pathlib import Path
import tarfile

import numpy as np
from ase.io.trajectory import Trajectory

from run import CASES, MODELS, ROOT


def extract(archive, output):
    wanted = {v["file"]: k for k, v in CASES.items()}
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz", bufsize=2**20) as tar:
        for entry in tar:
            name = Path(entry.name).name
            if name not in wanted or not entry.isfile():
                continue
            case = wanted.pop(name)
            with Trajectory(io.BytesIO(tar.extractfile(entry).read())) as tr:
                if len(tr) % 10:
                    raise ValueError(name)
                print(case, "endpoint energy labels", sum(
                    tr[i].calc is not None and "energy" in tr[i].calc.results
                    for i in range(len(tr)) if i % 10 in (0, 9)), flush=True)
                with Trajectory(output / (case + ".traj"), "w") as out:
                    for i in range(-10, 0):
                        out.write(tr[i])
            if not wanted:
                break
    if wanted:
        raise ValueError(f"Missing records {wanted}")


def score(backend, model, folder):
    from catpipe_engine.backends import create_engine
    engine = create_engine(model, backend=backend, batch_size=MODELS[backend][1], d3=False)
    if backend == "turbomace":
        # Many different elements, only eight images per composition.
        engine.model.engine.set_options(False, 1e-7, 512 * 1024**2)
    with (folder / (backend + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "image", "DFT_relative_eV", "model_relative_eV",
                    "ads_force_mae_eV_A"])
        for case in CASES:
            with Trajectory(folder / (case + ".traj")) as tr:
                frames = list(tr[1:9])
            ref = np.array([a.get_potential_energy() for a in frames])
            pred = engine.calculate_batch(frames)
            energies = np.array([p.energy for p in pred])
            for i, (a, p) in enumerate(zip(frames, pred, strict=True)):
                diff = p.forces - a.get_forces(apply_constraint=False)
                mae = np.abs(diff[a.get_tags() == 2]).mean()
                w.writerow([case, i + 1, ref[i] - ref[0], energies[i] - energies[0], mae])
            f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["extract", *MODELS])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT / "runs/paths")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.action == "extract":
        if not args.archive:
            parser.error("--archive is required")
        extract(args.archive, args.folder)
    else:
        score(args.action, args.model or ROOT / "models" / MODELS[args.action][0], args.folder)
