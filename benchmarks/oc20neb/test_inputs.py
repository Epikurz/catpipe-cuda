"""Offline checks for the OC20NEB test package, using the CatPipe environment."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ase.io import read

try:
    import tomllib
except ImportError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / "cases.json").read_text())


class Inputs(unittest.TestCase):
    def test_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            for backend, batch in (("turbomace", 16), ("eqv2", 4)):
                cmd = [sys.executable, str(ROOT / "run.py"), backend, "--out", tmp,
                       "--set", "all", "--prepare-only"]
                subprocess.run(cmd, check=True, capture_output=True)
                for case, meta in CASES.items():
                    folder = Path(tmp) / backend / case
                    config = tomllib.loads((folder / "catpipe.toml").read_text())
                    calc = config["calculator"]
                    self.assertEqual((calc["backend"], calc["batch_size"],
                                      calc["dispersion"]), (backend, batch, "none"))
                    self.assertEqual(config["search"]["max_pairs"], 12)
                    self.assertEqual(config["search"]["verified_target"], 1)
                    self.assertTrue(config["verification"]["downhill"])
                    surface = config["surface"]
                    slab = read(folder / surface["structure"])
                    self.assertEqual(len(slab), int(meta["natoms"]))
                    fixed = set(surface["fixed_indices"])
                    self.assertEqual(fixed, set(slab.constraints[0].get_indices()))
                    self.assertEqual(len(fixed), int(meta["fixed"]))
                    reactions = json.loads((folder / "reactions.json").read_text())
                    self.assertEqual(sum(map(len, reactions.values())), 1)
                again = subprocess.run(cmd, capture_output=True, text=True)
                self.assertNotEqual(again.returncode, 0)
                self.assertIn("already exists", again.stderr)

    def test_profiles(self):
        with (ROOT / "images.csv").open() as f:
            images = list(csv.DictReader(f))
        with (ROOT / "profiles.csv").open() as f:
            profiles = {r["case"]: r for r in csv.DictReader(f)}
        self.assertEqual(set(profiles), set(CASES))
        self.assertEqual(len(images), 8 * len(CASES))
        for case, metrics in profiles.items():
            path = [r for r in images if r["case"] == case]
            self.assertEqual([int(r["image"]) for r in path], list(range(1, 9)))
            for model in ("DFT", "eqv2", "turbomace"):
                values = [float(r[model]) for r in path]
                self.assertEqual(values[0], 0)
                self.assertAlmostEqual(max(values), float(metrics[model + "_rise"]), delta=1e-5)
                self.assertEqual(values.index(max(values)) + 1, int(metrics[model + "_image"]))

    def test_reference(self):
        with (ROOT / "reference.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = {(case, backend) for case, meta in CASES.items()
                    for backend in ("eqv2", "turbomace")
                    if backend == "turbomace" or meta["set"] == "paired"}
        self.assertEqual({(r["case"], r["backend"]) for r in rows}, expected)
        self.assertEqual(len(rows), len(expected))
        for r in rows:
            self.assertLessEqual(int(r["attempts"]), 12)
            self.assertEqual(r["state"] == "verified", int(r["verified_groups"]) > 0)
            if r["state"] == "verified":
                self.assertLess(float(r["imaginary_cm1"]), 0)
                self.assertGreaterEqual(float(r["dimer_fmax"]), 0)


if __name__ == "__main__":
    unittest.main()
