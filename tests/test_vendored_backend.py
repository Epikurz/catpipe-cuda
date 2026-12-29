"""Regression checks for the source distribution and installed private backend."""
from pathlib import Path
import hashlib
import csv
import importlib.util
import sys
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_upstream_manifest():
    vendor = ROOT / "third_party/turbomace"
    with (vendor / "FILES.tsv").open(encoding="utf-8") as f:
        entries = list(csv.DictReader(f, delimiter="\t"))
    assert len(entries) > 100
    for row in entries:
        source = vendor / row["path"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert (digest == row["upstream_sha256"]) == (row["status"] == "unchanged"), source
        assert source.suffix not in {".tmace", ".model", ".json", ".bin", ".pth", ".gz"}
    assert not (vendor / "cpp/dispersion").exists()
    assert not list(vendor.rglob("*.tmace"))


@pytest.mark.skipif(importlib.util.find_spec("catpipe_turbomace") is None,
                    reason="install the compiled wheel first")
def test_private_backend():
    subprocess.run([sys.executable, "-c", """
import sys
import torch
import catpipe_turbomace as tm
from catpipe_turbomace import _core
from catpipe_turbomace.relax import Relaxation, NoCell, LBFGS
from catpipe_turbomace._evaluation import BatchedEvaluator
from catpipe_turbomace.neighbors import batched_neighbor_list
assert tm.__version__ == '0.1.1'
assert not _core.has_dispersion
assert not any(m == 'turbomace' or m.startswith('turbomace.') for m in sys.modules)
"""], check=True)
