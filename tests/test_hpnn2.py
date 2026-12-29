from types import SimpleNamespace

import pytest

from catpipe_app import project
from catpipe_engine import Engine, HPNN2Engine, create_engine
from catpipe_engine.backends import resolve_backend
from catpipe_engine.campaign_state import signature


def test_explicit_backend(monkeypatch):
    def setup(self, *args, **kwargs):
        self.options = kwargs

    monkeypatch.setattr(Engine, "__init__", setup)
    for kind in ("auto", "hpnn"):
        old = create_engine("test.pth", backend=kind)
        assert type(old) is Engine and "radial" not in old.options
    for stage in ("prepare", "filter", "search"):
        new = create_engine("test.pth", backend="hpnn2", stage=stage, radial="auto", d3=True)
        assert type(new) is HPNN2Engine
        assert new.backend == "hpnn2" and new.options["radial"] == "spline"
        assert new.options["d3"] and old.backend == "hpnn"


@pytest.mark.parametrize("model", ["wrong.tmace", "wrong.pt", "wrong.model"])
def test_bad_file(model):
    with pytest.raises(ValueError):
        resolve_backend(model, "hpnn2")


def test_hpnn2_requires_spline():
    with pytest.raises(ValueError, match="CUDA"):
        create_engine("x.pth", backend="hpnn2", device="cpu")
    with pytest.raises(ValueError, match="spline"):
        create_engine("x.pth", backend="hpnn2", radial="cuda")


def test_project_and_checkpoint(tmp_path, monkeypatch):
    model = tmp_path / "example.pth"
    model.write_bytes(b"dummy")
    project.init(tmp_path, model=model, example_surface=True, template="co")
    path = tmp_path / "catpipe.toml"
    assert project.load(path).backend == "hpnn"
    path.write_text(path.read_text().replace("[calculator]", '[calculator]\nbackend = "hpnn2"'))
    p = project.load(path)
    assert p.backend == "hpnn2"
    monkeypatch.setattr(Engine, "__init__", lambda self, *a, **kw: None)
    assert project.campaign_engine(p, "search").backend == "hpnn2"
    engine = SimpleNamespace(model_path=model)
    plan = {"with_D3": False}
    old = signature(engine, p.slab, plan)
    engine.backend = "hpnn"
    assert signature(engine, p.slab, plan) == old and "backend" not in old
    engine.backend = "hpnn2"
    assert signature(engine, p.slab, plan) == dict(old, backend="hpnn2")


def test_gpu_coexistence():
    import os
    import numpy as np
    import torch
    from ase import Atoms

    model = os.getenv("CATPIPE_MODEL")
    if not model or not torch.cuda.is_available():
        pytest.skip("requires CUDA and CATPIPE_MODEL with Fe/C/O support")
    slab = Atoms("FeCO", positions=[[3, 3, 1], [3, 3, 2.8], [3, 3, 4]],
                 cell=[7, 7, 14], pbc=True)
    old = create_engine(model)
    new = create_engine(model, backend="hpnn2")
    direct, = old.calculate_batch([slab])
    interpolated, = new.calculate_batch([slab])
    repeat, = old.calculate_batch([slab])
    assert new.radial_backend == "spline" and old.radial_backend == "cuda"
    for pred in (interpolated, repeat):
        assert abs(direct.energy - pred.energy) < 1e-4
        np.testing.assert_allclose(pred.forces, direct.forces, atol=1e-4, rtol=1e-5)
