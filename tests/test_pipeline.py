from types import SimpleNamespace as NS
import csv
import json
import numpy as np
import pytest
from ase.io import read

from catpipe_engine import Engine
from catpipe_engine.products import movie


def test_queue_logs_and_survives_error(tmp_path):
    slab = tmp_path/"surface.vasp"
    slab.touch()
    calls = []
    class Stub:
        run_pipeline = Engine.run_pipeline

        def run_dissociation(self, slab, folder, **options):
            calls.append(options)
            if options["reactant"] == "bad":
                raise ValueError("bad reaction")
            (folder/"good").mkdir(parents=True)
            hit = dict(key="p", ts_eV=-3., verification=dict(verified=True,
                       energies=dict(ts_eV=-3., initial_eV=-4., barrier_eV=1.)))
            (folder/"good/index.json").write_text(json.dumps([hit]))
            return NS(report=dict(status="good", counts=dict(good=1, verified=1, matched=0),
                                  attempts=[{}], pair_count=2))

    root = tmp_path/"out"
    tasks = [dict(reactant="bad"), dict(reactant="CO", ts_options=dict(verify=True))]
    summary = Stub().run_pipeline(slab, root, tasks, defaults=dict(ts_options=dict(neb_steps=45)))
    assert summary["errors"] == 1 and summary["counts"]["verified"] == 1
    assert calls[1]["save_all"] and calls[1]["ts_options"] == dict(neb_steps=45, verify=True)
    assert (root/"reaction_001/error.log").exists()
    assert [json.loads(line)["event"] for line in (root/"pipeline.jsonl").read_text().splitlines()] == [
        "start", "end", "start", "end"]
    with (root/"saddles.csv").open() as stream:
        row, = csv.DictReader(stream)
        assert row["ts_eV"] == "-3.0" and row["directory"] == "reaction_002/verified/p"
    with pytest.raises(FileExistsError):
        Stub().run_pipeline(slab, root, tasks)


def test_movie_cartesian_mode(tmp_path):
    vib = NS(imaginary_indices=[0], frequencies_cm1=[-421.], numbers=[6,8],
             positions=np.array([[1.,1.,0.],[2.,1.,0.]]), cell=np.eye(3)*10,
             mode=lambda i: np.array([[0.,0.,0.],[.5,0.,0.]]))
    movie(vib, tmp_path, 8, .25)
    images = read(tmp_path/"movie.xyz", ":")
    assert len(images) == 8
    np.testing.assert_allclose([a.positions[1,0] for a in images],
                               2 + .25*np.sin(np.arange(8)*np.pi/4))
    assert all(a.positions[0,0] == 1. and a.info["frequency_cm1"] == -421. for a in images)


def test_transfer_species_both_signs(monkeypatch):
    from ase import Atoms
    from catpipe_engine._chem.lasptools import ALLSTR
    from catpipe_engine.verification import verify_dissociation

    spec = dict(type="transfer", A_is="CO", B_is="CO", A_fs="C", B_fs="CO2")
    rules = NS(reaction=spec, ids=[0,1,2,3], factor=.7, graph="unused")
    a = Atoms("CCOO", positions=[[1,1,1],[4,1,1],[2.1,1,1],[5.1,1,1]],cell=[12]*3,pbc=True)
    def endpoint(sign):
        return NS(sign=sign, structure=a, relaxation=NS(energy=-1., fmax=.01,
                  converged=True, positions=a.positions))
    c = NS(plus=endpoint(1), minus=endpoint(-1), status="mismatch", connected=False)
    labels = [["CO2"], ["CO", "CO"]]
    def recognize(archive, *args, **kwargs):
        archive.geometry_rejections = []
        return labels
    monkeypatch.setattr(ALLSTR, "recog", recognize)
    assert verify_dissociation(c, rules, 0.)["initial_sign"] == -1
    labels.reverse()
    assert verify_dissociation(c, rules, 0.)["initial_sign"] == 1
    labels[0] = ["CO"]
    assert not verify_dissociation(c, rules, 0.)["verified"]
