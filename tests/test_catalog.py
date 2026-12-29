import json
import sqlite3
from types import SimpleNamespace

import pytest

from catpipe_app.__main__ import main
from catpipe_tools import catalog as db


def seed(conn, source, model, energy):
    sig = dict(model=model, ads="a", graph="g", dispersion=None)
    summary = dict(surface=dict(checksum="s"))
    run = db.register(conn, source, sig, summary)
    row = dict(name="CO_mig", type="diffuse", state="verified")
    hits = [dict(key=str(i), ts_eV=e, verification=dict(verified=v), segment=seg)
            for i, (e, v, seg) in enumerate([(energy, True, None), (-10, False, None), (-11, True, 0)])]

    def load(path):
        i = int(path.split("/")[1])
        frame = f"Energy 1 {hits[i]['ts_eV']}\n!DATE\ncoords\n".encode()
        return b"!BIOSYM archive 2\nPBC=ON\n" + frame * (3 if path.startswith("verified") else 1)

    db.add_reaction(conn, run, row, [dict(priority=0)], hits, load)
    return sig, summary


def test_merge_and_export(tmp_path, capsys):
    path = tmp_path/"catalog.db"
    with db.database(path, write=True) as conn:
        seed(conn, "a", "1", -3)
        seed(conn, "b", "1", -5)
        seed(conn, "c", "2", -6)
        seed(conn, "a", "1", -4)
    with pytest.raises(ValueError):
        with db.database(path, write=True) as conn:
            seed(conn, "b", "1", -8)
            seed(conn, "c", "1", -7)
    with db.database(path) as conn:
        assert len(db.runs(conn)) == 3
        assert sorted(r["ts_eV"] for r in db.winners(conn)) == [-6, -5]
        assert db.winners(conn, "good", run=1)[0]["ts_eV"] == -10
        assert not db.winners(conn, "strict_verified")
        assert conn.execute("select count(*) from pairs").fetchone()[0] == 3
    out = tmp_path/"out"
    main(["db", "export", "--db", str(path), "-o", str(out)])
    assert json.loads(capsys.readouterr().out)["exported"] == 2
    assert len(list(out.rglob("IS_TS_FS.arc"))) == 2


def test_foreign_database(tmp_path):
    path = tmp_path/"another.db"
    conn = sqlite3.connect(path)
    conn.execute("create table data(key text)")
    conn.close()
    with pytest.raises(ValueError, match="supported"):
        db.sync(path, [])


def test_retry_filter(tmp_path):
    from catpipe_app.records import select
    args = SimpleNamespace(db=tmp_path/"catalog.db", state=None, reaction=None, reason=None)
    with db.database(args.db, write=True) as conn:
        signature, summary = seed(conn, "a", "1", -2)
    summary["jobs"] = [dict(name=name, state=state, complete=state != "failed") for name,state in
                       [("CO_mig","good"), ("O_mig","exhausted"), ("C_mig","blocked"), ("H_mig","failed")]]
    assert select(summary, signature, args) == ["O_mig", "H_mig"]
    with pytest.raises(ValueError, match="compatible"):
        select(summary, dict(signature, model="2"), args)


def test_retry_resume(tmp_path, monkeypatch):
    from catpipe_engine import campaign, campaign_state
    from catpipe_app import project
    from ase import Atoms
    from ase.io import write
    model = tmp_path/"model"
    model.write_bytes(b"test")
    engine = SimpleNamespace(model_path=model, batch_size=1, device="cpu")
    root = tmp_path/"first"
    plan = dict(with_D3=False, diffuse=[dict(is_name="CO", good_target=1)])
    slab = tmp_path/"slab.vasp"
    write(slab, Atoms("Fe", cell=[2,2,10], pbc=True))

    def surface(engine, source, folder, plan):
        folder.mkdir()
        (folder/"surface.vasp").write_bytes(source.read_bytes())
        return dict(energy=-1., fixed_indices=[])

    def prepare(engine, slab, folder, name, plan):
        folder.mkdir(parents=True)
        return None, dict(state="ready", energy=-5.)

    def save(folder, out):
        (folder/"pool.npz").write_bytes(b"test")
        return campaign_state.digest(folder/"pool.npz")

    def search(*args):
        raise RuntimeError("test failure")

    monkeypatch.setattr(campaign, "search", search)
    monkeypatch.setattr(campaign, "relax_surface", surface)
    monkeypatch.setattr(campaign, "prepare_one", prepare)
    monkeypatch.setattr(campaign_state, "save_pool", save)
    monkeypatch.setattr(campaign_state, "load_pool", lambda *a: None)
    campaign.run_network(engine, slab, root, plan)
    out = tmp_path/"second"
    main(["retry", str(root), "--model", str(model), "--max-pairs", "300",
          "--verified-target", "5", "-o", str(out)])
    p = project.load(out/"catpipe.toml")
    assert campaign.options(p.plan, p.tasks[0])["verified_target"] == 5
    assert not (p.output/"diffuse").exists()
    monkeypatch.setattr(campaign, "prepare_one", lambda *a: pytest.fail("cache unused"))
    result = campaign.run_network(engine, p.slab, p.output, p.plan, resume=True)
    assert result["jobs"][0]["error"] == "test failure"
    with db.database(p.output/"catpipe.db") as conn:
        assert db.runs(conn)[0]["parent"] == str(root)


def test_menu_archive_without_project(tmp_path, monkeypatch, capsys):
    path = tmp_path/"catpipe.db"
    with db.database(path, write=True) as conn:
        seed(conn, "a", "1", -3)
        seed(conn, "b", "1", -5)
    original = path.read_bytes()
    answers = iter(["20","2",str(path),"0","2","CO_mig",
                    "20","3",str(path),"1","2","",str(tmp_path/"export"),"00"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    main(["menu"])
    assert "-5.000000" in capsys.readouterr().out
    assert db.frames((tmp_path/"export/all_best_verified_ts.arc").read_bytes()) == [-3.]
    assert path.read_bytes() == original
