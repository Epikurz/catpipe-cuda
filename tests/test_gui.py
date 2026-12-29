import json
from zipfile import ZipFile

import pytest

from catpipe_app.gui import Campaign, arc, movie, read


def frame(e):
    return f" Energy 1 0.0 {e}\nC 1 2 3 CORE 1 C C 0 1\nend\nend\n"


def test_live_and_good(tmp_path):
    root = tmp_path / "dissociate" / "CO"
    path = root / "good" / "p"
    path.mkdir(parents=True)
    job = dict(type="dissociate", name="CO", state="good")
    (tmp_path / "summary.json").write_text(json.dumps(dict(jobs=[job])))
    campaign = Campaign(tmp_path)
    assert campaign.detail(0) == []
    index = path.parent / "index.json"
    index.write_text('[{"key":"p"}]')
    (path / "uncm.arc").write_text(frame(1)+frame(2))
    (path / "TSstr.arc").write_text(frame(3))
    hit, = campaign.detail(0)
    assert not hit["verified"] and hit["start"]["energy"] == 1
    verified = root / "verified" / "p"
    verified.mkdir(parents=True)
    (verified / "IS_TS_FS.arc").write_text(frame(-1)+frame(3)+frame(-2))
    index.write_text('[{"key":"p","verification":{"verified":true}}]')
    hit, = campaign.detail(0)
    assert hit["verified"] and hit["start"]["energy"] == -1
    assert movie("1\nmode\nC 2 3 4\n", hit["ts"]) == [[["C", 2, 3, 4]]]
    with pytest.raises(ValueError):
        movie("1\nmode\nO 2 3 4\n", hit["ts"])


def test_archive(tmp_path):
    csv = "frame,reaction,ts_eV,key,imaginary_cm1,path\n1,CO,3,p,-500,CO\n"
    (tmp_path / "best_verified_ts.csv").write_text(csv)
    (tmp_path / "all_best_verified_ts.arc").write_text(frame(3))
    hit, = Campaign(tmp_path).detail(0)
    assert hit["imaginary"] == -500 and "start" not in hit
    path = tmp_path / "result.zip"
    with ZipFile(path, "w") as z:
        z.writestr("best_verified_ts.csv", csv)
        z.writestr("all_best_verified_ts.arc", frame(3))
        z.writestr("CO/IS_TS_FS.arc", frame(1)+frame(3)+frame(2))
    assert Campaign(path).detail(0)[0]["end"]["energy"] == 2
    (tmp_path / "all_best_verified_ts.arc").write_text(frame(4))
    with pytest.raises(ValueError, match="energies"):
        Campaign(tmp_path)


def test_invalid(tmp_path):
    with pytest.raises(ValueError):
        read(tmp_path, "../other")
    with pytest.raises(ValueError):
        arc("Energy 1 0 5\n")


@pytest.mark.parametrize("extra", [{}, {"jobs": []}])
def test_adsorption_only_viewer(tmp_path, extra):
    # Both a prepare checkpoint and a completed pure adsorption search.
    d = tmp_path / "species" / "CO"
    d.mkdir(parents=True)
    (d / "best.arc").write_text(frame(-12))
    summary = dict(species={"CO": {"state": "ready"}, "H": {"state": "empty"}}, **extra)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    c = Campaign(tmp_path)
    assert [j["type"] for j in c.overview()["jobs"]] == ["adsorption", "adsorption"]
    assert c.detail(0)[0]["adsorption"]["energy"] == -12
    assert c.detail(1) == []
    summary["jobs"] = [dict(name="CO_to_C_O", type="dissociate", state="verified")]
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert [j["type"] for j in c.jobs()] == ["dissociate"]
