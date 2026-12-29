import json

import numpy as np
import pytest

from catpipe_app import workbench as wb
from catpipe_app.gui import arc, elements
from catpipe_app.__main__ import commands


def test_skew_cell():
    f, = arc("Energy 1 0 -1\nPBC 3 4 12 90 90 60\nFe 0 0 1 CORE 1")
    assert np.allclose(f["cell"][1], [2, 2*np.sqrt(3), 0])
    assert elements()["Fe"] == ["#e06633", 1.32]


def synthetic_input(tmp_path):
    from ase.build import bcc100
    from ase.io import write
    path = tmp_path / "input.vasp"
    write(path, bcc100("Fe", (2, 2, 4), vacuum=8, periodic=True))
    return str(path)


def inputs(tmp_path):
    return dict(template="co", preset="standard", model="", slab=synthetic_input(tmp_path), action="save",
                lines="CO = C + O\nCO + CO = CO2 + C",
                settings={"surface.fix_bottom_fraction": "0.25", "search.max_pairs": "300",
                          "search.verified_target": "5", "calculator.batch_size": "auto"},
                out=str(tmp_path/"full"))


def test_supplement(tmp_path):
    args = inputs(tmp_path)
    result = wb.edit(args)
    assert "跳过重复 1" in result["text"]
    assert "300 对  Verified 5" in result["text"]
    config = result["config"]
    d = wb.describe(wb.draft(dict(config=config)))
    assert d["reactions"] == 2
    assert d["data"]["calculator"]["batch_size"] == "auto"
    with pytest.raises(FileExistsError):
        wb.edit(args)
    args.update(config=config, lines="diff CO", only=True, out=str(tmp_path/"new"))
    new = wb.edit(args)["config"]
    assert wb.describe(wb.draft(dict(config=new)))["reactions"] == 1
    assert wb.describe(wb.draft(dict(config=config)))["reactions"] == 2


def test_controls(tmp_path):
    r = inputs(tmp_path)
    r["settings"]["search.good_target"] = "2"
    with pytest.raises(ValueError):
        wb.edit(r)
    r["settings"]["search.verified_target"] = ""
    config = wb.edit(r)["config"]
    for mode in ("run", "resume", "single", "stage", "analyze"):
        req = dict(config=config, action=mode, stage="filter")
        with pytest.raises(ValueError):
            wb.arguments(req)
        args = commands().parse_args(wb.arguments(dict(req, confirm=True)))
        assert args.command == {"stage": "run", "single": "check"}.get(mode, mode)
    assert "--no-model" in wb.arguments(dict(action="check", config=config))
    with pytest.raises(ValueError):
        wb.arguments(dict(action="shell"))


def test_parallel(tmp_path):
    config = wb.edit(inputs(tmp_path))["config"]
    out = tmp_path/"parallel"
    wb.offline(dict(config=config, action="parallel", devices="0,1", out=str(out)))
    for j in json.loads((out/"shards.json").read_text())["jobs"]:
        run = out/j["folder"]/"run"
        run.mkdir()
        (run/"summary.json").write_text("{}")
    assert len(wb.roots(str(out))) == 2
    with pytest.raises(ValueError):
        wb.roots(str(out)+"\n"+str(out))


def test_empty_or_existing_path(tmp_path):
    for name in ("", str(tmp_path)):
        with pytest.raises((FileExistsError, ValueError)):
            wb.fresh(name)


def test_fixed_preview_and_config_drift(tmp_path):
    args = inputs(tmp_path)
    preview = wb.edit(dict(args, action="slab"))
    assert sum(preview["fixed"]) == 4
    assert preview["active"] == 12
    assert not (tmp_path/"full").exists()
    config = wb.edit(args)["config"]
    snapshot = wb.describe(wb.draft(dict(config=config)))
    req = dict(config=config, action="stage", stage="prepare", confirm=True,
               revision=snapshot["revision"])
    assert wb.arguments(req)[0] == "run"
    folder = tmp_path/"full"
    (folder/"run").mkdir()
    (folder/"run"/"signature.json").write_text("{}")
    assert wb.arguments(req)[0] == "resume"
    (folder/"reactions.json").write_text("{}")
    with pytest.raises(ValueError, match="外部修改"):
        wb.arguments(req)
    with pytest.raises(ValueError, match="已变更"):
        wb.edit(dict(args, config=config, action="preview", snapshot=snapshot))


def test_interrupt_is_scoped_to_current_network():
    from unittest.mock import Mock
    import signal
    jobs = wb.Jobs()
    proc = jobs.proc = Mock(pid=27)
    proc.poll.return_value = None
    jobs.action = "check"
    for req in (dict(pid=27, confirm=True), dict(pid=27), dict(pid=28, confirm=True)):
        with pytest.raises(ValueError):
            jobs.interrupt(req)
        jobs.action = "stage"
    proc.send_signal.assert_not_called()
    jobs.interrupt(dict(pid=27, confirm=True))
    proc.send_signal.assert_called_once_with(signal.SIGINT)
    proc.poll.return_value = 0
    with pytest.raises(ValueError):
        jobs.interrupt(dict(pid=27, confirm=True))


@pytest.mark.parametrize("quality", ["good", "verified", "strict_verified"])
def test_export_quality(tmp_path, quality):
    from catpipe_app.gui import Campaign
    (tmp_path/f"best_{quality}_ts.csv").write_text(
        f"frame,reaction,ts_eV,key,imaginary_cm1,quality\n1,CO,3,p,-500,{quality}\n")
    (tmp_path/f"all_best_{quality}_ts.arc").write_text(
        "Energy 1 0.0 3\nC 1 2 3 CORE 1 C C 0 1\nend\nend\n")
    campaign = Campaign(tmp_path)
    assert campaign.overview()["level"] == quality
    assert campaign.detail(0)[0]["verified"] == (quality != "good")


@pytest.mark.parametrize("inherited,override,expected", [
    (False,"",False), (False,"d3",True), (True,"none",False), (True,"",True)])
def test_d3_inheritance(tmp_path,inherited,override,expected):
    net=tmp_path/"plan.json"
    net.write_text(json.dumps(dict(with_D3=inherited,adsorption=["CO"])))
    args=dict(template="json",json=str(net),model="",slab=synthetic_input(tmp_path),settings={"calculator.dispersion":override},
              action="save",out=str(tmp_path/"case"))
    out=wb.edit(args)
    saved=wb.draft(out)
    d=wb.describe(saved)
    assert d["inherited_d3"] is inherited and d["d3"] is expected
    assert wb.project.load(saved.source,require_model=False).plan["with_D3"] is expected
