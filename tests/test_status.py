import json
from types import SimpleNamespace

import pytest

from catpipe_app import status
from catpipe_app.__main__ import main


def campaign(root, states=()):
    jobs = [dict(name=str(i), type="dissociate", state=state,
                 complete=state == "verified", attempts=5, seconds=40)
            for i, state in enumerate(states)]
    tasks = [dict(name=x["name"], type=x["type"], raw={}) for x in jobs]
    (root / "tasks.json").write_text(json.dumps(dict(tasks=tasks, species=["CO"])))
    (root / "summary.json").write_text(json.dumps(dict(jobs=jobs, stage="search")))
    (root / "plan.json").write_text(json.dumps(dict(max_pairs=120, verified_target=3)))
    return root / "pipeline.jsonl"


def append(log, kind, **fields):
    with log.open("a") as stream:
        print(json.dumps(dict(event=kind, **fields)), file=stream)


def batch(log, name, seconds):
    append(log, "reaction", name=name, elapsed_s=0)
    append(log, "final", reaction=name, pairs=20)
    for i in range(5):
        append(log, "pair_start", reaction=name, priority=i, elapsed_s=2)
    for i in range(5):
        append(log, "pair_end", reaction=name, priority=i,
               status="screen_rejected", elapsed_s=seconds+2)


def test_parallel_and_eta(tmp_path):
    log = campaign(tmp_path, ["verified"] * 3 + ["running", "accepted", "blocked", "filtered"])
    append(log, "start", stage="search")
    for n in ("0", "1", "2"):
        batch(log, n, 5)
        append(log, "reaction_end", name=n, type="dissociate", state="verified",
               peak_reserved_MiB=4000, retained_MiB=777)
    batch(log, "3", 15)
    append(log, "saddle", reaction="3", verified_groups=1, good_groups=2, elapsed_s=17)
    append(log, "retry", reaction="3", elapsed_s=17)
    append(log, "pair_start", reaction="3", priority=5, elapsed_s=17)
    r = status.report(tmp_path)
    c = r["current"]
    assert (r["eta_s"], r["completed"], r["memory"]["retained_MiB"]) == (63, 5, 777)
    assert c["limit"] == 20 and c["target"] == 3 and c["verified_groups"] == 1
    assert c["inflight"] == [5] and c["pairs"] == 5 and c["retries"] == 1
    assert c["seconds_per_pair"] == 3 and c["slowdown"]["factor"] == 3
    assert r["session_outcomes"] == {"screen_rejected": 20}
    assert "3.0x" in status.render(r)
    append(log, "reaction_end", name="3", type="dissociate", state="good")
    assert status.report(tmp_path)["slow_reactions"][0]["name"] == "3"
    append(log, "start", stage="search", resume=True)
    info = status.report(tmp_path)
    assert not info["slow_reactions"] and info["previous_slow_reactions"][0]["name"] == "3"
    assert not info["session_outcomes"] and not info["memory"]


def test_follow_partial_resume_and_rotation(tmp_path):
    log = campaign(tmp_path, ["running"])
    events = status.Events()
    append(log, "start", stage="search")
    append(log, "reaction", name="0", elapsed_s=3)
    with log.open("a") as f:
        f.write('{"event":"pair_start", "reaction":"0",')
    def read():
        return status.report(tmp_path, events=events)
    assert read()["current"]["inflight"] == []
    with log.open("a") as f:
        f.write('"priority":4,"elapsed_s":5}\ninvalid\n')
    assert read()["current"]["inflight"] == [4]
    assert len(read()["alerts"]) == 1
    append(log, "end", elapsed_s=10)
    assert read()["ended"]
    append(log, "start", resume=True, stage="filter")
    info = read()
    assert not info["ended"] and not info["current"] and not info["alerts"]
    assert info["stage"] == "filter" and info["states"] == {}
    log.write_text('{"event":"surface_error","error":"oops"}\n')
    assert read()["errors"] == 1 and read()["issues"][0]["name"] == "surface"


def test_stale_no_eta(tmp_path):
    log = campaign(tmp_path, ["verified"] * 3 + ["accepted"])
    append(log, "reaction_end", time="2001-01-01T00:00:00+00:00")
    info = status.report(tmp_path)
    assert info["alerts"] and info["eta_s"] is None
    assert status.estimate([dict(state="accepted", type="transfer")], None) is None


def test_issues():
    rows = status.issues(dict(species={"OH": {"state": "empty"}}, jobs=[
        dict(name="a", state="failed", error="CUDA out of memory"),
        dict(name="b", state="good", stop_reason="budget"),
        dict(name="c", state="blocked", reason="missing_species_energy", missing=["OH"]),
        dict(name="d", state="exhausted", stop_reason="queue_exhausted"),
        dict(name="e", state="filtered"), dict(name="f", state="running")]), status.Events())
    assert [x["category"] for x in rows] == ["species_empty", "out_of_memory", "good_only",
                                            "missing_species_energy", "queue_exhausted", "energy_filtered"]
    assert "OH" in rows[3]["reason"]


def test_gpu_query(monkeypatch, tmp_path):
    campaign(tmp_path)
    monkeypatch.setattr(status.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="0, GPU, 7800, 8000, 93\n1, GPU, N/A, 8000, N/A\n"))
    info = status.report(tmp_path, gpu=True)
    assert len(info["alerts"]) == 1 and "7800/8000" in status.render(info)
    assert info["host_gpu"]["devices"][1]["used_MiB"] is None
    def missing(*args, **kwargs):
        raise FileNotFoundError("missing")
    monkeypatch.setattr(status.subprocess, "run", missing)
    assert "GPU query unavailable" in status.render(status.report(tmp_path, gpu=True))


def test_watch(tmp_path, monkeypatch, capsys):
    log = campaign(tmp_path)
    append(log, "start", stage="prepare")
    monkeypatch.setattr(status.time, "sleep", lambda delay: append(log, "end", elapsed_s=2))
    args = ["status", "--output", str(tmp_path), "--json", "--watch"]
    main(args)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["ended"] for r in rows] == [False, True]
    for invalid in ("0", "-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            main([*args, invalid])
