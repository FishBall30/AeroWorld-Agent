"""Phase 2 archive tests using small synthetic modules and supplied measurements."""
from itertools import product
import json
import math
import os
import random

import pytest
from pydantic import ValidationError

from agents.dsl_spec import MODULE_SIGNATURES
from agents.map_elites import Elite, MapElites
from agents.records import digest


def modules():
    return {name: f"def {name}({', '.join(args)}):\n    return {args[0]}\n"
            for name, args in MODULE_SIGNATURES.items()}


def candidate(name, **changes):
    return dict(candidate_id=name, parent_ids=[], modules=modules(), nrmse=.01,
                latency_ms=.05, compression=.1, fitness=.5) | changes


def test_all_80_bins_and_inclusive_lower_edges():
    archive = MapElites()
    for i, j, k in product(range(5), range(4), range(4)):
        entry = candidate(f"cell-{i}{j}{k}", nrmse=(0., .05, .1, .2, .5)[i],
                          latency_ms=(.01, .1, 1., 10.)[j], compression=(0., .25, .5, .75)[k])
        assert Elite(**entry).cell == (i, j, k)
        assert archive.offer(**entry)
    assert len(archive) == 80
    assert all(e.phase == "phase2_development" for e in archive.elites)
    top = Elite(**candidate("top", nrmse=80., latency_ms=500., compression=1.))
    assert top.cell == (4, 3, 3)
    before = Elite(**candidate("before", nrmse=math.nextafter(.05, 0.),
                               latency_ms=math.nextafter(.1, 0.), compression=math.nextafter(.25, 0.)))
    assert before.cell == (0, 0, 0)


def test_losing_and_superseded_parents_remain_in_lineage():
    archive = MapElites()
    assert archive.offer(**candidate("A"))
    assert not archive.offer(**candidate("B", fitness=-2., parent_ids=["A"]))
    assert not archive.offer(**candidate("C", parent_ids=["B"]))
    assert archive.offer(**candidate("D", fitness=.51, parent_ids=["B", "A"]))
    assert archive.offer(**candidate("E", nrmse=1., fitness=-2., parent_ids=["A"]))
    assert [e.candidate_id for e in archive.lineage] == list("ABCDE")
    assert [archive.was_admitted(k) for k in "ABCDE"] == [True, False, False, True, True]
    assert [e.candidate_id for e in archive.elites] == ["D", "E"]
    assert archive.lineage[3].parent_ids == ["B", "A"]
    for name, parents in [("A", []), ("F", ["F"]), ("F", ["unseen"]), ("F", ["A", "A"]),
                          ("F", ["A", "B", "C"])]:
        with pytest.raises(ValueError):
            archive.offer(**candidate(name, parent_ids=parents))
    assert len(archive.lineage) == 5 and len(archive) == 2


@pytest.mark.parametrize("field,value", [
    ("candidate_id", ""), ("candidate_id", "two words"), ("candidate_id", "é"),
    ("parent_ids", "A"), ("parent_ids", ("A",)), ("parent_ids", ["bad.id"]),
    ("nrmse", -.01), ("nrmse", math.inf), ("nrmse", True), ("latency_ms", 0.),
    ("latency_ms", "1"), ("latency_ms", -1.), ("compression", -.1), ("compression", 1.1),
    ("compression", math.nan), ("fitness", float("-inf")), ("fitness", False),
    ("modules", {}), ("modules", modules() | {"extra": "text"}),
    ("modules", modules() | {"step_comm": modules()["step_mission"]}),
    ("modules", modules() | {"step_comm": modules()["step_comm"] + modules()["step_mission"]}),
    ("modules", modules() | {"step_physics": "def step_physics(state, action, cfg): return state * action"}),
])
def test_bad_measurements_ids_and_rule_sets_do_not_enter_archive(field, value):
    archive = MapElites()
    with pytest.raises(ValidationError):
        archive.offer(**(candidate("good") | {field: value}))
    assert len(archive) == 0 and not archive.lineage


def test_sampling_without_replacement_and_snapshot_isolation():
    archive = MapElites()
    assert archive.sample(3, seed=42) == []
    source = candidate("base")
    archive.offer(**source)
    source["modules"].clear()
    source["parent_ids"].append("not-a-parent")
    archive.offer(**candidate("other", nrmse=.05, parent_ids=["base"]))
    archive.offer(**candidate("lost", fitness=.2))
    before = random.getstate()
    sample = archive.sample(10, seed=2026)
    assert sample == archive.sample(2, seed=2026)
    assert random.getstate() == before
    assert {e.candidate_id for e in sample} == {"base", "other"}
    assert archive.sample(0, seed=0) == []
    for exposed in (sample[0], archive.lineage[0], archive.elites[1]):
        exposed.modules.clear()
        exposed.parent_ids.clear()
    assert archive.elites[0].modules == archive.elites[1].modules == modules()
    assert [e.parent_ids for e in archive.elites] == [[], ["base"]]
    for k, seed in ((-1, 0), (True, 42), (1, -1), (1, False), (.5, 0)):
        with pytest.raises(ValueError):
            archive.sample(k, seed)


def test_atomic_roundtrip_restores_sampling_and_rejected_ancestors(tmp_path):
    target = tmp_path / "subdir" / "archive.json"
    archive = MapElites()
    archive.save(target)
    assert len(MapElites.load(target)) == 0
    for i, score in enumerate([.5, .4, .7, .7]):
        archive.offer(**candidate(f"g-{i}", parent_ids=[f"g-{i-1}"] if i else [], fitness=score))
    archive.offer(**candidate("second", compression=.5))
    archive.save(target)
    saved = target.read_bytes()
    replay = MapElites.load(target)
    assert replay.lineage == archive.lineage and replay.elites == archive.elites
    assert replay.sample(2, 1024) == archive.sample(2, 1024)
    assert all(tuple(e.modules) == tuple(MODULE_SIGNATURES) for e in replay.lineage)
    assert not replay.was_admitted("g-1")
    replay.save(target)
    assert target.read_bytes() == saved
    assert replay.offer(**candidate("new", fitness=1., parent_ids=["g-1", "second"]))
    assert len(replay.lineage) == len(archive.lineage) + 1


def test_failed_replace_preserves_prior_snapshot(tmp_path, monkeypatch):
    target = tmp_path / "archive.json"
    archive = MapElites()
    archive.save(target)
    original = target.read_bytes()
    archive.offer(**candidate("new"))

    def fail(*args):
        raise OSError("simulated failure")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="simulated"):
        archive.save(target)
    assert target.read_bytes() == original and list(tmp_path.iterdir()) == [target]


def test_load_rejects_corrupt_digest_or_duplicate_json_field(tmp_path):
    target = tmp_path / "archive.json"
    archive = MapElites()
    archive.offer(**candidate("base"))
    archive.save(target)
    data = target.read_text(encoding="utf-8")
    assert '"base"' in data
    missing = json.loads(data)
    missing["history"][0]["candidate"].pop("phase")
    duplicate = '{"version":"map-elites-phase2-v1",' + data[1:]
    for bad in (data.replace('"base"', '"changed"'), duplicate, data[:60], json.dumps(missing)):
        target.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            MapElites.load(target)


@pytest.mark.parametrize("failure", ["missing", "wrong-selection", "wrong-status", "metadata", "thresholds"])
def test_replay_rechecks_invariants_even_with_matching_digest(tmp_path, failure):
    path = tmp_path / "archive.json"
    archive = MapElites()
    archive.offer(**candidate("base"))
    archive.offer(**candidate("child", parent_ids=["base"], fitness=.4))
    archive.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("sha256")
    if failure == "missing":
        data["history"].pop(0)
    elif failure == "wrong-selection":
        data["elite_ids"] = ["child"]
    elif failure == "wrong-status":
        data["history"][1]["admitted"] = True
    elif failure == "thresholds":
        data["bounds"]["latency_ms"][0] = .2
    else:
        data["history"][0]["candidate"]["phase"] = "verified"
    data["sha256"] = digest(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        MapElites.load(path)
