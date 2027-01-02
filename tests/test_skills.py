"""Meta-skill evidence, search and persistence. No inference or trusted proof is implied."""
import ast
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from agents.contracts import CONTRACT_IDS
from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source
from agents.records import digest
from agents.skill_library import Skill, SkillLibrary


LAYERS = dict(physics="step_physics", comm="step_comm", mission="step_mission",
              perceptor="filter_observation")
FIRST = "public-" + "a" * 64
SECOND = "public-" + "b" * 64


def rule(i=1):
    return f"def step_physics(state, action, cfg):\n    return state['x'] + {i}.0\n"


def record(lib, i=1, **updates):
    data = dict(layer="physics", code_template=rule(i), tags=["motion", "position"],
                origin_scenario=FIRST, valid_param_envelope={"n_nodes": [32, 32]},
                parent_lineage=[], z3_contracts=[CONTRACT_IDS[0]], passed=True, repair_rounds=0)
    return lib.record(**(data | updates))


def test_four_seeds_have_only_type_annotated_signatures():
    lib = SkillLibrary()
    assert len(lib) == 4
    for layer, fn in LAYERS.items():
        seed, = lib.retrieve(layer, "different query")
        assert seed.layer == layer and seed.is_seed and seed.usage_count == 0
        assert seed.pass_rate is None and seed.avg_repair_rounds is None and not seed.history
        assert seed.origin_scenario is None and not seed.valid_param_envelope
        assert seed.credibility_level == "unverified"
        assert seed.z3_cert_sha256 is None and seed.redteam_worst_err is None
        definition, = ast.parse(seed.code_template).body
        assert definition.name == fn
        assert tuple(a.arg for a in definition.args.args) == MODULE_SIGNATURES[fn]
        assert all(a.annotation for a in definition.args.args) and definition.returns
        placeholder, = definition.body
        assert isinstance(placeholder, ast.Expr) and placeholder.value.value is Ellipsis
        assert not validate_dsl_source(seed.code_template, strict=True).valid
        with pytest.raises(ValueError):
            record(lib, layer=layer, code_template=seed.code_template)


@pytest.mark.parametrize(("layer", "fn"), LAYERS.items())
def test_each_layer_accepts_its_own_function_only(layer, fn):
    lib = SkillLibrary()
    args = MODULE_SIGNATURES[fn]
    code = f"def {fn}({', '.join(args)}):\n    return {args[0]}['x']\n"
    item = record(lib, layer=layer, code_template=code)
    assert lib.retrieve(layer, "motion")[0] == item
    assert not item.is_seed and item.pass_rate == 1.
    assert item.z3_cert_sha256 is None and item.credibility_level == "unverified"


def test_cross_scenario_history_preserves_observed_points_and_provenance():
    lib = SkillLibrary()
    parent = lib.retrieve("physics", "motion")[0].skill_id
    a = record(lib, parent_lineage=[parent], repair_rounds=1)
    b = record(lib, origin_scenario=SECOND, valid_param_envelope={"n_nodes": [64, 64]},
               parent_lineage=["gen02_cand01"], passed=False, repair_rounds=3, tags=["path"])
    assert len(lib) == 5 and a.skill_id == b.skill_id
    assert a.usage_count == 1 and b.usage_count == 2
    assert b.pass_rate == .5 and b.avg_repair_rounds == 2
    assert b.origin_scenario == FIRST
    assert [r.origin_scenario for r in b.history] == [FIRST, SECOND]
    assert [r.valid_param_envelope["n_nodes"] for r in b.history] == [[32, 32], [64, 64]]
    assert b.valid_param_envelope == {"n_nodes": [32, 32]}
    assert set(b.tags) == {"motion", "position", "path"}
    assert set(b.parent_lineage) == {parent, "gen02_cand01"}
    assert b.credibility_level == "unverified" and b.z3_cert_sha256 is b.redteam_worst_err is None
    graph = lib.provenance_graph()
    activities = set(graph.successors(b.skill_id))
    assert len(activities) == 2
    assert {frozenset(graph.successors(node)) for node in activities} == {
        frozenset([FIRST, parent]), frozenset([SECOND, "gen02_cand01"])}
    # Mutation of caller-owned containers or a retrieved copy cannot change the evidence.
    b.history[0].valid_param_envelope["n_nodes"][0] = 99
    restored = lib.retrieve("physics", "motion")[0]
    assert restored.usage_count == 2 and restored.history[0].valid_param_envelope["n_nodes"] == [32, 32]


def test_retrieval_uses_layer_term_specificity_and_observed_quality_without_increment():
    lib = SkillLibrary()
    specific = record(lib, 1, tags=["position", "thermal"])
    costly = record(lib, 2, tags=["position", "thermal"], repair_rounds=3)
    for i in range(3, 7):
        record(lib, i, tags=["position", "velocity"])
    chinese = record(lib, 7, tags=["地形遮挡"])
    ranked = lib.retrieve("physics", "THERMAL position")
    assert len(ranked) == 3
    assert [s.skill_id for s in ranked[:2]] == [specific.skill_id, costly.skill_id]
    assert lib.retrieve("physics", "需要判断地形遮挡", k=1)[0].skill_id == chinese.skill_id
    assert lib.retrieve("physics", "thermal position") == ranked
    assert all(s.usage_count == 1 for s in ranked)
    assert len(lib.retrieve("comm", "thermal")) == 1
    assert lib.retrieve("comm", "thermal")[0].usage_count == 0


def test_layer_cap_evicts_low_quality_and_retains_seed():
    lib = SkillLibrary(max_per_layer=2)
    weak = record(lib, 1, passed=False)
    a = record(lib, 2)
    b = record(lib, 3)
    assert len(lib) == 6
    kept = lib.retrieve("physics", "motion", k=8)
    assert {s.skill_id for s in kept if not s.is_seed} == {a.skill_id, b.skill_id}
    assert any(s.is_seed for s in kept) and weak.skill_id not in lib.provenance_graph()
    assert len(lib.retrieve("mission", "motion")) == 1


@pytest.mark.parametrize("bad", [
    dict(layer="other"), dict(layer="comm"), dict(code_template=rule() + rule(2)),
    dict(code_template=rule() + "def step_mission(state_comm, prev_miss, cfg): return cfg"),
    dict(code_template="import os\n" + rule()), dict(code_template="import numpy as np\n" + rule()),
    dict(code_template=rule().replace("state['x']", "__import__('math')")),
    dict(tags=[""]), dict(tags="thermal"), dict(origin_scenario="B01"),
    dict(origin_scenario="public-abc"), dict(parent_lineage=[""]), dict(z3_contracts=["invalid"]),
    dict(passed=1), dict(repair_rounds=True), dict(repair_rounds=-1),
    dict(valid_param_envelope={}), dict(valid_param_envelope={"n_nodes": [64, 32]}),
    dict(valid_param_envelope={"n_nodes": [32.1, 64]}), dict(valid_param_envelope={"n_nodes": [32]}),
    dict(valid_param_envelope={"n_nodes": [True, 64]}),
    dict(valid_param_envelope={"n_nodes": [32, float("inf")]}),
    dict(valid_param_envelope={"bw_scale": [.15, 1.1]}),
    dict(valid_param_envelope={"dt_s": [0., 1.]}),
])
def test_invalid_record_is_rejected_without_writes(bad):
    lib = SkillLibrary()
    with pytest.raises(ValueError):
        record(lib, **bad)
    assert len(lib) == 4


def test_strict_model_rejects_unbacked_proofs_or_statistics():
    skill = record(SkillLibrary())
    for forged in [dict(pass_rate=0.), dict(usage_count=10), dict(unknown=True),
                   dict(z3_cert_sha256="a"*64), dict(credibility_level="L3"),
                   dict(redteam_worst_err=0.), dict(skill_id="forged"), dict(code_template=rule(2))]:
        with pytest.raises(ValidationError):
            Skill.model_validate(skill.model_dump() | forged)


def test_atomic_save_roundtrip_and_reload_validation(tmp_path, monkeypatch):
    path = tmp_path / "skills" / "library.json"
    lib = SkillLibrary(max_per_layer=3)
    record(lib)
    record(lib, origin_scenario=SECOND)
    lib.save(path)
    raw = path.read_bytes()
    restored = SkillLibrary.load(path)
    assert len(restored) == 5 and restored.max_per_layer == 3
    assert restored.retrieve("physics", "") == lib.retrieve("physics", "")
    restored.save(path)
    assert path.read_bytes() == raw
    def fail(*args):
        raise OSError("interrupted")
    with monkeypatch.context() as patch:
        patch.setattr("agents.skill_library.os.replace", fail)
        with pytest.raises(OSError):
            lib.save(path)
    assert path.read_bytes() == raw and list(path.parent.iterdir()) == [path]
    for mutation in ("invalid", "duplicate", "seed", "sha", "missing"):
        data = json.loads(raw)
        if mutation == "invalid":
            data["skills"][0]["code_template"] = "import os"
        elif mutation == "duplicate":
            data["skills"].append(data["skills"][-1])
        elif mutation == "seed":
            data["skills"] = [entry for entry in data["skills"] if entry["usage_count"]]
        elif mutation == "missing":
            del data["skills"][0]["credibility_level"]
        else:
            data["max_per_layer"] += 1
        if mutation not in ("sha", "missing"):
            data["sha256"] = digest({k: v for k, v in data.items() if k != "sha256"})
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            SkillLibrary.load(path)


def test_shared_library_concurrent_records_do_not_lose_updates():
    lib = SkillLibrary()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: record(lib, passed=bool(i % 2)), range(12)))
    skill = lib.retrieve("physics", "motion")[0]
    assert skill.usage_count == 12 and skill.pass_rate == .5


@pytest.mark.parametrize("value", [0, -2, True, 1.5])
def test_invalid_limits(value):
    with pytest.raises(ValueError):
        SkillLibrary(max_per_layer=value)
    with pytest.raises(ValueError):
        SkillLibrary().retrieve("physics", "motion", k=value)
