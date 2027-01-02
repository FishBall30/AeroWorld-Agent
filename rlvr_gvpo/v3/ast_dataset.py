"""Single-function AeroRule repairs on independent 20-slot civil survey fixtures.

The four candidates in each offline group are complete textual patches from a
mutation grammar. No candidate list, score or target is given to the generator.
Open-ended validation uses the same parser, solver and isolated rollout.
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
from random import Random

from agents.ast_patcher import replace_function
from agents.audit_schema import AuditDomain
from agents.dsl_spec import validate_dsl_source
from agents.records import ROOT, digest
from agents.z3_verifier import verify
from rlvr_gvpo import model_store
from rlvr_gvpo.dataset_gen import split_fields
from rlvr_gvpo.fixture import make_config
from rlvr_gvpo.panel import panel, select
from rlvr_gvpo.rollout_worker import measure
from rlvr_gvpo.v3.lex_reward import reward

OUT = ROOT / "results/training"
NAMES = ("step_physics", "step_mission", "filter_observation", "step_comm")


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    scale = "3b"
    path = (model_store.HOME / model_store.MODEL[scale].split("/")[-1]
            / model_store.REVISION[scale] / "tokenizer.json")
    model_store._verify(path, model_store.SIZES[scale][path.name], model_store.SHA256[scale][path.name])
    return Tokenizer.from_file(str(path))


def count(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def wire(name, code):
    return json.dumps({name: code}, separators=(",", ":"))


@dataclass(frozen=True)
class Task:
    index: int
    name: str
    violation: str
    eta: float
    severity: float
    line: int
    parent: dict[str, str]
    prompt: str
    reference: str
    candidates: tuple[str, ...]

    @property
    def split(self):
        return "train" if self.index < 360 else "validation"


def _templates(held, eta):
    # Keep MHz factors literal for the QF_LRA lifter. Include the nominal
    # MHz and the exact 15/25/35% stress levels used by the frozen panel.
    band = "0."
    for bw in sorted({9, 15, 21, round(60*eta)}):
        band = f"np.where(cfg['bw_mhz'] == {bw}, {bw} * eff, {band})"
    physics = """def step_physics(state, action, cfg):
    base = np.clip(state['z'] + action['dz'], 150., 6500.)
    height = np.maximum(base, cfg['terrain'] + 30.)
    motion = np.where(state['alive'], state['velocity'], 0.)
    return {'z': height, 'energy': state['energy'], 'velocity': motion}
"""
    mission = """def step_mission(state_comm, prev_miss, cfg):
    delivered_rate = state_comm['r']
    required_rate = cfg['threshold']
    ok = delivered_rate >= required_rate
    delta = np.where(ok, 0.25, 0.)
    candidate = prev_miss['p'] + delta
    return np.minimum(1., candidate)
"""
    obs = """def filter_observation(global_state, node_id, vis_mask, cfg):
    allowed = vis_mask & (global_state['aoi'] <= 12.)
    rate = np.where(allowed, global_state['r'], 0.)
    progress = np.where(allowed, global_state['p'], 0.)
    return {'r': rate, 'p': progress}
"""
    comm = f"""def step_comm(state_phys, prev_comm, action, cfg):
    eff = np.minimum(cfg['mcs'], log2_env(action['gamma']))
    active = action['los'] & (action['gamma'] >= cfg['min_gamma'])
    scaled = {band}
    cap = np.where(active, scaled, 0.)
    rate = np.minimum(0.05 * cap, action['d'])
    backlog = prev_comm['queue'] + action['d'] - rate
    queue = np.clip(backlog, 0., 20.)
    return {{'r': rate, 'capacity': cap, 'queue': queue, 'slice_w': action['slice_w']}}
"""
    if held:
        physics = physics.replace("base = np.clip(state['z'] + action['dz'], 150., 6500.)",
                                  "base = np.minimum(6500., np.maximum(150., action['dz'] + state['z']))")
        physics = physics.replace("    return", "    retained = state['energy']\n    return").replace(
            "'energy': state['energy']", "'energy': retained")
        mission = mission.replace("candidate = prev_miss['p'] + delta",
                                  "candidate = np.clip(delta + prev_miss['p'], 0., 1.)").replace(
            "np.minimum(1., candidate)", "candidate")
        obs = obs.replace("vis_mask & (global_state['aoi'] <= 12.)",
                          "np.where(vis_mask, global_state['aoi'] <= 12., False)")
        comm = comm.replace("active = action['los'] & (action['gamma'] >= cfg['min_gamma'])",
                            "active = action['gamma'] >= cfg['min_gamma']").replace(
            "np.where(active, scaled, 0.)", "np.where(action['los'] & active, scaled, 0.)")
    return dict(zip(NAMES, (physics, mission, obs, comm), strict=True))


def _mutations(held, x):
    # Distinct contract failures and expression shapes, including separate
    # private rate and progress channels in the C4 self-composition.
    if held:
        return (
            ("energy_gain", "Leave energy unchanged for this zero-draw slot.",
             "retained = state['energy']", f"retained = state['energy'] + {x}"),
            ("progress_underflow", "Return the clipped candidate unchanged. Never decay progress.",
             "return candidate", f"return candidate - {x}"),
            ("private_progress", "Publish progress iff allowed, zero elsewhere. No private fallback.",
             "np.where(allowed, global_state['p'], 0.)",
             f"np.where(allowed, global_state['p'], {x} * global_state['p'])"),
            ("blocked_capacity", "Capacity is scaled only when action['los'] and active are both true, else zero.",
             "np.where(action['los'] & active, scaled, 0.)",
             f"np.where(active, scaled, {x})"),
        )
    return (
        ("clearance", "Keep base height with at least 30 m terrain clearance.",
         "np.maximum(base, cfg['terrain'] + 30.)", f"np.maximum(base, cfg['terrain'] + {x})",
         "np.minimum(base, cfg['terrain'] + 30.)", "np.maximum(cfg['terrain'] + 30., base)"),
        ("progress_overflow", "Increment on sufficient service. Saturate at one.",
         "np.minimum(1., candidate)", f"np.minimum(1. + {x}, candidate)", "candidate",
         "np.clip(candidate, 0., 1.)"),
        ("private_rate", "Show current rate iff allowed and zero elsewhere.",
         "np.where(allowed, global_state['r'], 0.)", f"global_state['r'] * {x}",
         "np.where(allowed, 0., global_state['r'])", "np.where(allowed, global_state['r'], 0)"),
        ("unbounded_queue", "Store the backlog clipped to the closed interval [0, 20] Mb.",
         "np.clip(backlog, 0., 20.)", f"np.clip(backlog, 0., 20. + {x})", "backlog",
         "np.minimum(20., np.maximum(0., backlog))"),
    )


def _task(index):
    held = index >= 360
    family = index % 4
    name = NAMES[family]
    eta = ((.20 if family == 3 else .35) if held else (.15, .25)[index//4 % 2] if family == 3 else .6)
    config = make_config(index, eta)
    x = round(.71 + (index - 360)//4 * .01 if held else .01 + index//4 * .005, 3)
    templates = _templates(held, eta)
    violation, goal, fix, error, *other = _mutations(held, x)[family]
    good = templates[name]
    if good.count(fix) != 1:
        raise ValueError("Mutation site must be unique")
    broken = good.replace(fix, error)
    line = next(i for i, text in enumerate(broken.splitlines(), 1) if error in text)
    public = (f"{config['n_nodes']} nodes, {config['n_flows']} flows, "
              f"receiver loss {config['links']['Sens']['sys_loss_db']:.4f} dB, bandwidth {eta:.2f}.")
    prompt = (f"Repair AeroRule-DSL for a civil survey. {public} Fix line {line} only. {goal}\n"
              f"Return only a JSON object with one key \"{name}\" and the complete repaired Python "
              "function as its escaped string value. Preserve the signature, output and all other lines. "
              "Use single assignments and the existing DSL operators. No imports or markdown.\n" + broken)
    samples = [wire(name, good.replace(fix, expr)) for expr in (fix, error, *other)] if not held else []
    Random(42000+index).shuffle(samples)
    return Task(index, name, violation, eta, x, line, templates | {name: broken},
                prompt, wire(name, good), tuple(samples))


def structure(source):
    """Erase identifiers, field names and literal values before comparing trees."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            node.value = None
        if isinstance(node, ast.Name):
            node.id = "_"
        if isinstance(node, ast.arg):
            node.arg = "_"
        if isinstance(node, ast.FunctionDef):
            node.name = "_"
    return ast.dump(tree)


def check_split(tasks):
    if [t.index for t in tasks] != list(range(400)) or len({t.prompt for t in tasks}) != 400:
        raise ValueError("Expected 360+40 unique tasks")
    a, b = tasks[:360], tasks[360:]
    for field in ("violation", "eta"):
        if {getattr(t, field) for t in a} & {getattr(t, field) for t in b}:
            raise ValueError("Overlapping " + field)
    if max(t.severity for t in a) >= min(t.severity for t in b):
        raise ValueError("Overlapping mutation parameter intervals")

    def parameters(t):
        cfg = make_config(t.index, t.eta)
        return (cfg["n_nodes"], cfg["n_flows"], cfg["stages_per_subnet"],
                cfg["links"]["Sens"]["sys_loss_db"])

    training = list(zip(*map(parameters, a), strict=True))
    validation = list(zip(*map(parameters, b), strict=True))
    if any(max(x) >= min(y) for x, y in zip(training, validation, strict=True)):
        raise ValueError("Overlapping fixture parameter intervals")

    def shapes(split):
        result = set()
        for t in split:
            result.add(structure(t.parent[t.name]))
            for raw in (t.reference, *t.candidates):
                src = json.loads(raw)[t.name]
                if not validate_dsl_source(src, strict=True).valid or not (
                        64 <= count(raw) <= 256 and 64 <= count(src) <= 256):
                    raise ValueError(f"Invalid AST patch {t.index}: {count(raw)}/{count(src)} tokens")
                result.add(structure(src))
        return result
    if shapes(a) & shapes(b):
        raise ValueError("Overlapping AST structures")


def build():
    tasks = tuple(map(_task, range(400)))
    check_split(tasks)
    return tasks


def _object(items):
    if len(items) != len(dict(items)):
        raise ValueError("Duplicate JSON field")
    return dict(items)


def parse(task, raw):
    obj = json.loads(raw, object_pairs_hook=_object)
    if (type(obj) is not dict or set(obj) != {task.name}
            or type(obj[task.name]) is not str or not obj[task.name].strip()):
        raise ValueError("Expected exactly one function string")
    return obj[task.name]


def splice(task, source):
    new = replace_function(task.parent[task.name], task.name, source)
    return task.parent | {task.name: new}


@lru_cache(maxsize=2048)
def _proof(sources, eta):
    return verify(dict(sources), domain=AuditDomain(eta=eta))


def audits(program, eta):
    return tuple(_proof(tuple(sorted(p.items())), eta) for p in split_fields(program))


@lru_cache(maxsize=40)
def _inputs(index, eta):
    return panel(index, eta)


def _record(t, raw, proofs=(), metrics=None, *, json_valid=True, legal=True, status=None):
    def good(code):
        return all(p.checks[code].status == "proved" for p in proofs)
    inv = sum(good(k) for k in ("C1", "C2", "C3", "mission")) / 4 if proofs else 0.
    private = bool(proofs) and good("C4")
    certified = bool(proofs) and all(p.passed for p in proofs)
    execution = metrics is not None
    err = worst = None
    hidden = visible = None
    if execution:
        err = metrics["nrmse"][0]
        selected = select(metrics["max_rel_err"], metrics["nrmse"])
        worst = max(metrics["max_rel_err"][i] for i in selected)
        hidden, visible = metrics["hidden_nonzero"][0], metrics["visible_mismatch"][0]
    cti = next((p.minimal_cti.model_dump(mode="json") for p in proofs if p.minimal_cti), None)
    tokens = count(raw)
    return dict(index=t.index, raw=raw, tokens=tokens, legal=legal, json_valid=json_valid,
                proof=certified, execution=execution, status=status or [p.status for p in proofs],
                passed=certified and execution and not hidden and not visible and err <= .10,
                cti=cti, audits=[p.source_sha256 for p in proofs], nrmse20=err,
                worst=worst, hidden=hidden, visible_mismatch=visible,
                reward=reward(legal, inv, private, err, worst, min(1., tokens/256.)))


def evaluate(t: Task, raw: str):
    """Evaluate one untrusted completion. Never execute model text in-process."""
    try:
        src = parse(t, raw)
    except (TypeError, ValueError, RecursionError):
        return _record(t, raw, legal=False, json_valid=False, status="json")
    try:
        program = splice(t, src)
        pair = audits(program, t.eta)
    except (ValueError, KeyError, RecursionError, SyntaxError, AttributeError, TypeError):
        return _record(t, raw, legal=False, status="dsl_or_interface")
    try:
        # The isolated historical worker requires exactly eight entries.
        # Slots 1..7 are duplicates, never counted as independent candidates.
        metrics = measure(_inputs(t.index, t.eta), [program]*8)[0]
    except (RuntimeError, TimeoutError, ValueError, ArithmeticError) as exc:
        return _record(t, raw, pair, status="execution_" + type(exc).__name__)
    return _record(t, raw, pair, metrics)


def _label(t):
    programs = [splice(t, parse(t, raw)) for raw in t.candidates]
    pairs = [audits(p, t.eta) for p in programs]
    if any(a.status not in ("proved", "violated") for pair in pairs for a in pair):
        raise RuntimeError((t.index, [[p.status for p in pair] for pair in pairs]))
    panel_rows = _inputs(t.index, t.eta)
    metrics = measure(panel_rows, programs * 2)[:4]
    candidates = [_record(t, raw, pair, m)
                  for raw, pair, m in zip(t.candidates, pairs, metrics, strict=True)]
    if not (any(c["proof"] for c in candidates) and
            any(c["cti"] and c["cti"]["faulty_function"] == t.name for c in candidates)):
        raise RuntimeError("Training group lacks formal evidence")
    return dict(index=t.index, prompt=t.prompt, line=t.line, name=t.name, violation=t.violation,
                panel=digest([[asdict(s) for s in row.slots] for row in panel_rows]),
                candidates=candidates,
                evidence={a.source_sha256: a.model_dump(mode="json") for pair in pairs for a in pair})


def save(path: Path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for i, row in enumerate(rows, 1):
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
            if i % 20 == 0:
                f.flush()
                print(path.name, i, flush=True)
    tmp.replace(path)


def prepare():
    tasks = build()
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT/"u4_tasks.jsonl", (asdict(t) for t in tasks))
    with ThreadPoolExecutor(max_workers=3) as pool:
        save(OUT/"u4_train.jsonl", pool.map(_label, tasks[:360]))


if __name__ == "__main__":
    prepare()
