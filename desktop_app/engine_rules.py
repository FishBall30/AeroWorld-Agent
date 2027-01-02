"""Strict source inspection and counterexample-guided repair for one bounded real slot."""
from __future__ import annotations

import ast
import difflib
from fractions import Fraction
import json

from agents.dsl_spec import MAX_SOURCE, MODULE_SIGNATURES, validate_dsl_source
from agents.verification_examples import examples

_CHECKS = ("C1", "C2", "C3", "C4", "Mission")
_FAULTS = {
    "energy": ("step_physics", "'energy': state['energy']", "'energy': state['energy'] + 2."),
    "timestamp": ("filter_observation", "global_state['r'], 0.)",
                  "global_state['r'], 60. - global_state['aoi'])"),
    "terrain": ("step_physics", "cfg['terrain'] + 30.", "cfg['terrain'] + 7."),
    "queue": ("step_comm", "'queue': queued", "'queue': queued - 2."),
    "oversell": ("step_comm", "'slice_w': action['slice_w']",
                 "'slice_w': np.where(\n            action['los'], action['slice_w'] * 2., action['slice_w'])"),
    "privacy": ("filter_observation", "global_state['r'], 0.)", "global_state['r'], global_state['r'])"),
}
_HINTS = {
    "step_physics": "将高度约束在地面以上 30 m 至 6500 m，检查能量和失活节点速度。",
    "step_comm": "检查各并发切片之和 ≤ 1、队列范围 [0, 20] 和链路容量上界。",
    "step_mission": "任务进度须限制在 [0, 1]，只读取通信层状态与上一槽进度。",
    "filter_observation": "仅在可见掩码为真时输出授权字段，其他分量返回固定零值。",
}
# Give the local generator the same contract as the editor. A grammatical
# completion still has to pass independent proofs and sandbox execution.
_OBJECTIVES = {
    "altitude": "The altitude z must be at least 30 m above terrain, within [150,6500].",
    "queue": "The returned queue must be the clipped backlog, within [0,20].",
    "slice_sum": "The input slice weights already sum to at most one. Preserve them for every link.",
    "hidden_dependency": "Return an array of observed rates. For each index where vis_mask is "
                         "true output global_state['r'], otherwise output the constant 0.0. "
                         "Hidden rates must never affect an output. Use np.where.",
    "progress": "Return mission progress clipped to the interval [0,1].",
}
# Independent sandbox fixtures, including an invisible component and saturated requests.
_INPUTS = {
    "step_physics": [{"alive": True, "velocity": [1., 1., 3.], "energy": 90., "z": 400.},
                     {"dz": -10.}, {"terrain": 380.}],
    "step_comm": [{}, {"queue": 19.}, {"los": True, "gamma": 8., "d": 3., "slice_w": [.15]*6},
                  {"min_gamma": 10.**.8, "mcs": 8., "bw_mhz": 60.}],
    "step_mission": [{"r": 4.}, {"p": .98}, {"threshold": 3.}],
    "filter_observation": [{"r": [2., 7.], "aoi": [0., 3.]}, 0, [True, False], {}],
}


def _join(modules):
    return "\n\n".join(modules[k].rstrip() for k in MODULE_SIGNATURES) + "\n"


def _reference():
    """Keep the verified AST; only reflow the editor copy."""
    modules = examples()["control"]
    modules["step_physics"] = (modules["step_physics"].replace("return {'z'", "return {\n        'z'")
                               .replace(", 'energy':", ",\n        'energy':")
                               .replace(", 'velocity': velocity}", ",\n        'velocity': velocity\n    }"))
    modules["step_comm"] = (modules["step_comm"].replace("np.where(action", "np.where(\n        action")
                            .replace("                        60.", "        60."))
    modules["filter_observation"] = modules["filter_observation"].replace(
        "np.where(vis_mask,", "np.where(\n        vis_mask,")
    return modules


def program(fault=""):
    modules = _reference()
    if fault:
        name, original, replacement = _FAULTS[fault]
        if modules[name].count(original) != 1:
            raise ValueError("控制程序与故障注入点不匹配")
        modules[name] = modules[name].replace(original, replacement)
    return _join(modules)


def _split(source):
    if not isinstance(source, str) or len(source) > 4 * MAX_SOURCE:
        raise ValueError("源程序超出四函数长度限制")
    nodes = ast.parse(source).body
    if (len(nodes) != 4 or any(not isinstance(n, ast.FunctionDef) or n.decorator_list for n in nodes)
            or {n.name for n in nodes} != set(MODULE_SIGNATURES)):
        raise ValueError("请提供四个独立的规则函数，不允许额外语句或装饰器")
    lines = source.splitlines(keepends=True)
    modules, offsets = {}, {}
    for node in nodes:
        segment = "".join(lines[node.lineno - 1:node.end_lineno])
        validation = validate_dsl_source(segment, strict=True)
        if not validation.valid or validation.defined_functions != (node.name,):
            err = ValueError(" · ".join(validation.errors) or node.name)
            err.lineno = node.lineno + (validation.rule_line or 1) - 1
            raise err
        modules[node.name], offsets[node.name] = segment, node.lineno - 1
    return modules, offsets


def _inspect(source, verifier=None):
    from agents.z3_verifier import verify as prove

    try:
        modules, offsets = _split(source)
        proof = (verifier or prove)(modules)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        return dict(passed=False, checks=dict.fromkeys(_CHECKS, False), line=getattr(exc, "lineno", None),
                    report=f"AST 守卫未通过，未签发证书。\n{exc}"), None, None
    checks = {k: proof.checks["mission" if k == "Mission" else k].status == "proved" for k in _CHECKS}
    lines = [f"AST 通过  ·  求解 {proof.solver_calls} 次  ·  {proof.z3_latency_ms:.2f} ms",
             "范围为单槽有界实数投影，含 6 个切片及双分量观测。"]
    line = None
    descriptions = {"C1": "高度、能量、速度与失活边界", "C2": "容量、速率、队列与切片守恒",
                    "C3": "分层数据依赖", "C4": "掩码下不可见字段非干扰", "mission": "任务进度范围"}
    for key, item in proof.checks.items():
        status = "通过" if item.status == "proved" else f"拦截 · {item.status} · {item.reason}"
        lines.append(f"{key}   {descriptions[key]}   {status}")
    cti = proof.minimal_cti
    if cti:
        name = cti.faulty_function
        line = offsets.get(name, 0) + cti.faulty_line
        def assignments(value, prefix=""):
            if isinstance(value, dict) and value:
                for key, item in value.items():
                    yield from assignments(item, f"{prefix}.{key}" if prefix else key)
            else:
                yield f"{prefix:24} │ {json.dumps(value, ensure_ascii=False)}"

        state = "\n".join(assignments(cti.counterexample_state))
        lines += [f"MinimalCTI  ·  {name}  ·  第 {line} 行（函数内第 {cti.faulty_line} 行）",
                  _HINTS.get(name, cti.diagnostic_hint), "Z3 反例赋值  /  Witness", state]
    return dict(passed=proof.passed, checks=checks, report="\n".join(lines), line=line), modules, cti


def verify(source):
    return _inspect(source)[0]


def _numeric(value):
    if isinstance(value, dict):
        return {k: _numeric(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numeric(v) for v in value]
    if isinstance(value, str):
        number = Fraction(value)
        return int(number) if number.denominator == 1 else float(number)
    return value


def _sandbox(modules, names, witness=None):
    from agents.sandbox import run_rule

    log = []
    for name in names:
        fixtures = [("边界样例", _INPUTS[name])]
        if witness and witness.faulty_function == name:
            state = witness.counterexample_state
            for key in ("inputs", "left", "right"):
                if key in state:
                    try:
                        args = [_numeric(state[key][k]) for k in MODULE_SIGNATURES[name]]
                    except (KeyError, ValueError, OverflowError, ZeroDivisionError):
                        log.append("反例含超出可执行投影的字段或代数值，仅作符号核验。")
                    else:
                        fixtures.append((f"反例浮点重放 {key}", args))
        for label, args in fixtures:
            out = run_rule(modules[name], name, args)
            if not out.ok:
                return False, log + [f"{name} 沙箱拒绝执行 · {out.error}"]
            log.append(f"{name} 沙箱输出 · {label} · {out.value}")
    return True, log


def _repair(source, propose):
    """Recheck each proposal. Never replace editor contents on failed or partial repairs."""
    original, modules, cti = _inspect(source)
    current = source
    trace = []
    if cti:
        trace.append("MinimalCTI" + original["report"].split("MinimalCTI", 1)[-1])
    for turn in range(1, 5):
        if cti is None:
            break
        name = cti.faulty_function
        trace.append(f"第 {turn} 轮 · {name} 第 {cti.faulty_line} 行 · {cti.diagnostic_hint}")
        if name not in modules:
            break
        yield dict(original, trace="\n".join(trace))
        _, logs = _sandbox(modules, [name], cti)
        trace.extend(logs)
        yield dict(original, trace="\n".join(trace))
        proposal = propose(modules, name, cti)
        if not proposal or modules == proposal:
            trace.append("没有满足当前约束的候选修补。")
            break
        changed = _join(proposal)
        trace.extend(difflib.unified_diff(current.splitlines(), changed.splitlines(),
                                          fromfile="原程序", tofile="候选程序", n=1, lineterm=""))
        yield dict(original, trace="\n".join(trace))
        witness = cti
        result, modules, cti = _inspect(changed)
        if modules is None:
            trace.append(result["report"])
            break
        ok, logs = _sandbox(modules, modules if result["passed"] else [name], witness)
        trace.extend(logs)
        if ok and result["passed"]:
            trace.append("五项契约与四函数沙箱重放通过。")
            yield dict(result, source=changed, trace="\n".join(trace))
            return
        trace.append(result["report"])
        current = changed
    if original["passed"]:
        _, logs = _sandbox(modules, modules)
        trace += ["当前规则已经通过，无反例可修补。", *logs]
    else:
        trace.append("未取得完整证书，保留原程序。")
    yield dict(original, source=source, trace="\n".join(trace))


def repair_trace(source):
    """Replay a finite repair search, changing only a witnessed function per round."""
    def propose(modules, name, cti):
        code = modules[name]
        for key, (target, old, injected) in _FAULTS.items():
            if target == name and injected in code and (
                    name != "step_comm" or (key == "queue") == (cti.diagnostic_hint == "queue")):
                return modules | {name: code.replace(injected, old, 1)}
        # For user edits, try the inspected module's bounded reference as a candidate.
        return modules | {name: _reference()[name]}

    return _repair(source, propose)


def repair(source):
    return list(repair_trace(source))[-1]


def local_models():
    """Cheap readiness test. The backend re-hashes every local model file before loading."""
    from rlvr_gvpo import model_store as store
    found = []
    for tier, model in store.MODEL.items():
        folder = store.HOME / model.split("/")[-1] / store.REVISION[tier]
        if all((folder / name).is_file() for name in store.SIZES[tier]):
            found.append(tier)
    if not found:
        return []
    from .diagnostics import adapter
    try:
        adapter()
        return found
    except (ImportError, OSError):
        return []


def generate(source, tier="3b"):
    from .engine_worker import request

    if tier not in local_models():
        raise ValueError("未找到所选离线权重和可用的 NVIDIA 设备，请使用反例引导修补。")
    return request("generate", source=source, tier=tier)


def _generate(source, tier):
    """Executed only by the isolated local-model process."""
    import gc
    import torch
    from agents.v3.gcd_patcher import patch, prompt
    from llm_backend.v3_gcd import V3LocalBackend

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 7_500_000_000 / total), 0)
    backend = V3LocalBackend(tier)

    def propose(modules, name, cti):
        goal = _OBJECTIVES.get(cti.diagnostic_hint, cti.diagnostic_hint)
        messages = prompt(name, f"Repair the violation. {goal} Preserve unrelated behavior.", modules[name], cti)
        raw, *_ = backend.generate(messages, name=name, constrained=True, strict_dsl_tokens=True)
        return patch(modules, name, raw)

    try:
        return list(_repair(source, propose))[-1]
    finally:
        backend.release()
        gc.collect()
        torch.cuda.empty_cache()
