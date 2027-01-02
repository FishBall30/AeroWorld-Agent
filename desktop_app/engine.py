"""UI-independent entry points. No evaluation is launched by importing the module."""
from __future__ import annotations

import json
import re
import platform
import sys

import numpy as np

from truth_bench import SCENARIO_DIR

from .engine_controls import evolve, has_b5, probe, race
from .engine_rules import generate, local_models, program, repair, repair_trace, verify
from .engine_worker import BENCH, Twin, read_sealed as _read_sealed, request, sealed_bytes

SCENARIOS = tuple(p.name[:3] for p in sorted(SCENARIO_DIR.glob("*.yaml")))
__all__ = ["SCENARIOS", "Twin", "results", "live_results", "generate", "local_models",
           "program", "verify", "repair", "repair_trace", "probe", "evolve", "has_b5", "race", "health"]


def _reading(group, case, method, metric, value, unit="", detail=""):
    return dict(category=group, scenario=case, method=method, metric=metric, value=float(value),
                unit=unit, detail=detail)


def _radio_summary(path):
    # The signed JSON stores the two policy summaries ahead of the per-slot traces.
    # Authenticate every byte, but only decode summary objects in the overview.
    raw = sealed_bytes(path)
    prefix, sep, rows = raw.partition(b',"rows":[')
    if not sep:
        return json.loads(raw)
    summary = json.loads(prefix + b"}")
    summary["rows"] = [{"seed": int(seed)} for seed in re.findall(rb'"seed":(\d+)[,}]', rows)]
    if not summary["rows"]:
        return json.loads(raw)
    return summary


def _archive():
    formal = BENCH / "v3_formal/statistical_audit.json"
    if formal.is_file():
        data = _read_sealed(formal)
        for case in SCENARIOS:
            for method, metrics in data["table"].items():
                for key, group in metrics.items():
                    value = group.get("by_case", {}).get(case)
                    if value is not None:
                        yield _reading("场景评测", case, method, key, value, data["units"][key],
                                       "按场景汇总的已测值，缺失及不适用项不作零值。")
    path = BENCH / "v3_mpc/scaling_32_64_128.json"
    if path.is_file():
        raw = sealed_bytes(path)
        start = raw.rfind(b',"rows":[')
        rows = json.loads(b"{" + raw[start+1:])["rows"] if start >= 0 else json.loads(raw)["rows"]
        for row in rows:
            case = f"{row['n_nodes']} 机 / η {row['bandwidth']} / {row['seed']} / {row['track']}"
            for key, unit in (("nrmse_50", ""), ("speedup", "×"), ("cvr_pct", "%"),
                              ("obs_leakage_pct", "%")):
                if row[key] is not None:
                    yield _reading("规模外推", case, row["method"], key, row[key], unit,
                                   "固定动作 · 同拓扑同负载；重复使用的对照不计为独立样本。")
    for path in BENCH.glob("*/llm_matched_cegis_32.json"):
        data = _read_sealed(path)
        tasks = _read_sealed(path.with_name("operator_registration.json"))["operators"]["tasks"]
        for method, outcomes in data["summary"]["outcomes"].items():
            yield _reading("整函数合成", "全题集", method, "通过率", 100*np.mean(outcomes), "%",
                           f"通过 {sum(outcomes)} / {len(outcomes)} 题")
            for task, outcome, turns in zip(tasks, outcomes, data["runs"][method], strict=True):
                steps = []
                for i, trial in enumerate(turns, 1):
                    score = trial["score"]
                    state = ("语法拒绝" if not score["legal"] else
                             "未获双证" if score["proof"] != ["proved", "proved"] else
                             "沙箱未通过" if not score["execution"] else "完成执行")
                    steps.append(f"第 {i} 轮 {state}")
                yield _reading("整函数合成", f"题 {task['index']}", method, "最终通过", outcome, "0/1",
                               f"{task['kind']} · {task['name']} · " + " → ".join(steps))
    for pattern in ("*/regime_qos_holdout_9.json", "*/unified_qos_holdout_9.json", "*/prospective_airtime_9.json"):
        for path in BENCH.glob(pattern):
            if not path.with_name("SHA256SUMS.txt").is_file():
                continue
            data = _radio_summary(path)
            seeds = sorted({r["seed"] for r in data["rows"]})
            for mode, label in (("parallel", "并行链路"), ("airtime", "共享空口")):
                for method, stats in data[mode]["policies"].items():
                    case = f"{seeds[0]}–{seeds[-1]}"
                    for key in ("msr", "URLLC", "mMTC", "eMBB"):
                        yield _reading(label, case, method, key, 100 * stats[key], "%",
                                       "受限期逐回合均值 · 三种负载与三个种子交叉配对")
                    yield _reading(label, case, method, "最长决策", stats["max_ms"], "ms",
                                   "涵盖全部时隙，各方法独立计时。")


def headlines():
    """Read each headline from its signed population. Never substitute a live run."""
    def find(pattern):
        path = next((p for p in sorted(BENCH.glob(pattern)) if p.with_name("SHA256SUMS.txt").exists()), None)
        if path and "qos_holdout" in path.name:
            return _radio_summary(path)
        return _read_sealed(path) if path else None

    formal = find("v3_formal/statistical_audit.json")
    diag = find("*/frozen_deep_diagnostics.json")
    radio = find("*/regime_qos_holdout_9.json") or find("*/unified_qos_holdout_9.json")
    synthesis = find("*/llm_matched_cegis_32.json")
    speed = find("*/compiled_terrain_speedup.json")
    values = ["无归档"]*6
    if formal:
        full = formal["table"]["full"]
        reference = formal["table"]["B5"]["nrmse_50"]["mean"]
        values[0] = f"{full['nrmse_50']['mean']/reference-1:+.2%}"
        contrasts = formal["comparisons"].values()
        n = sum(item["scene"]["below"] and item["linked"]["below"] for item in contrasts)
        values[1] = f"{n} / {len(contrasts)}"
        if diag:
            bounds = diag["formal"]["boundary"]
            values[2] = f"{bounds['internal']/bounds['slots']:.2%} / {full['obs_leakage_pct']['mean']:.2f}%"
    if radio:
        values[3] = " / ".join(f"{max(v['msr'] for v in radio[m]['policies'].values()):.2%}"
                               for m in ("parallel", "airtime"))
    if synthesis:
        arms = synthesis["summary"]["outcomes"]
        values[4] = " → ".join(f"{sum(arms[k])}/{len(arms[k])}"
                              for k in ("No-LLM-Heuristic", "Adapted-7B-CEGIS"))
    if speed:
        values[5] = f"{speed['summary']['A06']['speedup']:.2f}×"
    return values


def results(query=""):
    words = query.casefold().split()
    return [row for row in _archive() if all(w in str(row).casefold() for w in words)]


def live_results(scenario="A01", seed=42):
    """Matched 50-slot comparisons when no local measurement archives are installed."""
    series = np.asarray(request("compare", scenario=scenario, seed=seed))
    rows = []
    for i, method in enumerate(("TruthBench", "Compiled", "B6")):
        for k, (key, unit) in enumerate((("吞吐量", "Mb/s"), ("积压", "Mbit"),
                                         ("信息年龄", "s"), ("任务进度", "%"))):
            y = series[:, i, k]
            note = f"{len(y)} 槽 · 种子 {seed} · 同一外部动作序列"
            rows.append(_reading("即时评测", scenario, method, key, y.mean(), unit, note))
            rows.append(_reading("即时评测", scenario, method, key + " MAE",
                                 np.abs(y - series[:, 0, k]).mean(), unit, note))
    return rows


def health():
    """Independent diagnostics. Report a failed step without suppressing later checks."""
    def environment():
        if len(SCENARIOS) != 20 or sys.version_info < (3, 12):
            raise RuntimeError("请检查场景清单和 Python 版本")
        return f"{platform.system()} · Python {platform.python_version()} · {len(SCENARIOS)} 场景"

    def bounds():
        from agents.envelope import KNOTS, log2_env, log2_env_upper

        x = np.asarray([float(k.x) for k in KNOTS])
        x = np.r_[x, (x[:-1] + x[1:]) / 2.]
        lo, hi, truth = log2_env(x), log2_env_upper(x), np.log2(1. + x)
        error = np.maximum(hi - truth, truth - lo)
        if np.any(lo > truth) or np.any(truth > hi) or error.max() >= .003:
            raise ArithmeticError("有理包络偏差超限")
        return f"{len(x)} 个端点与中点 · 最大单侧误差 {error.max():.6f}"

    def solver():
        import z3
        positive, negative = verify(program()), verify(program("privacy"))
        if not positive["passed"] or negative["checks"]["C4"] or "MinimalCTI" not in negative["report"]:
            raise RuntimeError("正例或隐私反例不符合预期")
        return f"Z3 {z3.get_version_string()} · 五项契约通过，捕获隐私违约"

    def speed():
        return f"编译执行相对隔离解释器 {request('benchmark'):.2f}× · 三槽全字段一致"

    def audit():
        trial = race(True, 110, 42)
        try:
            for _ in range(3):
                rows = next(trial)["rows"]
        finally:
            trial.close()
        if any(r["differences"] or r["checked"] != 330 for r in rows):
            raise ValueError("独立复算不一致")
        return f"{len(rows)} 种策略 · {sum(r['checked'] for r in rows)} 流时隙 · 零差异"

    checks = {}
    for label, fn in (("运行环境", environment), ("有理包络", bounds), ("形式化验证", solver),
                      ("编译加速", speed), ("FIFO 账本", audit)):
        try:
            checks[label] = "OK · " + fn()
        except Exception as exc:
            checks[label] = f"FAIL · {type(exc).__name__} · {exc}"
    return checks
