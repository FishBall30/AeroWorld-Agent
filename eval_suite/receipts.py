from __future__ import annotations

from dataclasses import replace

import json

import numpy as np

import yaml

from agents.public_context import public_context

from scripts.audit_identifiability import PANEL, TARGET, receipt

from truth_bench import InterventionSpec, SCENARIO_DIR

from truth_bench.scenario_generator import build_b_scenarios

def _catalog() -> tuple[InterventionSpec, ...]:
    """Twelve parameter settings, four operations. No live commands.

    Cost in arbitrary units is 0.1 per query plus 0.9 times the fraction
    of the largest catalog change of the same kind. Binary replacements
    count as full changes. This ordinal cost is not a physical measurement.
    """
    _, geometry, band, share, path = PANEL
    settings = (geometry, band, share, path,
                *(replace(geometry, value=x) for x in (100., 250., 500., 750.)),
                *(replace(share, value=x) for x in (.05, .10, .15, .20)))
    maximum = {geometry.intervention_type: geometry.value, share.intervention_type: share.value}
    entries = []
    for i, spec in enumerate(settings, 1):
        limit = maximum.get(spec.intervention_type)
        change = spec.value / limit if limit is not None else 1.
        entries.append(replace(spec, probe_id=f"probe_{i:02d}", action_cost=round(.1 + .9 * change, 12)))
    return tuple(entries)

CATALOG = _catalog()

def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))

def configs() -> list[dict]:
    """Private scoring inputs in frozen order. Check both source and public projection."""
    try:
        expected = build_b_scenarios()
        files = sorted(SCENARIO_DIR.glob("B*.yaml"))
        if (len(expected) == 5 and [p.stem for p in files] == [c["scenario_id"] for c in expected]
                and all(p.is_file() and p.resolve().parent == SCENARIO_DIR.resolve() for p in files)):
            rows = [yaml.safe_load(p.read_text(encoding="utf8")) for p in files]
            if (_canonical(rows) == _canonical(expected)
                    and len({_canonical(public_context(c)) for c in rows}) == 1):
                return rows
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, yaml.YAMLError):
        pass
    raise ValueError("Invalid frozen workload or public projection")

def _blinded(cfg):
    # Match the entire synthetic workload, ignoring only scoring metadata.
    return {k: v for k, v in cfg.items() if k not in ("scenario_id", "context_text", "ground_truth_cause")}

def _workload(cfg):
    if type(cfg) is dict:
        try:
            key = _canonical(_blinded(cfg))
            for frozen in build_b_scenarios():
                clean = _blinded(frozen)
                if key == _canonical(clean):
                    return dict(clean, scenario_id="synthetic")
        except (TypeError, ValueError, RecursionError):
            pass
    raise ValueError("Expected a frozen synthetic workload")

def _bit(env, state, metrics, step):
    if (state.step_t != step or metrics.step_t != step or metrics.cvr_violations != 0
            or state.flow_delivered.dtype != np.bool_ or state.flow_sla_ok.dtype != np.bool_
            or not np.isfinite(state.flow_aoi_s[TARGET]) or state.flow_aoi_s[TARGET] < 0):
        raise ValueError("Invalid slot")
    return "1" if receipt(env, state) else "0"
