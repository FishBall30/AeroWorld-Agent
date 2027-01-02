"""Project a frozen scenario onto Agent 1's public fields without importing the simulator.

This checks conspicuous benchmark markers and a small vocabulary of quantity phrases.
It cannot certify arbitrary prose as anonymous, safe or factually complete. In particular,
the adapter presumes that the benchmark author has approved the context narrative.
"""
from __future__ import annotations

import re
import sys
import unicodedata


_COUNTS = ("n_nodes", "n_subnets", "n_flows", "horizon")
_PUBLIC = {*_COUNTS, "dt_s", "terrain_peaks", "bg_load_factor", "bw_scale_min"}
_IDENTIFIER = re.compile(r"(?<![a-z0-9])[a-z][a-z0-9]*_[a-z0-9_]+")
_MARKER = re.compile(
    r"(?<![a-z0-9])(?:[abc][0-9]{2}(?![a-z0-9])|[abc]\s*组|group\s*[:=]?\s*[abc](?![a-z0-9]))"
    r"""|(?<![a-z0-9])(?:group|jammers|label|cause|filename)["']?\s*[:=]"""
    r"|(?:ground[ _-]*truth|scenario[ _-]*id|evaluator[ _-]*noise|target[ _-]*flow[ _-]*id)"
    r"|(?:场景编号|场景标识|真实原因|真值标签|标签\s*[:=])"
    r"|\.(?:ya?ml|jsonl?)(?![a-z0-9])"
)


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate_context(text: str) -> str:
    """Reject visible internal markers. Return original text verbatim, including public event prose."""
    if type(text) is not str or not text.strip():
        raise ValueError("Expected non-empty public context text")
    if any(ch not in "\n\r\t" and unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in text):
        raise ValueError("Unsupported control character in context")
    normalized = _normalized(text)
    if _MARKER.search(normalized) or any(k not in _PUBLIC for k in _IDENTIFIER.findall(normalized)):
        raise ValueError("Context contains a benchmark identifier or internal field")
    return text


# Only explicit numeral/unit phrases are supported. A count of departing nodes
# and a bandwidth reduction BY a percentage do not describe the public totals.
_INTEGER = r"(?<![a-z0-9_./+−–—-])(?<![0-9],)([0-9]+)\s*"
_UNITS = {
    "n_nodes": (r"(?:(?:aerial\s+)?nodes?|uavs?)(?![a-z])|"
                r"个?\s*(?:航空|空中|无人机)?节点|架?\s*无人机"),
    "n_subnets": r"(?:mission\s+)?subnets?(?![a-z])|个?\s*(?:逻辑|任务)?子网",
    "n_flows": r"(?:(?:dedicated|traffic)\s+)?flows?(?![a-z])|条?\s*(?:专用)?(?:业务|数据)流",
    "terrain_peaks": r"terrain\s+peaks?(?![a-z])|[个座]?\s*(?:地形峰|山峰)",
}
_COUNT_LABELS = {
    "n_nodes": "节点数|node count|n_nodes",
    "n_subnets": "子网数|subnet count|n_subnets",
    "n_flows": "业务流数|flow count|n_flows",
    "terrain_peaks": "地形峰数|terrain peak count|terrain_peaks",
}
_CHANGE = re.compile(r"\s*(?:leave|depart|withdraw|fail|exit|join|remain|退出|离开|退网|失效|加入|掉线|剩余)")
_DECIMAL = r"([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))"
_RATIO = _DECIMAL + r"\s*(%?)(?![a-z0-9%])"
_LINK = r"\s*(?:of|is|为|是|[:=])?\s*"
_RATIO_PHRASES = {
    "bg_load_factor": (
        r"(?:background load(?: factor)?|背景负载(?:系数|因子)?|bg_load_factor)" + _LINK + _RATIO,
    ),
    "bw_scale_min": (
        r"(?<![a-z0-9_.])" + _DECIMAL + r"\s*(%)\s*of (?:the )?nominal bandwidth",
        r"(?:bandwidth (?:falls|drops|is reduced) to|带宽(?:下降|压缩|降)?至|标称带宽的)\s*"
        + _DECIMAL + r"\s*(%)",
        r"(?:(?:minimum|min) bandwidth (?:ratio|scale)|最低带宽(?:比例|比|系数)|bw_scale_min)"
        + _LINK + _RATIO,
    ),
}


def context_facts(text: str) -> dict:
    """Extract stated quantities only. Conflicting values for one field are errors."""
    prose = _normalized(validate_context(text))
    facts = {}

    def record(name, value):
        if name in facts and facts[name] != value:
            raise ValueError(f"Conflicting context values for {name}")
        facts[name] = value

    for key, units in _UNITS.items():
        for match in re.finditer(_INTEGER + "(?:" + units + ")", prose):
            if key == "n_nodes" and _CHANGE.match(prose, match.end()):
                continue
            record(key, int(match[1]))
    for key, labels in _COUNT_LABELS.items():
        for match in re.finditer("(?:" + labels + ")" + _LINK + r"([0-9]+)(?![0-9a-z%]|\.[0-9])", prose):
            record(key, int(match[1]))
    for key, phrases in _RATIO_PHRASES.items():
        for phrase in phrases:
            for match in re.finditer(phrase, prose):
                # Parse the percent as one decimal to avoid rounding twice (33.3% vs .333).
                ratio = float(match[1] + ("e-2" if match[2] else ""))
                if not 0 <= ratio <= 1:
                    raise ValueError(f"Out-of-range context value for {key}")
                record(key, ratio)
    return facts


def _number(cfg, key):
    value = cfg.get(key)
    if type(value) not in (float, int) or not -sys.float_info.max <= value <= sys.float_info.max:
        raise ValueError(f"Expected a finite scalar for {key}")
    return float(value)


def public_context(cfg: dict) -> tuple[str, dict]:
    """Return the unchanged public narrative and a fresh scalar-only metadata projection."""
    if type(cfg) is not dict or cfg.get("group") not in ("A", "B", "C"):
        raise ValueError("Expected a frozen benchmark configuration")
    text = cfg.get("context_text")
    facts = context_facts(text)
    meta = {}
    for key in _COUNTS:
        value = cfg.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Expected a positive integer for {key}")
        meta[key] = value
    meta["dt_s"] = _number(cfg, "dt_s")
    if meta["dt_s"] <= 0:
        raise ValueError("Expected positive dt_s")
    if cfg["group"] in ("A", "C"):
        if "terrain_peaks" in cfg:
            if type(cfg["terrain_peaks"]) is not list:
                raise ValueError("Expected a terrain peak list")
            meta["terrain_peaks"] = len(cfg["terrain_peaks"])
        if "bg_load_factor" in cfg:
            meta["bg_load_factor"] = _number(cfg, "bg_load_factor")
            if not 0 <= meta["bg_load_factor"] <= 1:
                raise ValueError("Invalid background load factor")
        if "bw_scale_min" in facts:
            meta["bw_scale_min"] = facts["bw_scale_min"]
    for key in facts.keys() & meta.keys():
        if facts[key] != meta[key]:
            raise ValueError(f"Context disagrees with metadata for {key}")
    return text, meta


def public_meta(cfg: dict) -> dict:
    """Return only the metadata projection used by public_context."""
    return public_context(cfg)[1]
