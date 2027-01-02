"""C3: inspect eager input reads against three ordered, finite record interfaces.

This checks the dependency direction of actual expressions, independently of
the declared DAG. Upstream output availability and numeric semantics are separate
checks. The observation function belongs to C4.
"""
from __future__ import annotations

import ast

from agents.dsl_spec import validate_dsl_source


_FULL = {
    "step_physics": {
        "state": {"z", "energy", "velocity", "alive"}, "action": {"dz"}, "cfg": {"terrain"},
    },
    "step_comm": {
        "state_phys": {"z", "energy", "velocity"}, "prev_comm": {"r", "queue"},
        "action": {"d", "gamma", "los", "slice_w"}, "cfg": {"min_gamma", "mcs", "bw_mhz"},
    },
    "step_mission": {
        "state_comm": {"r", "queue", "capacity", "slice_w"}, "prev_miss": {"p"}, "cfg": {"threshold"},
    },
}
_REDUCED = {"z", "dz", "r", "d", "p", "threshold"}
# Explicitly recognized out-of-order references, not a heuristic on substrings.
_KNOWN = {key for fn in _FULL.values() for keys in fn.values() for key in keys} | {
    "rate", "progress", "dag_progress", "future_comm", "future_mission",
}
_PRIORITY = {"violated": 0, "unsupported": 1, "missing": 2}
_UNBOUND = object()


class _Scan:
    """An expression denotes an argument name, a constructed record, or a non-record (None)."""

    def __init__(self, name, reduced, issues):
        self.name = name
        self.available = {arg: fields & _REDUCED if reduced else fields for arg, fields in _FULL[name].items()}
        self.aliases = {arg: arg for arg in self.available}
        self.paths = set()
        self.issues = issues
        self.line = 1

    def issue(self, status, line, reason, path=None):
        state = {"path": path, "line": line} if status == "violated" else {}
        self.issues.append(dict(status=status, function=self.name, line=line, reason=reason, state=state))

    def select(self, base, key, line):
        if base is _UNBOUND:
            # No type can be assumed for an absent input. Retain its first location.
            return _UNBOUND
        if type(base) is dict:
            if key not in base:
                self.issue("unsupported", line, f"Undefined local record key {key}")
            return base.get(key)
        if base is None:
            self.issue("unsupported", line, "Field selection requires a record")
            return None
        path = f"{base}.{key}"
        self.paths.add(path)
        if key in self.available[base]:
            return None
        if key in _KNOWN and key not in _FULL[self.name][base]:
            self.issue("violated", line, f"Forbidden dependency on {path}", path)
        else:
            self.issue("missing", line, f"Unbound input field {path}")
        return _UNBOUND

    def expression(self, node):
        if isinstance(node, ast.Name):
            return self.aliases[node.id]
        if isinstance(node, ast.Constant):
            return None
        if isinstance(node, ast.Subscript):
            base = self.expression(node.value)
            return self.select(base, node.slice.value, node.slice.lineno)
        if isinstance(node, ast.Dict):
            return {k.value: self.expression(v) for k, v in zip(node.keys, node.values, strict=True)}
        # Array operations are eager, even for constant masks and algebraic cancellation.
        if isinstance(node, ast.Call):
            children = node.args
        elif isinstance(node, (ast.UnaryOp, ast.BinOp, ast.Compare)):
            children = (v for v in ast.iter_child_nodes(node) if isinstance(v, ast.expr))
        else:
            self.issue("unsupported", node.lineno, "Unknown expression")
            return None
        for child in children:
            if isinstance(self.expression(child), (str, dict)):
                self.issue("unsupported", child.lineno, "Select a field before applying an operator")
        return None

    def export(self, result):
        # A whole record in the output exposes all its available leaves. Visit shared
        # dictionaries once, even when a sequence of aliases fans out exponentially.
        pending, visited = [result], set()
        while pending:
            value = pending.pop()
            if type(value) is str:
                self.paths.update(f"{value}.{key}" for key in self.available[value])
            elif type(value) is dict and id(value) not in visited:
                visited.add(id(value))
                pending.extend(value.values())

    def scan(self, source):
        if source is None:
            self.issue("missing", 1, f"Missing transition {self.name}")
            return
        check = validate_dsl_source(source, strict=True)
        if not check.valid or check.defined_functions != (self.name,):
            reason = check.errors[0] if check.errors else f"Expected only {self.name}"
            self.issue("unsupported", max(1, check.rule_line or 1), reason)
            return
        fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
        self.line = fn.lineno
        for stmt in fn.body[:-1]:
            self.aliases[stmt.targets[0].id] = self.expression(stmt.value)
        self.export(self.expression(fn.body[-1].value))


def inspect_dependencies(modules: dict[str, str], *, reduced: bool) -> dict:
    """Return unique sorted formal paths and the first issue at the highest severity."""
    if type(modules) is not dict or type(reduced) is not bool:
        raise ValueError("Expected a module dictionary and Boolean reduced flag")
    issues, reads = [], {}
    for name in _FULL:
        scan = _Scan(name, reduced, issues)
        scan.scan(modules.get(name))
        if name == "step_physics":
            entry_line = scan.line
        reads[name] = sorted(scan.paths)
    if issues:
        return min(issues, key=lambda issue: _PRIORITY[issue["status"]]) | {"reads": reads}
    return dict(status="proved", function="step_physics", line=entry_line,
                reason="All reads respect the declared transition interfaces", state={}, reads=reads)
