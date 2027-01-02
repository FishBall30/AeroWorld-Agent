"""Source-preserving edits for the four AeroRule-DSL functions in §4.2."""
from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from io import StringIO

from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source


class PatchError(ValueError):
    """A parent, selection or proposed child violates the rule contract."""


def _rules(source: str, *, isolated: bool = False) -> dict[str, slice]:
    if not isinstance(source, str):
        raise PatchError("Expected rule source text")
    check = validate_dsl_source(source, strict=True)
    if not check.valid:
        raise PatchError("Strict DSL validation failed: " + "; ".join(check.errors))
    body = ast.parse(source).body
    if isolated and len(body) != 1:
        raise PatchError("Replacement must contain only the target definition")
    spans = {}
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if not isinstance(node, ast.FunctionDef) or node.decorator_list:
            raise PatchError("Expected top-level, undecorated rule functions")
        if node.name not in MODULE_SIGNATURES or node.name in spans:
            raise PatchError("Unknown or duplicate rule")
        spans[node.name] = slice(node.lineno - 1, node.end_lineno)
    if not spans:
        raise PatchError("Missing rule definition")
    return spans


def _selection(names: Iterable[str]) -> set[str]:
    if isinstance(names, str) or not isinstance(names, Iterable):
        raise PatchError("Expected a collection of rule names")
    selected = set()
    for name in names:
        if not isinstance(name, str) or name not in MODULE_SIGNATURES or name in selected:
            raise PatchError("Unknown or duplicate rule selection")
        selected.add(name)
    if not selected:
        raise PatchError("Select at least one rule")
    return selected


def _ending(line: str) -> str:
    return line[len(line.rstrip("\r\n")):]


def _splice(parent_a: str, parent_b: str, names: Iterable[str], *, isolated: bool) -> str:
    selected = _selection(names)
    a = _rules(parent_a)
    b = _rules(parent_b, isolated=isolated)
    if not selected <= a.keys() & b.keys():
        raise PatchError("Both parents must define every selected rule")
    # Python's physical lines end only at CR, LF or CRLF. str.splitlines also
    # splits Unicode separators inside comments, invalidating AST line numbers.
    lines = StringIO(parent_a, newline="").readlines()
    donor = StringIO(parent_b, newline="").readlines()
    for name in sorted(selected, key=lambda n: a[n].start, reverse=True):
        target = a[name]
        eol = _ending(lines[target.start]) or _ending(lines[0]) or "\n"
        block = [line.rstrip("\r\n") + eol for line in donor[b[name]]]
        block[-1] = block[-1].rstrip("\r\n") + _ending(lines[target.stop - 1])
        lines[target] = block
    child = "".join(lines)
    if _rules(child).keys() != a.keys():
        raise PatchError("Patch altered the set of defined rules")
    return child


def replace_function(source: str, name: str, replacement: str) -> str:
    """Replace one definition through its final statement, including inline comments.

    Standalone comments before and after this span belong to the receiving file.
    The replacement may contain no other statements, including imports.
    """
    return _splice(source, replacement, [name], isolated=True)


def module_crossover(parent_a: str, parent_b: str, from_b: Iterable[str]) -> str:
    """Take named functions from B while retaining A's imports and source order."""
    return _splice(parent_a, parent_b, from_b, isolated=False)


def crossover_modules(
    parent_a: Mapping[str, str], parent_b: Mapping[str, str], from_b: Iterable[str],
) -> dict[str, str]:
    """Cross two complete WorldModelBundle.modules mappings without editing either."""
    selected = _selection(from_b)
    for parent in (parent_a, parent_b):
        if not isinstance(parent, Mapping) or parent.keys() != MODULE_SIGNATURES.keys():
            raise PatchError("Expected exactly four rule modules")
        for name, text in parent.items():
            if _rules(text).keys() != {name}:
                raise PatchError("Module must define only its named rule")
    return {name: (parent_b if name in selected else parent_a)[name] for name in parent_a}
