"""Lower a single model-proposed numeric expression to an interpreted §4.2 function."""
import ast

from agents.dsl_spec import MODULE_SIGNATURES, validate_dsl_source
from agents.records import digest

FUNCTIONS = dict(zip(("physics", "comm", "mission", "perceptor"), MODULE_SIGNATURES, strict=True))
INPUTS = {
    "physics": {"z": "state['z']", "dz": "action['dz']"},
    "comm": {"z": "state_phys['z']", "d": "action['d']", "r": "prev_comm['r']"},
    "mission": {"r": "state_comm['r']", "p": "prev_miss['p']", "threshold": "cfg['threshold']"},
    "perceptor": {"r": "global_state['r']", "mask": "vis_mask"},
}
REQUIRED = {"physics": {"z"}, "comm": {"d", "r"}, "mission": {"p"}, "perceptor": {"r"}}
OPS = {"minimum", "maximum", "where", "clip"}


# Unadorned constants take the unit of the term they offset or bound. In a
# product only a literal scale is allowed. Numeric slots never take booleans.
UNITS = dict(z="height", dz="height", p="progress", r="rate", d="rate", threshold="rate", mask="bool")
OUTPUT = dict(physics="height", mission="progress", comm="rate", perceptor="rate")


def _same(*values):
    units = set(values) - {None}
    if "bool" in units or len(units) > 1:
        raise ValueError("Incompatible physical units")
    return next(iter(units), None)


def _unit(node):
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return None
    if isinstance(node, ast.Name) and node.id in UNITS:
        return UNITS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _same(_unit(node.operand))
    if isinstance(node, ast.BinOp):
        left, right = _unit(node.left), _unit(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)) or (
                isinstance(node.op, ast.Mult) and None in (left, right)):
            return _same(left, right)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        _same(_unit(node.left), _unit(node.comparators[0]))
        return "bool"
    if isinstance(node, ast.Call):
        op = ast.unparse(node.func).removeprefix("np.")
        args = [_unit(arg) for arg in node.args]
        if op == "where" and len(args) == 3 and args[0] == "bool":
            return _same(*args[1:])
        if op in ("min", "max", "minimum", "maximum", "clip"):
            return _same(*args)
    raise ValueError("Unsupported expression or unit")


class _Lower(ast.NodeTransformer):
    def __init__(self, layer):
        self.inputs = INPUTS[layer]
        self.used = set()

    def visit_Name(self, node):
        if node.id not in self.inputs:
            raise ValueError("Unknown input")
        self.used.add(node.id)
        return ast.parse(self.inputs[node.id], mode="eval").body

    def visit_Call(self, node):
        name = ast.unparse(node.func).removeprefix("np.")
        name = {"min": "minimum", "max": "maximum"}.get(name, name)
        if name not in OPS or node.keywords:
            raise ValueError("Unsupported numeric operator")
        call = "np." + name
        return ast.Call(func=ast.parse(call, mode="eval").body,
                        args=[self.visit(a) for a in node.args], keywords=[])


def lower(layer, text):
    if layer not in FUNCTIONS or not isinstance(text, str) or not 0 < len(text) <= 512:
        raise ValueError("Expected one bounded expression")
    try:
        body = ast.parse(text.strip()).body
        if len(body) != 1 or not (isinstance(body[0], ast.Expr) or (
                isinstance(body[0], ast.Assign) and len(body[0].targets) == 1
                and isinstance(body[0].targets[0], ast.Name))):
            raise ValueError("Expected one expression or one named output")
        tree = ast.Expression(body[0].value)
    except (SyntaxError, RecursionError):
        raise ValueError("Malformed expression") from None
    if any(isinstance(n, (ast.Subscript, ast.Dict, ast.IfExp, ast.NamedExpr)) for n in ast.walk(tree)):
        raise ValueError("Use declared variables and elementwise operators only")
    if _unit(tree.body) != OUTPUT[layer]:
        raise ValueError("Unexpected output unit")
    translator = _Lower(layer)
    expr = ast.unparse(translator.visit(tree.body))
    if not (translator.used & REQUIRED[layer]):
        raise ValueError("Missing required inputs")
    # Fixed physical range, progress, nonnegative service and disclosure guards.
    # The predictive expression itself must come from the proposal.
    guard = {"physics": "np.clip({}, 150., 6500.)", "comm": "np.maximum(0., {})",
             "mission": "np.clip({}, 0., 1.)", "perceptor": "np.where(vis_mask, {}, 0.)"}
    name = FUNCTIONS[layer]
    source = f"def {name}({', '.join(MODULE_SIGNATURES[name])}):\n    return {guard[layer].format(expr)}\n"
    result = validate_dsl_source(source, strict=True)
    if not result.valid:
        raise ValueError(result.errors[0])
    return source


def structure(modules):
    """Ignore numeric literal values and source formatting but retain fields and data flow."""
    trees = {}
    for name, source in modules.items():
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                node.value = 0
        trees[name] = ast.dump(tree)
    return digest(trees)
