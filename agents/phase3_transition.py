"""Specialize Phase 2 scalar proposals to a bounded, synthetic Sens slot.

The added fields implement a fixed feasibility wrapper. Energy and active
velocity are held constant. The queue update uses one second of arrivals
and proposed service and clips at 20 Mb. The single-flow diagnostic uses
the entire selected slice, so no competing flow or scheduler is modeled.
All inference of action effects is in the separately calibrated response
head. Its bits drive an abstract availability gate. This fixture neither
predicts physical visibility nor identifies the cause of a blocked link.
"""
from __future__ import annotations

import ast
from decimal import Decimal
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


_SCRIPT = Path(__file__).resolve()
if __name__ == "__main__":
    if not (sys.flags.isolated and sys.dont_write_bytecode
            and len(sys.argv) == 3 and sys.argv[1] == "--worker"):
        raise SystemExit(1)
    sys.path.insert(0, str(_SCRIPT.parents[1]))

from agents import sandbox, smt_process as transport


# Admission is structural. Do not interpolate user-provided statements or
# infer template membership from a bundle ID. The parent supplies provenance.
_GRAMMAR = {
    "step_physics": ("np.clip(state['z'], 150., 6500.)",
                     "np.clip(state['z'] + action['dz'], 150., 6500.)"),
    "step_comm": tuple(f"np.maximum(0., {x})" for x in (
        "0.2 * prev_comm['r'] + 0.8 * action['d']",
        "np.maximum(prev_comm['r'], action['d'])",
        "np.where(state_phys['z'] >= 2000.0, prev_comm['r'], action['d'])",
        "np.where(state_phys['z'] >= 4000.0, prev_comm['r'], action['d'])",
        "prev_comm['r'] * 0.95 + action['d'] * 0.05",
        "prev_comm['r'] + 0.5 * action['d']")),
    "step_mission": tuple(
        f"np.clip(np.where(state_comm['r'] {op} cfg['threshold'], prev_miss['p'] + {x}, prev_miss['p']), 0., 1.)"
        for op, x in ((">", .05), (">", .1), (">=", .1))),
    "filter_observation": ("np.where(vis_mask, global_state['r'], 0.)",),
}


def _bandwidth(eta):
    if type(eta) is not float or eta not in (.15, .2, .25, .3, .35, .95, 1.):
        raise ValueError("Expected a supported bandwidth scale")
    return float(Decimal(str(eta)) * 60)


def _validate(modules):
    from agents.dsl_spec import validate_dsl_source

    if type(modules) is not dict or modules.keys() != _GRAMMAR.keys():
        raise ValueError("Expected exactly four rules")
    for name, source in modules.items():
        sandbox._check_source(source)
        check = validate_dsl_source(source, strict=True)
        if not check.valid or check.defined_functions != (name,) or len(ast.parse(source).body) != 1:
            raise ValueError("A strict matching rule is required")


def extend(modules: dict[str, str], *, eta=1.) -> dict[str, str]:
    """Retain archived proposal expressions. Re-audit every new source at its eta."""
    bw = _bandwidth(eta)
    _validate(modules)
    terms = {}
    for name, source in modules.items():
        body = ast.parse(source).body[0].body
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            raise ValueError("Expected a single Phase 2 return")
        expr = body[0].value
        if not any(ast.dump(expr) == ast.dump(ast.parse(s).body[0].value) for s in _GRAMMAR[name]):
            raise ValueError("Unsupported Phase 2 expression")
        terms[name] = ast.unparse(expr)

    # Constant scaling keeps the fragment piecewise-linear. The caller
    # binds the same bandwidth when choosing its proof and rollout inputs.
    extended = modules | {
        "step_physics": f"""def step_physics(state, action, cfg):
    proposed = {terms['step_physics']}
    height = np.maximum(proposed, cfg['terrain'] + 30.)
    motion = np.where(state['alive'], state['velocity'], 0.)
    return {{'z': height, 'velocity': motion, 'energy': state['energy']}}
""",
        "step_comm": f"""def step_comm(state_phys, prev_comm, action, cfg):
    proposed = {terms['step_comm']}
    efficiency = np.minimum(log2_env(action['gamma']), cfg['mcs'])
    usable = action['los'] & (action['gamma'] >= cfg['min_gamma']) & (cfg['bw_mhz'] == {bw})
    ceiling = np.where(usable, {bw} * efficiency, 0.)
    pending = prev_comm['queue'] + action['d']
    served = np.minimum(proposed, np.minimum(pending, ceiling))
    backlog = np.clip(pending - served, 0., 20.)
    return {{'r': served, 'queue': backlog, 'capacity': ceiling, 'slice_w': action['slice_w']}}
""",
    }
    _validate(extended)
    return extended


def _paths(rows):
    return (type(rows) is list and len(rows) == 12
            and all(type(row) is str and len(row) == 3 and set(row) <= {"0", "1"} for row in rows))


def _rollout(modules, paths, eta=1.):
    """Worker-only. Each independent branch carries its own state for three slots."""
    if __name__ != "__main__" or not sys.flags.isolated:
        raise RuntimeError("Interpretation requires an isolated process")
    from agents import runtime_guard as guard
    from agents.guarded_step import _Physics, _Comm
    from agents.interpreter import evaluate_rule

    _validate(modules)
    if not _paths(paths):
        raise ValueError("Expected 12 triplets")
    bw = _bandwidth(eta)
    spec = guard._LINKS["Sens"]
    cfg = dict(min_gamma=10.**(spec.min_sinr_db/10), mcs=spec.mcs_max_bps_hz, bw_mhz=bw)
    threshold = 2.5
    results = []

    def apply(name, *args):
        return evaluate_rule(modules[name], name, list(args))

    for bits in paths:
        phys = dict(z=1000., velocity=[0., 0., 0.], energy=1000., alive=True)
        previous = dict(r=0., queue=0.)
        progress = 0.
        observed = []
        for bit in bits:
            ctx = guard.GuardContext(previous_energy_j=phys["energy"], alive=phys["alive"],
                                     terrain_m=0., link="Sens", los=bit == "1", gamma=15., eta=eta)
            motion = _Physics.model_validate(apply("step_physics", phys, dict(dz=0.), dict(terrain=0.)))
            request = dict(d=6., gamma=ctx.gamma, los=ctx.los, slice_w=[1., 0., 0., 0., 0., 0.])
            link = _Comm.model_validate(apply("step_comm", motion.model_dump(), previous, request, cfg))
            raw = guard.RuntimeState(velocity_mps=tuple(motion.velocity), altitude_m=motion.z,
                                     energy_j=motion.energy, queue_mb=link.queue, capacity_mbps=link.capacity,
                                     rate_mbps=link.r, slice_w=tuple(link.slice_w))
            checked = guard.project(ctx, raw)
            s = checked.after
            phys = dict(z=s.altitude_m, velocity=list(s.velocity_mps), energy=s.energy_j, alive=checked.alive_after)
            previous = dict(r=s.rate_mbps, queue=s.queue_mb)
            service = previous | dict(capacity=s.capacity_mbps, slice_w=list(s.slice_w))
            progress = guard._number(apply("step_mission", service, dict(p=progress), dict(threshold=threshold)))
            if not 0 <= progress <= 1:
                raise ValueError("Out-of-bounds progress")
            # Same two-position shape as C4. The second, hidden position is
            # a synthetic boundary value, never another simulator observation.
            state = previous | dict(z=s.altitude_m, energy=s.energy_j, p=progress, aoi=0.)
            hidden = dict(r=480., queue=20., z=6500., energy=1_000_000., p=1., aoi=60.)
            vector = {k: [v, hidden[k]] for k, v in state.items()}
            sample = apply("filter_observation", vector, 0, [True, False], {})
            if type(sample) in (float, int):
                sample = [sample, sample]
            rate, _ = guard.mask_observation(sample, [True, False])
            if sample[1] != 0.:
                raise ValueError("Hidden field must be suppressed before publication")
            observed.append("1" if rate >= threshold else "0")
        results.append("".join(observed))
    return dict(paths=results)


def _worker(deadline):
    try:
        sandbox._restrict_worker()
        payload = transport._decode(sys.stdin.buffer.read(transport._LIMIT+1), deadline)
        result = _rollout(**payload)
        sys.stdout.buffer.write(transport._encode(result, deadline))
        sys.stdout.buffer.flush()
        return 0
    except TimeoutError:
        return transport._EXPIRED
    except Exception:
        # No candidate text or interpreter diagnostics cross the boundary.
        return 1


def _exchange(data, deadline, cwd):
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(TEMP=cwd, TMP=cwd, TMPDIR=cwd, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_THREAD_LIMIT="1")
    windows = sys.platform == "win32"
    executable = sys.executable
    if windows and sys.prefix != sys.base_prefix:
        executable = sys._base_executable
        env["__PYVENV_LAUNCHER__"] = sys.executable
    transport._remaining(deadline)
    proc = subprocess.Popen(
        [executable, "-I", "-B", str(_SCRIPT), "--worker", str(deadline)],
        shell=False, cwd=cwd, env=env, close_fds=True, start_new_session=not windows,
        creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
    )
    close_job = None
    try:
        if windows:
            close_job = transport._windows_job(proc)
        return transport._pipes(proc, data, deadline)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=.25)
        finally:
            if close_job:
                close_job()


def execute_branch(modules, program, catalog, *, eta=1.) -> tuple[str, ...]:
    """Return thresholded receiver outputs after 36 isolated slot evaluations.

    The caller must bind the head and extended source to their proof records.
    Running a branch (including a diagnostic test fault) confers no certificate.
    """
    from agents.branch_program import BranchProgram

    deadline = time.perf_counter_ns() + 3_000_000_000
    bw = _bandwidth(eta)
    _validate(modules)
    if type(program) is not BranchProgram:
        raise ValueError("Expected the typed finite branch head")
    paths = list(BranchProgram.model_validate(program).run(catalog))
    # The generated template has exactly one such check. Binding the
    # comparison by syntax avoids dependence on whitespace and quoting.
    bound = [n for n in ast.walk(ast.parse(modules["step_comm"]))
             if isinstance(n, ast.Compare) and ast.unparse(n.left) == "cfg['bw_mhz']"]
    if (len(bound) != 1 or not isinstance(bound[0].ops[0], ast.Eq)
            or not isinstance(bound[0].comparators[0], ast.Constant)
            or bound[0].comparators[0].value != bw):
        raise ValueError("Compiled and runtime bandwidths disagree")
    data = transport._encode(dict(modules=modules, paths=paths, eta=eta), deadline)
    base = Path(tempfile.gettempdir()).resolve()
    if base.is_relative_to(_SCRIPT.parents[1]):
        raise RuntimeError("Worker directory must be outside the project")
    try:
        with tempfile.TemporaryDirectory(dir=base, prefix="aero-phase3-") as cwd:
            answer = _exchange(data, deadline, cwd)
        if type(answer) is not dict or answer.keys() != {"paths"} or not _paths(answer["paths"]):
            raise RuntimeError("Invalid branch result")
        transport._remaining(deadline)
        return tuple(answer["paths"])
    except (TimeoutError, subprocess.TimeoutExpired):
        raise TimeoutError("Branch deadline expired") from None
    except (OSError, RuntimeError, ValueError, RecursionError):
        raise RuntimeError("Isolated branch execution failed") from None


if __name__ == "__main__":
    raise SystemExit(_worker(int(sys.argv[2])))
