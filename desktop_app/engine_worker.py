"""Private local pipes keep the certified interpreter on its required main thread."""
from __future__ import annotations

from base64 import b64decode, b64encode
from contextlib import contextmanager, closing
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter_ns

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "benchmarks"


def sealed_bytes(path):
    """Read only the selected artifact with a matching entry in its local manifest."""
    manifest = path.with_name("SHA256SUMS.txt")
    table = dict(line.split("  ", 1)[::-1] for line in manifest.read_text("utf-8").splitlines() if line)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != table.get(path.name):
        raise ValueError(f"文件与本地清单不一致 · {path.name}")
    return raw


def read_sealed(path):
    return json.loads(sealed_bytes(path))


@contextmanager
def nvml():
    """Query Windows driver telemetry without starting a CUDA context."""
    class Memory(ct.Structure):
        _fields_ = [(name, ct.c_ulonglong) for name in ("total", "free", "used")]

    def check(status):
        if status:
            raise RuntimeError(f"NVML {status}")

    api = ct.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
    check(api.nvmlInit_v2())
    try:
        device, memory = ct.c_void_p(), Memory()
        check(api.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)))

        def used():
            check(api.nvmlDeviceGetMemoryInfo(device, ct.byref(memory)))
            return memory.used

        name = ct.create_string_buffer(128)
        check(api.nvmlDeviceGetName(device, name, len(name)))
        used()
        used.name, used.total = name.value.decode("utf-8", "replace"), memory.total
        yield used
    finally:
        check(api.nvmlShutdown())


@contextmanager
def _guard():
    """Fail closed on memory pressure or lost telemetry in the generation process."""
    import psutil

    current = psutil.Process(int(os.environ["AEROWORLD_STUDIO_PID"]))
    finished = threading.Event()
    with nvml() as used:
        def sample():
            tree = [current, *current.children(recursive=True)]
            rss = 0
            for p in tree:
                try:
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            if rss > 8_000_000_000 or used() > 9_000_000_000:
                raise MemoryError("本地推理达到内存保护上限")

        def watch():
            while not finished.wait(.025):
                try:
                    sample()
                except Exception:
                    os._exit(70)

        sample()
        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield
            sample()
        finally:
            finished.set()
            thread.join()


def model_source():
    from agents.records import digest
    from agents.v3 import synthesis

    archive = BENCH / "v3_mpc/scaling_32_64_128.json"
    if archive.is_file():
        return read_sealed(archive)["source"]
    slots = dict(draw=82, eta_bw=1., service=.93, prop=3, queue_cost=38, loss=.05,
                 delivery=.7, buffer_cap=20., burst_alpha=0., stale_weight=0.)
    draft = synthesis.compile_slots(json.dumps(slots))
    update = {k: slots[k] for k in synthesis.fields(repair=True)}
    model = synthesis.compile_slots(json.dumps(update), parent=draft, draw=slots["draw"])
    return dict(model, selected=digest(model["modules"]))


def _metrics(state):
    return [float(state["flow_rate_mbps"].sum()), float(state["queue_mb"].sum()),
            float(state["flow_aoi_s"].mean()), float(state["dag_progress"].mean() * 100)]


_TASK = threading.local()


@contextmanager
def task_scope(cancel):
    _TASK.cancel = cancel
    try:
        yield
    finally:
        _TASK.cancel = None


def checkpoint():
    token = getattr(_TASK, "cancel", None)
    if token and token.is_set():
        raise InterruptedError("任务已取消")


_WORKERS = set()
_LOCK = threading.RLock()


class _Worker:
    """Own a private process tree, including verifiers spawned during warm-up.

    Workers wait on stdin before they can start a verifier. Attach the job
    before sending the first byte. The caller that opened the pipe remains
    responsible for closing the streams and reaping the actual Popen.
    """
    def __init__(self, proc):
        self.proc, self.job, self.stopping = proc, None, False
        if os.name == "nt":
            self.api = ct.WinDLL("kernel32")
            self.api.CreateJobObjectW.restype = ct.c_void_p
            handle = ct.c_void_p(self.api.CreateJobObjectW(None, None))
            if handle:
                if self.api.AssignProcessToJobObject(handle, ct.c_void_p(int(proc._handle))):
                    self.job = handle
                else:
                    # A host job may disallow nesting. Keep a portable fallback.
                    self.api.CloseHandle(handle)
        with _LOCK:
            _WORKERS.add(self)

    def stop(self):
        """Signal termination only. Never wait while another lane is alive."""
        with _LOCK:
            if self not in _WORKERS or self.stopping:
                return
            self.stopping = True
            if self.job and self.api.TerminateJobObject(self.job, 1):
                return
            if self.proc.poll() is not None:
                return
            import psutil
            try:
                parent = psutil.Process(self.proc.pid)
                children = parent.children(recursive=True)
            except psutil.NoSuchProcess:
                return
            for proc in [parent, *children]:
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass

    def close(self):
        with _LOCK:
            self.stop()
            _WORKERS.discard(self)
            if self.job:
                self.api.CloseHandle(self.job)
                self.job = None


def stop_workers():
    """Interrupt all active reads before the Studio joins its page executors."""
    with _LOCK:
        for worker in _WORKERS:
            worker.stop()


def _interpreter(env):
    """Reproduce CPython's Windows venv redirector without a waiting process."""
    executable = Path(sys.executable)
    if executable.name.lower() == "pythonw.exe":
        executable = executable.with_name("python.exe")
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        base = Path(getattr(sys, "_base_executable", "") or "")
        if base.name.lower() == "pythonw.exe":
            base = base.with_name("python.exe")
        if base.is_file() and base != executable:
            env["__PYVENV_LAUNCHER__"] = str(executable)
            return str(base)
    return str(executable)


def _benchmark():
    """Speed comparison on identical inputs; include isolation and transport in interpreter time."""
    from agents.v3.compiled_runtime import CompiledRuntime
    from agents.v3.slot_worker import isolated
    from eval_suite import candidates, panel
    from truth_bench import SCENARIO_DIR

    case = yaml.safe_load(next(SCENARIO_DIR.glob("A01_*.yaml")).read_bytes())
    old, cfg = panel.start(case, 42)
    program = model_source()
    with isolated():
        runtime = CompiledRuntime(program)
        reference = candidates.Candidate(program["modules"])
        interpreted_ns = compiled_ns = 0
        for t in range(1, 4):
            action = panel.action_at(cfg, t)
            start = perf_counter_ns()
            computed = runtime.step(old, action, cfg)
            compiled_ns += perf_counter_ns() - start
            start = perf_counter_ns()
            expected = reference.step(old, action, cfg)
            interpreted_ns += perf_counter_ns() - start
            for key in panel.STATE:
                np.testing.assert_allclose(computed[key], expected[key], atol=1.e-12, rtol=0.)
            old = computed
    return interpreted_ns / compiled_ns


@contextmanager
def _child(module="desktop_app.engine_worker"):
    # DETACHED_PROCESS with explicit pipes needs no per-worker console host.
    flags = 0x00000008 if os.name == "nt" else 0
    env = dict(os.environ, AEROWORLD_STUDIO_PID=str(os.getpid()))
    args = ["-B", "-m", module]
    if module == "desktop_app.patch_worker":
        args = ["-I", "-B", str(ROOT / "desktop_app/patch_worker.py")]
        env = {k: v for k, v in env.items() if k.upper() in {"WINDIR", "SYSTEMROOT", "TEMP", "TMP"}}
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [_interpreter(env), *args]
    with subprocess.Popen(cmd, env=env,
                          cwd=ROOT, creationflags=flags, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        if module == "desktop_app.patch_worker" and os.name == "nt":
            # The model host is already outside the four neural CPUs. Also
            # set the child mask explicitly before issuing any proof request.
            import psutil
            mask = psutil.Process().cpu_affinity()
            try:
                child = psutil.Process(proc.pid)
                child.cpu_affinity(mask)
                if set(child.cpu_affinity()) != set(mask):
                    raise RuntimeError("Unexpected proof worker CPU affinity")
            except BaseException:
                proc.kill()
                raise
        worker = _Worker(proc)

        def exchange(command, **options):
            payload = json.dumps([command, options], allow_nan=False).encode("ascii")
            stop = threading.Event()
            token = getattr(_TASK, "cancel", None)
            timeout = 3. if command in ("verify", "certify") else 180.

            def watchdog():
                deadline = perf_counter_ns() + timeout * 1e9
                while not stop.wait(.05):
                    if (token and token.is_set()) or perf_counter_ns() > deadline:
                        worker.stop()
                        return

            thread = threading.Thread(target=watchdog, daemon=True)
            thread.start()
            try:
                proc.stdin.write(payload + b"\n")
                proc.stdin.flush()
                line = proc.stdout.readline(32*1024*1024)
                if line and not line.endswith(b"\n"):
                    worker.stop()
                    raise ValueError("Oversized or truncated response")
            finally:
                stop.set()
                thread.join()
            checkpoint()
            if not line:
                raise RuntimeError(f"离线进程中止（{proc.wait()}），请检查环境或内存限制。")
            response = json.loads(line)
            if "error" in response:
                raise RuntimeError(response["error"])
            return response["result"]

        exchange.stop = worker.stop
        try:
            yield exchange
        finally:
            worker.close()


def request(command, **options):
    with _child() as exchange:
        return exchange(command, **options)


class Session:
    """One page per pipe. Certificates remain local to the evaluator process."""
    def __init__(self, module="desktop_app.engine_worker"):
        self.module = module
        self.channel = None

    def request(self, command, **options):
        checkpoint()
        if self.channel is None:
            context = _child(self.module)
            self.exchange = context.__enter__()
            self.channel = context
        try:
            return self.exchange(command, **options)
        except BaseException:
            # Discard only this pipe. Cancelling a request must not shut down
            # the TwinSession pool needed by the next scenario.
            Session.close(self)
            raise

    def close(self):
        if self.channel is not None:
            channel, self.channel = self.channel, None
            channel.__exit__(None, None, None)

    def stop(self):
        if self.channel is not None:
            self.exchange.stop()


_FIELDS = {"pos": 3, "vel": 3, "energy": 1, "clearance": 1, "alive": 1, "peaks": 3}


def _columns(batch):
    """Fixed-width numeric lanes. Only JSON scalars, bytes and lists on the wire."""
    rows = batch["frames"]
    n = len(rows[0]["alive"])
    packed = batch["columns"] = {"size": n}
    for key, width in _FIELDS.items():
        dtype = "?" if key == "alive" else "<f8"
        a = np.stack([r.pop(key) for r in rows], dtype=dtype, casting="safe")
        if a.shape != ((50, n, width) if width > 1 else (50, n)) or not np.isfinite(a).all():
            raise ValueError("Invalid trajectory field " + key)
        packed[key] = b64encode(a.tobytes()).decode("ascii")
    return batch


def _restore(batch):
    packed = batch.pop("columns")
    n = packed.pop("size")
    if n not in (32, 48, 64, 96, 128) or packed.keys() != _FIELDS.keys():
        raise ValueError("Unexpected node layout")
    for key, width in _FIELDS.items():
        raw = b64decode(packed[key], validate=True)
        a = np.frombuffer(raw, dtype="?" if key == "alive" else "<f8")
        values = a.reshape((50, n, width) if width > 1 else (50, n))
        for frame, vec in zip(batch["frames"], values, strict=True):
            frame[key] = vec


class TwinSession(Session):
    """Parallel CPU lanes share a scenario identifier, seed and public action clock only."""

    def __init__(self):
        super().__init__()
        from .engine_controls import has_b5
        self.lanes = {"physical": Session()}
        if has_b5():
            self.lanes["neural"] = Session()
        self.pool = ThreadPoolExecutor(len(self.lanes), thread_name_prefix="studio-model")
        self.prepared = False
        self.warmup = None

    def prepare(self):
        """Start engines, validate code and load weights without a scenario or seed."""
        if not self.prepared:
            start = perf_counter_ns()
            self.request("prepare")
            if self.warmup is None:
                self.warmup = (perf_counter_ns() - start) / 1.e9
            self.prepared = True

    def request(self, command, **options):
        if command not in ("trajectory", "prepare"):
            return super().request(command, **options)
        if command == "trajectory":
            self.prepare()
        token = getattr(_TASK, "cancel", None)

        def forecast(name, lane):
            with task_scope(token):
                if command == "prepare":
                    return lane.request("prepare", lane=name)
                return lane.request(name, **options)

        jobs = [self.pool.submit(forecast, name, lane) for name, lane in self.lanes.items()]
        try:
            result = super().request(command, split=True, **options)
            if command == "trajectory":
                self.elapsed = {"physics_and_model": result["elapsed"]}
                _restore(result)
            for name, job in zip(self.lanes, jobs, strict=True):
                other = job.result()
                if command == "trajectory":
                    self.elapsed[name] = other["elapsed"]
                    result["elapsed"] = max(result["elapsed"], other["elapsed"])
                    for frame, extra in zip(result["frames"], other["frames"], strict=True):
                        frame.update(extra)
        except BaseException:
            self.prepared = False
            for job in jobs:
                if not job.cancel():
                    job.exception()
            raise
        return result

    def close(self):
        self.stop()
        for lane in self.lanes.values():
            lane.stop()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.prepared = False
        try:
            super().close()
        finally:
            for lane in self.lanes.values():
                lane.close()


class Twin:
    """Compute a full episode in one transaction. Seeking only reads local frames."""
    def __init__(self, scenario="A01", seed=42, bandwidth=None, interference=None, *, session=None):
        self.options = dict(scenario=scenario, seed=seed, bandwidth=bandwidth, interference=interference)
        self.session = session
        self.frames = None
        self.cursor = 0

    def load(self):
        if self.frames is None:
            if self.session is None:
                with closing(TwinSession()) as session:
                    result = session.request("trajectory", **self.options)
            else:
                result = self.session.request("trajectory", **self.options)
            terrain = tuple(np.asarray(a) for a in result["terrain"])
            self.jam_windows = tuple(map(tuple, result["jam_windows"]))
            self.elapsed = result["elapsed"]
            self.frames = result["frames"]
            if [r["t"] for r in self.frames] != list(range(1, 51)):
                raise RuntimeError("轨迹不完整")
            for frame in self.frames:
                for name in ("pos", "vel", "energy", "clearance", "alive", "peaks"):
                    frame[name] = np.asarray(frame[name])
                frame["terrain"] = terrain
        return self.frames

    def step(self):
        if self.cursor >= 50:
            raise StopIteration
        frame = self.load()[self.cursor]
        self.cursor += 1
        return frame

    def close(self):
        self.cursor = 50
        self.frames = None


def _main():
    def offline(event, _args):
        if event in {"socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
                     "socket.gethostbyname"}:
            raise PermissionError("离线模式禁止网络访问")

    sys.addaudithook(offline)
    from .certification import RadioEdits
    with closing(RadioEdits()) as edits:
        _serve(edits)


def _serve(edits):
    for line in sys.stdin.buffer:
        try:
            command, options = json.loads(line)
            if command == "prepare":
                from .affinity import bind_worker, cpu_sets
                lane = options.get("lane", "model")
                partition = cpu_sets()
                # Allow parallel proofs to use all non-neural CPUs, then pin
                # the model host to its own subset for the entire rollout.
                bind_worker("patch" if lane == "model" else lane, partition=partition)
                from eval_suite import panel
                from . import telemetry
                if options.get("lane") == "neural":
                    import torch
                    torch.set_num_threads(min(4, os.cpu_count() or 1))
                    from .fast_neural import prepare
                    net = telemetry.neural()
                    if net is None:
                        raise FileNotFoundError("B5")
                    prepare(net)
                elif options.get("lane") == "physical":
                    from baselines import b6_static_physics
                else:
                    edits.prepare()
                    bind_worker("model", partition=partition)
                value = True
            elif command in ("trajectory", "compare"):
                from .telemetry import trajectory
                split = options.get("split", False)
                value = trajectory(**options, compare=command == "compare",
                                   edits=edits if split else None)
                if command == "compare":
                    value = value["frames"]
                elif split:
                    value = _columns(value)
            elif command == "physical":
                from .telemetry import physical_trajectory
                value = physical_trajectory(**options)
            elif command == "neural":
                from .telemetry import neural_trajectory
                import torch
                # Only this separate display process is multi-threaded. The relay
                # measurement path keeps its own single-threaded B5 adapter.
                torch.set_num_threads(min(4, os.cpu_count() or 1))
                value = neural_trajectory(**options)
            elif command == "evolve":
                from .engine_controls import evolve
                value = [dict(t=r["t"], y=np.asarray(r["observed"]).tolist(),
                              point=np.asarray(r["issued"]).tolist(), dispatch=bool(r["dispatch"]),
                              switch=bool(r["switch"])) for r in evolve(**options)]
            elif command == "repair":
                from .engine_rules import repair_trace
                value = list(repair_trace(**options))
            elif command == "export_chart":
                from .exports import chart_bytes
                value = b64encode(chart_bytes(**options)).decode("ascii")
            elif command == "gate":
                from .diagnostics import gate
                value = gate()
            elif command == "health":
                from .engine import health
                from .diagnostics import _gpu
                value = health()
                try:
                    value["NVML"] = "OK · " + _gpu()
                except (OSError, AttributeError, RuntimeError) as exc:
                    value["NVML"] = f"检查 · {exc}"
            elif command == "start_race":
                from .engine_controls import race
                active = race(**options)
                item = next(active)
                value = dict(t=item["t"], rows=item["rows"])
            elif command == "next_slot":
                item = next(active)
                value = dict(t=item["t"], rows=item["rows"])
            elif command == "benchmark":
                value = _benchmark()
            elif command == "generate":
                with _guard():
                    from .engine_rules import _generate
                    value = _generate(**options)
            else:
                raise ValueError("未知离线请求")
            reply = json.dumps({"result": value}, allow_nan=False)
        except Exception as exc:
            reply = json.dumps({"error": f"{type(exc).__name__} · {exc}"})
        print(reply, flush=True)


if __name__ == "__main__":
    _main()
