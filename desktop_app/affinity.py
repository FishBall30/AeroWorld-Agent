"""Optional Windows core placement for independent simulation processes."""
import sys


def _core_sets():
    """Windows single-group hybrid CPUs only. Respect the caller's affinity."""
    import ctypes as ct
    import psutil

    allowed = psutil.Process().cpu_affinity()
    query = ct.WinDLL("kernel32").GetSystemCpuSetInformation
    length = ct.c_ulong()
    query(None, 0, ct.byref(length), None, 0)
    if not length.value:
        return [], [], []
    buffer = ct.create_string_buffer(length.value)
    if not query(buffer, length, ct.byref(length), None, 0):
        return [], [], []
    data = buffer.raw
    offset = 0
    classes = {}
    while offset + 20 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], "little")
        if size < 20 or offset + size > len(data):
            return [], [], []
        if not any(data[offset + 4:offset + 8]):  # CpuSetInformation
            if any(data[offset + 12:offset + 14]):  # multiple processor groups
                return [], [], []
            cpu = data[offset + 14]
            if cpu in allowed:
                classes[cpu] = data[offset + 18]
        offset += size
    if len(set(classes.values())) < 2:
        return [], [], []
    fastest = max(classes.values())
    preferred = sorted(i for i in classes if classes[i] == fastest)
    if len(preferred) < 6:
        return [], [], []
    return preferred[:4], preferred[4:], [i for i in allowed if i not in preferred]


def cpu_sets():
    """Return neural cores, other high performance cores and remaining cores.

    Three empty lists mean the operating system should select the cores.
    """
    if sys.platform != "win32":
        return [], [], []
    import psutil
    try:
        return _core_sets()
    except (AttributeError, OSError, ValueError, psutil.Error):
        return [], [], []


def lane_cpus(lane, partition):
    """Use a single topology snapshot, taken before narrowing any worker."""
    neural, other, efficient = partition
    split = len(other) // 2
    if lane == "patch":
        return other + efficient if neural else []
    if lane not in {"neural", "physical", "model"}:
        raise ValueError("Unknown simulation worker")
    return {"neural": neural, "physical": other[:split], "model": other[split:]}[lane]


def bind_worker(lane="neural", *, partition=None):
    """Apply affinity to this worker only. Return the selected CPUs or []."""
    chosen = lane_cpus(lane, cpu_sets() if partition is None else partition)
    if not chosen:
        return []
    import psutil
    caller = psutil.Process()
    caller.cpu_affinity(chosen)
    if set(caller.cpu_affinity()) != set(chosen):
        raise RuntimeError("Unexpected worker CPU affinity")
    try:
        if sys.platform == "win32":
            # Interactive computation runs in windowless processes. Request
            # normal execution speed for its lifetime (no power-plan change).
            caller.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
            import ctypes as ct
            api = ct.WinDLL("kernel32")
            api.GetCurrentProcess.restype = ct.c_void_p
            policy = (ct.c_uint32 * 3)(1, 1, 0)
            api.SetProcessInformation(ct.c_void_p(api.GetCurrentProcess()), 4,
                                      ct.byref(policy), ct.sizeof(policy))
    except (AttributeError, OSError, ValueError, psutil.Error):
        pass  # A priority hint is optional. Isolation above is not.
    return chosen
