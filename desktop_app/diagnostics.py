"""Local health checks and a bounded diagnostic trail. No network calls or files written."""
from collections import deque
import ctypes as ct
from datetime import datetime
import io
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock

from .engine_worker import ROOT, BENCH

_LOG = deque(maxlen=400)
_LOCK = Lock()
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(message):
    with _LOCK:
        _LOG.append(f"{datetime.now():%H:%M:%S}  {str(message).strip()[:1500]}")


def recent():
    with _LOCK:
        return "\n".join(reversed(_LOG))


class Journal(io.TextIOBase):
    @property
    def encoding(self):
        return "utf-8"

    def write(self, value):
        if value.strip():
            log(value)
        return len(value)


def ensure_streams():
    for key in ("stdout", "stderr"):
        if getattr(sys, key) is None:
            setattr(sys, key, Journal())


def _power():
    class Status(ct.Structure):
        _fields_ = [("ac", ct.c_byte), ("battery", ct.c_byte), ("charge", ct.c_byte),
                    ("saver", ct.c_byte), ("left", ct.c_uint), ("full", ct.c_uint)]

    status = Status()
    if not ct.windll.kernel32.GetSystemPowerStatus(ct.byref(status)):
        raise ct.WinError()
    ready, values = Event(), []

    @ct.WINFUNCTYPE(None, ct.c_uint, ct.c_void_p)
    def callback(mode, context):
        values.append(mode)
        ready.set()

    api = ct.WinDLL("powrprof.dll")
    handle = ct.c_void_p()
    if api.PowerRegisterForEffectivePowerModeNotifications(1, callback, None, ct.byref(handle)):
        raise OSError("系统未返回电源模式")
    try:
        if not ready.wait(5):
            raise TimeoutError("读取电源模式超时")
        detail = f"交流供电 {status.ac}  ·  节能 {status.saver}  ·  有效电源模式 {values[-1]}"
        if (status.ac, status.saver, values[-1]) != (1, 0, 2):
            raise RuntimeError(detail)
        return detail
    finally:
        api.PowerUnregisterFromEffectivePowerModeNotifications(handle)


def _shortcut():
    # IShellLinkW and IPersistFile. Only read stored fields, never resolve or launch the link.
    import uuid
    shell, ole = ct.windll.shell32, ct.windll.ole32
    desktop = ct.create_unicode_buffer(260)
    if shell.SHGetFolderPathW(None, 0x10, None, 0, desktop):
        raise OSError("无法读取桌面路径")
    path = Path(desktop.value) / "AeroWorld-Agent Studio.lnk"
    if not path.is_file():
        raise FileNotFoundError("请运行 Create_Desktop_Shortcut.bat")

    def guid(value):
        return ct.create_string_buffer(uuid.UUID(value).bytes_le)

    def invoke(obj, slot, types, *args):
        table = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
        call = ct.WINFUNCTYPE(ct.HRESULT, ct.c_void_p, *types)(table[slot])
        call(obj, *args)

    link, persist = ct.c_void_p(), ct.c_void_p()
    ct.oledll.ole32.CoInitialize(None)
    try:
        ptr, string, integer = ct.c_void_p, ct.c_wchar_p, ct.c_int
        ct.oledll.ole32.CoCreateInstance(guid("00021401-0000-0000-C000-000000000046"), None, 1,
                                        guid("000214F9-0000-0000-C000-000000000046"), ct.byref(link))
        invoke(link, 0, (ptr, ptr), guid("0000010b-0000-0000-C000-000000000046"), ct.byref(persist))
        invoke(persist, 5, (string, integer), str(path), 0)
        buf, icon_id = ct.create_unicode_buffer(32768), integer()
        def read(slot, extra=(), *args):
            buf.value = ""
            invoke(link, slot, (string, integer, *extra), buf, len(buf), *args)
            return buf.value
        exe = read(3, (ptr, integer), None, 4)
        cwd, args = read(8), read(10)
        icon = read(16, (ptr,), ct.byref(icon_id))
        index = str(icon_id.value)
        if args:
            raise ValueError("快捷方式含有额外参数")
    finally:
        for obj in (persist, link):
            if obj:
                invoke(obj, 2, ())
        ole.CoUninitialize()
    if (Path(exe) != ROOT / "AeroWorld_Studio.exe" or Path(cwd) != ROOT or not Path(exe).is_file()
            or Path(icon) != ROOT / "desktop_app/assets/aeroworld.ico" or index != "0"
            or not Path(icon).is_file()):
        raise ValueError("桌面入口未指向本目录，请重新创建快捷方式")
    return "目标程序、工作目录和图标均与本机安装一致"


def _manifest():
    from truth_bench import SCENARIO_DIR
    from .scenarios import prospective_scenes
    names = [p.name[:3] for p in SCENARIO_DIR.glob("*.yaml") if p.stat().st_size]
    extra = prospective_scenes()
    if len(set(names)) != 20 or len(extra) != 12:
        raise ValueError("场景目录不完整")
    return f"{len(names)} 个基础场景，{len(extra)} 个扩展场景"


def _gpu():
    from .engine_worker import nvml
    with nvml() as used:
        return f"{used.name}  ·  显存容量 {used.total/2**30:.1f} GiB"


def adapter():
    """Inspect installed display driver metadata; NVML runs only in the deep check."""
    import winreg
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as drivers:
        for i in range(winreg.QueryInfoKey(drivers)[0]):
            key = winreg.EnumKey(drivers, i)
            if key.isdigit():
                try:
                    with winreg.OpenKey(drivers, key) as device:
                        name = winreg.QueryValueEx(device, "DriverDesc")[0]
                        size = winreg.QueryValueEx(device, "HardwareInformation.qwMemorySize")[0]
                        if "NVIDIA" in name and isinstance(size, int) and size:
                            return f"{name}  ·  驱动登记 {size/2**30:.1f} GiB"
                except OSError:
                    continue
    raise OSError("未发现 NVIDIA 显卡登记，可用 CPU 或运行健康自检")


def readiness():
    import platform
    from importlib.metadata import version
    for name, check in (
        ("解释器", lambda: f"Python {platform.python_version()} · {64 if sys.maxsize > 2**32 else 32} bit"),
        ("符号引擎", lambda: f"Z3 Solver {version('z3-solver')} · 软件包版本"),
        ("电源", _power), ("运行设备", adapter), ("桌面入口", _shortcut), ("场景清单", _manifest)
    ):
        try:
            detail = "OK · " + check()
        except Exception as exc:
            detail = f"检查 · {exc}"
        log(f"{name}  {detail}")
        yield name, detail


def gate():
    interpreter = Path(sys.executable).with_name("python.exe") if os.name == "nt" else sys.executable
    result = subprocess.run([interpreter, "-B", "-m", "scripts.smoke"], cwd=ROOT,
                            timeout=90, capture_output=True, creationflags=_FLAGS)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace")[-600:])
    return {"冒烟测试": "OK · " + result.stdout.decode("utf-8", "replace").strip()}
