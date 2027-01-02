"""Offline Windows launcher checks. Never write to a user's desktop in tests."""
from io import BytesIO
import os
from pathlib import Path
import struct
import subprocess
from xml.etree import ElementTree

from PIL import Image
import pytest

from desktop_app.build_icon import build, ICON, SIZES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "desktop_app" / "launcher"


def test_six_png_layers(tmp_path):
    icon = tmp_path / "smoke.ico"
    build(icon)
    for path in (ICON, icon):
        payload = path.read_bytes()
        assert struct.unpack_from("<HHH", payload) == (0, 1, 6)
        for index, size in enumerate(SIZES):
            width, height, _, _, planes, depth, length, offset = struct.unpack_from(
                "<BBBBHHII", payload, 6 + 16 * index)
            assert (width or 256) == (height or 256) == size
            assert (planes, depth) == (1, 32)
            with Image.open(BytesIO(payload[offset:offset + length])) as frame:
                assert frame.format == "PNG" and frame.size == (size, size)
                assert frame.mode == "RGBA"
                assert frame.getchannel("A").getextrema() == (0, 255)
                frame.load()


def test_launchers_and_manifest():
    assert not (ROOT / "Launch_AeroWorld_Studio.vbs").exists()
    for name in ("Launch_AeroWorld_Studio", "Build_AeroWorld_Studio", "Create_Desktop_Shortcut"):
        data = (ROOT / (name + ".bat")).read_bytes()
        assert b"\r\n" in data and b"\n" not in data.replace(b"\r\n", b"")
    xml = ElementTree.parse(SOURCE / "app.manifest")
    assert xml.find(".//{*}dpiAwareness").text == "PerMonitorV2"
    assert xml.find(".//{*}dpiAware").text == "true/PM"
    assert xml.find(".//{*}requestedExecutionLevel").get("level") == "asInvoker"


@pytest.mark.skipif(os.name != "nt", reason="Windows GUI executable")
def test_build_and_diagnose_missing_environment(tmp_path):
    # Exercise the executable outside any checkout. The CLI must report a
    # missing runtime without a modal dialog or a fallback to a global python.
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    target = tmp_path / "AeroWorld Studio.exe"
    subprocess.run([compiler, "/nologo", "/optimize+", "/platform:x64", "/target:winexe",
                    f"/win32icon:{ICON}", f"/win32manifest:{SOURCE / 'app.manifest'}",
                    f"/out:{target}", SOURCE / "AeroWorldStudioLauncher.cs"], check=True, timeout=30)
    for path in (target, ROOT / "AeroWorld_Studio.exe"):
        if path != target and not path.is_file():
            continue
        data = path.read_bytes()
        pe = struct.unpack_from("<I", data, 0x3c)[0]
        assert data[pe:pe+4] == b"PE\0\0"
        assert struct.unpack_from("<H", data, pe+4)[0] == 0x8664
        optional = pe + 24
        assert struct.unpack_from("<H", data, optional)[0] == 0x20b
        assert struct.unpack_from("<H", data, optional+68)[0] == 2
        assert b"PerMonitorV2" in data and b"true/PM" in data
        assert b"\x89PNG\r\n" in data
    for flag in ("--self-test", "--console"):
        run = subprocess.run([target, flag], capture_output=True, encoding="utf-8", timeout=15)
        assert run.returncode == 2 and ".venv" in run.stderr and "python.exe" in run.stderr

    # Framework's Icon.ToBitmap can throw for PNG-backed ICOs. Instantiate the
    # real splash using the packaged icon, without displaying a test window.
    icon_copy = tmp_path / "desktop_app" / "assets" / ICON.name
    icon_copy.parent.mkdir(parents=True)
    icon_copy.write_bytes(ICON.read_bytes())
    probe = tmp_path / "SplashProbe.cs"
    probe.write_text("""
using System;
using System.Diagnostics;
using System.Threading;
class SplashProbe {
    [STAThread]
    static int Main() {
        using (var ready = new ManualResetEvent(true))
        using (var current = Process.GetCurrentProcess())
        using (var splash = new Splash(ready, "Probe", current))
            return splash.ClientSize.Width > 0 ? 0 : 1;
    }
}
""", encoding="utf-8")
    check = tmp_path / "SplashProbe.exe"
    subprocess.run([compiler, "/nologo", "/platform:x64", "/main:SplashProbe", f"/out:{check}",
                    SOURCE / "AeroWorldStudioLauncher.cs", probe], check=True, timeout=30)
    subprocess.run([check], check=True, timeout=15)
