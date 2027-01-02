"""Launch the local desktop client. No browser, server or external service."""
import os

import argparse
import ctypes
import sys


def offline(event, args):
    if event in {"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg",
                 "socket.getaddrinfo", "socket.gethostbyname"}:
        raise PermissionError("Studio is offline")


def main():
    # GUI launches can have no standard handles. Log in memory before imports.
    from .diagnostics import ensure_streams
    ensure_streams()
    import multiprocessing
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Render and capture all six views")
    parser.add_argument("--console", action="store_true", help="Run the interactive diagnostics console")
    options = parser.parse_args()
    sys.addaudithook(offline)
    if os.name == "nt":
        from .win_ready import enable_dpi
        enable_dpi()
    try:
        from desktop_app.studio import launch
        launch(options.self_test)
    except Exception as exc:
        if os.name == "nt" and not options.self_test and not os.getenv("AW_STUDIO_READY"):
            ctypes.windll.user32.MessageBoxW(None, str(exc), "AeroWorld-Agent Studio", 16)
        raise


if __name__ == "__main__":
    main()
