"""UNTESTED against the real game: environment checks for the `check` command.

Reports OS, Python, whether the optional packages import, the screen size seen by mss, the
Windows DPI scale, and runs a 1 s F12 listener self-test. It never creates a KeyController and
never sends keys. Exit code 0 when everything needed is present, 1 otherwise.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
import time
from typing import Callable

ADVICE = (
    "Advice before any live run:\n"
    "  - Use windowed or borderless fullscreen at 1280x720, and keep it that size.\n"
    "  - Keep the minimap at a fixed size and position; calibrate again if you change either.\n"
    "  - Offline / time-attack play only. Automating online play likely violates the ToS.\n"
)


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _dpi_scale_windows() -> float | None:
    """Windows display scale (1.0 = 100 %). None on other systems or on error."""
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))   # per-monitor v2
        except Exception:
            pass
        dpi = user32.GetDpiForSystem()
        return dpi / 96.0
    except Exception:
        return None


def _screen_size() -> tuple[int, int] | None:
    if not _has("mss"):
        return None
    try:
        import mss
        with mss.mss() as sct:
            mon = sct.monitors[1]
            return int(mon["width"]), int(mon["height"])
    except Exception:
        return None


def _f12_self_test(seconds: float = 1.0) -> tuple[bool, bool]:
    """Start a pynput listener for `seconds`. Returns (started, F12 seen during the test)."""
    try:
        from pynput import keyboard
    except ImportError:
        return False, False
    seen: list[bool] = []
    target = keyboard.Key.f12

    def on_press(key):
        if key == target:
            seen.append(True)

    try:
        listener = keyboard.Listener(on_press=on_press)
        listener.daemon = True
        listener.start()
    except Exception:
        return False, False
    time.sleep(seconds)
    try:
        listener.stop()
    except Exception:
        pass
    return True, bool(seen)


def run_checks(out: Callable[[str], None] = print, *, listener_test: bool = True) -> int:
    problems: list[str] = []
    warnings: list[str] = []

    out("kartbot real-game adapter: environment check (sends no keys)")
    out(f"  OS: {platform.system()} {platform.release()} ({platform.machine()})")
    py = sys.version_info
    out(f"  Python: {py.major}.{py.minor}.{py.micro}")
    if py < (3, 11):
        problems.append("Python 3.11 or newer is required")

    for mod, needed in (("numpy", True), ("matplotlib", True), ("mss", True),
                        ("pynput", True), ("pydirectinput", sys.platform.startswith("win"))):
        ok = _has(mod)
        if needed:
            out(f"  import {mod}: {'ok' if ok else 'MISSING'}")
            if not ok:
                if mod in ("mss", "pynput"):
                    problems.append(f"{mod} is missing: pip install -e \".[real]\"")
                else:
                    problems.append(f"{mod} is missing")
        else:
            out(f"  import {mod}: not needed on this OS")

    size = _screen_size()
    if size is None:
        out("  screen size: unknown (mss not importable or no display)")
    else:
        out(f"  screen size (primary monitor): {size[0]}x{size[1]}")

    scale = _dpi_scale_windows()
    if scale is None:
        out("  DPI scale: not Windows or not readable")
    else:
        out(f"  DPI scale: {scale * 100:.0f} %")
        if abs(scale - 1.0) > 1e-6:
            warnings.append("DPI scale is not 100 %: mss coordinates can be offset; "
                            "set the display scale to 100 % and calibrate again")

    if listener_test and _has("pynput"):
        out("  F12 listener self-test: listening for 1 s (press F12 now to test it)")
        started, seen = _f12_self_test(1.0)
        if not started:
            problems.append("the F12 listener did not start; live runs will be refused")
        else:
            out(f"  F12 listener: started; F12 seen during the test: {'yes' if seen else 'no'}")
    elif listener_test:
        out("  F12 listener self-test: skipped (pynput not installed)")
    else:
        out("  F12 listener self-test: skipped (--no-listener)")

    out("")
    out(ADVICE)
    for w in warnings:
        out(f"WARNING: {w}")
    for p in problems:
        out(f"PROBLEM: {p}")
    if problems:
        out("check: FAILED")
        return 1
    out("check: ok")
    return 0
