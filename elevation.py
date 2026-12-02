from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from ctypes import wintypes


def is_admin() -> bool:
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    is_user_an_admin = shell32.IsUserAnAdmin
    is_user_an_admin.argtypes = ()
    is_user_an_admin.restype = wintypes.BOOL
    return bool(is_user_an_admin())


def launch_elevated() -> None:
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell_execute = shell32.ShellExecuteW
    shell_execute.argtypes = (
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    )
    shell_execute.restype = ctypes.c_void_p

    if getattr(sys, "frozen", False):
        executable = sys.executable
        arguments = subprocess.list2cmdline(sys.argv[1:])
    else:
        executable = sys.executable
        arguments = subprocess.list2cmdline(
            [str(Path(__file__).with_name("app.py")), *sys.argv[1:]]
        )

    result = shell_execute(
        None,
        "runas",
        executable,
        arguments,
        str(Path.cwd()),
        1,
    )
    if result is None or int(result) <= 32:
        error_code = int(result) if result is not None else ctypes.get_last_error()
        message = ctypes.FormatError(error_code).strip() if error_code else (
            "Windows could not start the elevated application."
        )
        raise OSError(error_code, message)


def show_elevation_error(error: OSError) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    message_box = user32.MessageBoxW
    message_box.argtypes = (
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.UINT,
    )
    message_box.restype = ctypes.c_int
    message_box(
        None,
        f"Raid Market Inspector could not start as administrator:\n{error}",
        "Administrator permission required",
        0x10,
    )
