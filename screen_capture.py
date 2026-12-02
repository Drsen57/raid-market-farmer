from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import monotonic

import cv2
import numpy as np

APP_WINDOW_TITLE = "Raid Market Inspector"
CAPTURE_FPS = 15


@dataclass(frozen=True)
class ScreenWindow:
    handle: int
    title: str


def preferred_window_handle(
    windows: tuple[ScreenWindow, ...], current_handle: int | None = None
) -> int | None:
    if current_handle is not None and any(
        window.handle == current_handle for window in windows
    ):
        return current_handle

    raid_titles = [
        window
        for window in windows
        if window.title.casefold() == "raid: shadow legends"
    ]
    if not raid_titles:
        raid_titles = [
            window
            for window in windows
            if window.title.casefold().startswith("raid: shadow legends ")
        ]
    return raid_titles[0].handle if raid_titles else None


def list_visible_windows() -> tuple[ScreenWindow, ...]:
    import win32gui

    windows: list[ScreenWindow] = []

    def collect_window(handle: int, _: object) -> bool:
        if not win32gui.IsWindowVisible(handle):
            return True

        title = win32gui.GetWindowText(handle).strip()
        if not title or title == APP_WINDOW_TITLE:
            return True

        left, top, right, bottom = win32gui.GetWindowRect(handle)
        if right <= left or bottom <= top:
            return True

        windows.append(ScreenWindow(handle=handle, title=title))
        return True

    win32gui.EnumWindows(collect_window, None)
    return tuple(sorted(windows, key=lambda window: window.title.casefold()))


class WindowCaptureError(RuntimeError):
    pass


class WindowCapture:
    def __init__(self, handle: int) -> None:
        import win32gui
        from windows_capture import WindowsCapture

        if not win32gui.IsWindow(handle) or not win32gui.IsWindowVisible(handle):
            raise RuntimeError("The selected window is no longer visible.")

        self._lock = Lock()
        self._latest_frame: np.ndarray | None = None
        self._closed = False
        self._error: Exception | None = None
        self._last_frame_time = 0.0
        try:
            self._capture = WindowsCapture(
                cursor_capture=None,
                draw_border=None,
                window_hwnd=handle,
            )

            @self._capture.event
            def on_frame_arrived(frame, capture_control) -> None:
                now = monotonic()
                with self._lock:
                    if now - self._last_frame_time < 1 / CAPTURE_FPS:
                        return
                    self._last_frame_time = now

                try:
                    image = cv2.cvtColor(
                        frame.frame_buffer, cv2.COLOR_BGRA2BGR
                    ).copy()
                except (cv2.error, ValueError) as error:
                    with self._lock:
                        self._error = error
                    capture_control.stop()
                    return

                with self._lock:
                    self._latest_frame = image

            @self._capture.event
            def on_closed() -> None:
                with self._lock:
                    self._closed = True

            self._control = self._capture.start_free_threaded()
        except Exception as error:
            raise WindowCaptureError(
                f"Windows Graphics Capture could not start: {error}"
            ) from error

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._error is not None:
                raise RuntimeError(f"Window frame conversion failed: {self._error}")
            if self._closed:
                raise RuntimeError("The selected window closed during capture.")
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def stop(self) -> None:
        self._control.stop()
