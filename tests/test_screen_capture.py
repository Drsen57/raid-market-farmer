import unittest
import sys
import types
from unittest.mock import patch

import cv2
import numpy as np

from screen_capture import (
    CAPTURE_FPS,
    ScreenWindow,
    WindowCapture,
    WindowCaptureError,
    preferred_window_handle,
)


class FakeCaptureControl:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


class FakeWindowsCapture:
    def __init__(self, **options):
        self.options = options
        self.handlers = {}
        self.control = FakeCaptureControl()

    def event(self, handler):
        self.handlers[handler.__name__] = handler
        return handler

    def start_free_threaded(self):
        return self.control


class ScreenCaptureTests(unittest.TestCase):
    def test_raid_is_preferred_when_no_window_is_selected(self):
        windows = (
            ScreenWindow(1, "Visual Studio Code"),
            ScreenWindow(2, "Raid: Shadow Legends"),
            ScreenWindow(3, "RAID Ticket Browser"),
        )

        self.assertEqual(preferred_window_handle(windows), 2)

    def test_existing_selection_is_preserved(self):
        windows = (
            ScreenWindow(1, "Visual Studio Code"),
            ScreenWindow(2, "Raid: Shadow Legends"),
        )

        self.assertEqual(preferred_window_handle(windows, 1), 1)

    def test_raid_title_with_suffix_is_supported(self):
        windows = (ScreenWindow(2, "Raid: Shadow Legends (64-bit)"),)

        self.assertEqual(preferred_window_handle(windows), 2)

    def test_no_raid_window_leaves_selection_unset(self):
        windows = (ScreenWindow(3, "RAID Ticket Browser"),)

        self.assertIsNone(preferred_window_handle(windows))

    def make_capture(self):
        fake_module = types.SimpleNamespace(WindowsCapture=FakeWindowsCapture)
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch.dict(sys.modules, {"windows_capture": fake_module}),
        ):
            capture = WindowCapture(17)
        return capture

    def test_targets_selected_window_and_reads_latest_frame(self):
        capture = self.make_capture()
        source = np.zeros((2, 3, 4), dtype=np.uint8)
        source[:, :, 0] = 10
        source[:, :, 1] = 20
        source[:, :, 2] = 30
        callback = capture._capture.handlers["on_frame_arrived"]
        callback(types.SimpleNamespace(frame_buffer=source), capture._control)

        frame = capture.latest_frame()

        self.assertEqual(capture._capture.options["window_hwnd"], 17)
        self.assertEqual(frame.shape, (2, 3, 3))
        self.assertTrue(np.all(frame[:, :, 0] == 10))
        self.assertTrue(np.all(frame[:, :, 2] == 30))

    def test_capture_callback_copies_frame_before_source_is_reused(self):
        capture = self.make_capture()
        source = np.zeros((2, 3, 4), dtype=np.uint8)
        callback = capture._capture.handlers["on_frame_arrived"]
        callback(types.SimpleNamespace(frame_buffer=source), capture._control)
        source.fill(255)

        self.assertTrue(np.all(capture.latest_frame() == 0))

    def test_capture_callback_limits_frame_conversion_rate(self):
        capture = self.make_capture()
        callback = capture._capture.handlers["on_frame_arrived"]
        frames = [
            np.full((2, 3, 4), value, dtype=np.uint8)
            for value in (10, 20, 30)
        ]
        with patch(
            "screen_capture.monotonic",
            side_effect=(
                1.0,
                1.0 + 0.01,
                1.0 + 1 / CAPTURE_FPS + 0.001,
            ),
        ):
            for frame in frames:
                callback(
                    types.SimpleNamespace(frame_buffer=frame),
                    capture._control,
                )

        result = capture.latest_frame()
        self.assertTrue(np.all(result == 30))

    def test_stop_requests_capture_shutdown(self):
        capture = self.make_capture()

        capture.stop()

        self.assertTrue(capture._control.stopped)

    def test_capture_startup_errors_are_reported(self):
        class FailingWindowsCapture(FakeWindowsCapture):
            def start_free_threaded(self):
                raise Exception("capture API unavailable")

        fake_module = types.SimpleNamespace(WindowsCapture=FailingWindowsCapture)
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch.dict(sys.modules, {"windows_capture": fake_module}),
        ):
            with self.assertRaisesRegex(WindowCaptureError, "capture API unavailable"):
                WindowCapture(17)


if __name__ == "__main__":
    unittest.main()
