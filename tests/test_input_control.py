import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import input_control
from input_control import (
    WindowClickError,
    click_window_client_point,
)


class InputControlTests(unittest.TestCase):
    def valid_window_patches(self):
        return (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 600)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 900, 700)),
            patch("win32gui.ClientToScreen", return_value=(500, 400)),
            patch("win32gui.ScreenToClient", return_value=(400, 300)),
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.BringWindowToTop"),
            patch("win32gui.GetForegroundWindow", return_value=17),
            patch("win32api.GetSystemMetrics", side_effect=[0, 0, 1920, 1080]),
            patch("input_control.sleep"),
        )

    def test_positions_then_sends_exactly_one_target_click(self):
        with ExitStack() as stack:
            for patcher in self.valid_window_patches():
                stack.enter_context(patcher)
            bring_to_top = stack.enter_context(
                patch("win32gui.BringWindowToTop")
            )
            position_cursor = stack.enter_context(
                patch("input_control._position_cursor")
            )
            verify_cursor = stack.enter_context(
                patch("input_control._verify_cursor_position")
            )
            post_click = stack.enter_context(
                patch("input_control._post_left_click")
            )
            screen_point = click_window_client_point(
                17, (800, 600), (400, 300)
            )

        self.assertEqual(screen_point, (500, 400))
        position_cursor.assert_called_once_with((500, 400), (0, 0, 1920, 1080))
        verify_cursor.assert_called_once_with((500, 400))
        post_click.assert_called_once_with(17, (400, 300))
        bring_to_top.assert_not_called()

    def test_posts_mouse_move_press_and_release_to_client(self):
        with (
            patch("win32gui.PostMessage") as post_message,
            patch("input_control.sleep") as wait,
        ):
            input_control._post_left_click(17, (400, 300))

        self.assertEqual(
            post_message.call_args_list,
            [
                unittest.mock.call(17, 0x0200, 0, (300 << 16) | 400),
                unittest.mock.call(17, 0x0201, 0x0001, (300 << 16) | 400),
                unittest.mock.call(17, 0x0202, 0, (300 << 16) | 400),
            ],
        )
        wait.assert_called_once_with(0.05)

    def test_physical_mouse_click_sends_button_press_and_release(self):
        with (
            patch("win32api.mouse_event") as mouse_event,
            patch("input_control.sleep") as wait,
        ):
            input_control._send_physical_left_click()

        self.assertEqual(
            mouse_event.call_args_list,
            [
                unittest.mock.call(0x0002, 0, 0, 0, 0),
                unittest.mock.call(0x0004, 0, 0, 0, 0),
            ],
        )
        wait.assert_called_once_with(0.05)

    def test_reports_posted_mouse_message_error(self):
        with patch("win32gui.PostMessage", side_effect=OSError("blocked")):
            with self.assertRaisesRegex(WindowClickError, "could not post"):
                input_control._post_left_click(17, (400, 300))

    def test_cursor_move_failure_reports_cursor_and_clip(self):
        user32 = MagicMock()
        user32.SetCursorPos.return_value = 0

        def get_cursor_pos(pointer):
            point = input_control.ctypes.cast(
                pointer,
                input_control.ctypes.POINTER(input_control.wintypes.POINT),
            ).contents
            point.x = 741
            point.y = 351
            return 1

        def get_clip_cursor(pointer):
            rect = input_control.ctypes.cast(
                pointer,
                input_control.ctypes.POINTER(input_control.wintypes.RECT),
            ).contents
            rect.left = 0
            rect.top = 0
            rect.right = 3440
            rect.bottom = 1440
            return 1

        user32.GetCursorPos.side_effect = get_cursor_pos
        user32.GetClipCursor.side_effect = get_clip_cursor
        with patch("input_control.ctypes.WinDLL", return_value=user32):
            with self.assertRaisesRegex(
                WindowClickError,
                r"cursor is \(741, 351\).*clip bounds are \(0, 0, 3440, 1440\)",
            ):
                input_control._position_cursor(
                    (2008, 330), (0, 0, 3440, 1440)
                )

    def test_position_cursor_uses_direct_screen_coordinates(self):
        user32 = MagicMock()

        def get_cursor_pos(pointer):
            point = input_control.ctypes.cast(
                pointer,
                input_control.ctypes.POINTER(input_control.wintypes.POINT),
            ).contents
            point.x = 2008
            point.y = 330
            return 1

        user32.GetCursorPos.side_effect = get_cursor_pos
        with patch("input_control.ctypes.WinDLL", return_value=user32):
            input_control._position_cursor(
                (2008, 330), (0, 0, 3440, 1440)
            )

        user32.SetCursorPos.assert_called_once_with(2008, 330)

    def test_frame_coordinates_are_scaled_to_client_coordinates(self):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 600)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 900, 700)),
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.GetForegroundWindow", return_value=17),
            patch("win32gui.ClientToScreen", return_value=(500, 400)) as to_screen,
            patch("win32gui.ScreenToClient", return_value=(400, 300)),
            patch("win32api.GetSystemMetrics", side_effect=[0, 0, 1920, 1080]),
            patch("input_control._position_cursor") as position_cursor,
            patch("input_control._verify_cursor_position"),
            patch("input_control._post_left_click") as post_click,
            patch("win32api.mouse_event") as mouse_event,
            patch("input_control.sleep"),
        ):
            screen_point = click_window_client_point(
                17, (1600, 1200), (800, 600)
            )

        self.assertEqual(to_screen.call_args.args, (17, (400, 300)))
        self.assertEqual(screen_point, (500, 400))
        position_cursor.assert_called_once_with(
            (500, 400), (0, 0, 1920, 1080)
        )
        post_click.assert_called_once_with(17, (400, 300))

    def test_full_window_capture_maps_point_inside_game_client(self):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 600)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 900, 730)),
            patch("win32gui.ClientToScreen", return_value=(100, 130)),
            patch("win32gui.ScreenToClient", return_value=(400, 300)) as to_client,
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.GetForegroundWindow", return_value=17),
            patch("win32api.GetSystemMetrics", side_effect=[0, 0, 1920, 1080]),
            patch("input_control._position_cursor") as position_cursor,
            patch("input_control._verify_cursor_position"),
            patch("input_control._post_left_click") as post_click,
            patch("win32api.mouse_event") as mouse_event,
            patch("input_control.sleep"),
        ):
            screen_point = click_window_client_point(
                17, (800, 630), (400, 330)
            )

        to_client.assert_called_with(17, (500, 430))
        self.assertEqual(screen_point, (500, 430))
        position_cursor.assert_called_once_with(
            (500, 430), (0, 0, 1920, 1080)
        )
        post_click.assert_called_once_with(17, (400, 300))

    def test_header_click_is_blocked_before_input_is_sent(self):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 600)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 900, 700)),
            patch("win32gui.ClientToScreen", return_value=(500, 100)),
            patch("input_control._position_cursor") as position_cursor,
            patch("input_control._post_left_click") as post_click,
        ):
            with self.assertRaisesRegex(WindowClickError, "protect Refresh"):
                click_window_client_point(17, (800, 600), (400, 100))

        position_cursor.assert_not_called()
        post_click.assert_not_called()

    def test_verified_close_click_can_explicitly_allow_top_header(self):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 600)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 900, 700)),
            patch("win32gui.ClientToScreen", return_value=(500, 120)),
            patch("win32gui.ScreenToClient", return_value=(400, 20)),
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.GetForegroundWindow", return_value=17),
            patch("win32api.GetSystemMetrics", side_effect=[0, 0, 1920, 1080]),
            patch("input_control._position_cursor") as position_cursor,
            patch("input_control._verify_cursor_position"),
            patch("input_control._post_left_click") as post_click,
            patch("win32api.mouse_event") as mouse_event,
            patch("input_control.sleep"),
        ):
            screen_point = click_window_client_point(
                17,
                (800, 600),
                (400, 20),
                allow_top_header=True,
                physical_mouse=True,
            )

        self.assertEqual(screen_point, (500, 120))
        position_cursor.assert_called_once_with(
            (500, 120), (0, 0, 1920, 1080)
        )
        post_click.assert_not_called()
        mouse_event.assert_has_calls(
            [
                unittest.mock.call(0x0002, 0, 0, 0, 0),
                unittest.mock.call(0x0004, 0, 0, 0, 0),
            ]
        )

    def test_physical_close_maps_to_window_when_x_is_outside_client_bounds(self):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 1760, 690)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 1893, 829)),
            patch("win32gui.ScreenToClient") as to_client,
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.GetForegroundWindow", return_value=17),
            patch("win32api.GetSystemMetrics", side_effect=[0, 0, 1920, 1080]),
            patch("input_control._position_cursor") as position_cursor,
            patch("input_control._verify_cursor_position"),
            patch("input_control._post_left_click") as post_click,
            patch("win32api.mouse_event") as mouse_event,
            patch("input_control.sleep"),
        ):
            screen_point = click_window_client_point(
                17,
                (1793, 729),
                (1769, 55),
                allow_top_header=True,
                physical_mouse=True,
            )

        self.assertEqual(screen_point, (1869, 155))
        position_cursor.assert_called_once_with(
            (1869, 155), (0, 0, 1920, 1080)
        )
        to_client.assert_not_called()
        post_click.assert_not_called()
        mouse_event.assert_has_calls(
            [
                unittest.mock.call(0x0002, 0, 0, 0, 0),
                unittest.mock.call(0x0004, 0, 0, 0, 0),
            ]
        )

    def test_click_is_blocked_if_raid_cannot_be_foreground(self):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 600)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 900, 700)),
            patch("win32gui.ClientToScreen", return_value=(500, 400)),
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.GetForegroundWindow", return_value=99),
            patch("input_control._position_cursor"),
            patch("input_control._post_left_click") as post_click,
            patch("input_control.sleep"),
        ):
            with self.assertRaisesRegex(WindowClickError, "no target click"):
                click_window_client_point(17, (800, 600), (400, 300))

        post_click.assert_not_called()

    def test_cursor_moves_before_raid_is_focused_and_click_sent(self):
        events = []
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Raid: Shadow Legends"),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 600)),
            patch("win32gui.GetWindowRect", return_value=(100, 100, 900, 700)),
            patch("win32gui.ClientToScreen", return_value=(500, 400)),
            patch("win32gui.ScreenToClient", return_value=(400, 300)),
            patch("win32gui.SetForegroundWindow", side_effect=lambda _: events.append("focus")),
            patch("win32gui.GetForegroundWindow", return_value=17),
            patch("win32api.GetSystemMetrics", side_effect=[0, 0, 1920, 1080]),
            patch(
                "input_control._position_cursor",
                side_effect=lambda *_: events.append("move"),
            ),
            patch(
                "input_control._verify_cursor_position",
                side_effect=lambda *_: events.append("verify"),
            ),
            patch(
                "input_control._post_left_click",
                side_effect=lambda *_: events.append("post"),
            ),
            patch("input_control.sleep"),
        ):
            click_window_client_point(17, (800, 600), (400, 300))

        self.assertEqual(events, ["focus", "move", "verify", "post"])

    def test_non_raid_windows_cannot_receive_input(self):
        with (
            patch("win32gui.IsWindow", return_value=True),
            patch("win32gui.IsWindowVisible", return_value=True),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.GetWindowText", return_value="Visual Studio Code"),
            patch("input_control._post_left_click") as post_click,
        ):
            with self.assertRaisesRegex(WindowClickError, "restricted to Raid"):
                click_window_client_point(17, (800, 600), (400, 300))

        post_click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
