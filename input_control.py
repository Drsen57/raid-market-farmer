from __future__ import annotations

import ctypes
from ctypes import wintypes
from time import sleep


class WindowClickError(RuntimeError):
    pass


def _position_cursor(
    screen_point: tuple[int, int],
    virtual_desktop: tuple[int, int, int, int],
) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    left, top, width, height = virtual_desktop
    if width <= 1 or height <= 1:
        raise WindowClickError("Windows reported invalid virtual desktop bounds.")
    x, y = screen_point
    if not (left <= x < left + width and top <= y < top + height):
        raise WindowClickError("The target is outside the virtual desktop.")

    mouse_type = 0
    set_cursor_pos = user32.SetCursorPos
    set_cursor_pos.argtypes = (ctypes.c_int, ctypes.c_int)
    set_cursor_pos.restype = wintypes.BOOL
    ctypes.set_last_error(0)
    if not set_cursor_pos(x, y):
        error_code = ctypes.get_last_error()
        if error_code:
            detail = ctypes.FormatError(error_code).strip()
        else:
            detail = "Windows returned failure without an error code."
        cursor_position = wintypes.POINT()
        get_cursor_pos = user32.GetCursorPos
        get_cursor_pos.argtypes = (ctypes.POINTER(wintypes.POINT),)
        get_cursor_pos.restype = wintypes.BOOL
        cursor_read = get_cursor_pos(ctypes.byref(cursor_position))
        actual_point = (
            (cursor_position.x, cursor_position.y)
            if cursor_read
            else "unavailable"
        )
        clip = wintypes.RECT()
        get_clip_cursor = user32.GetClipCursor
        get_clip_cursor.argtypes = (ctypes.POINTER(wintypes.RECT),)
        get_clip_cursor.restype = wintypes.BOOL
        clip_read = get_clip_cursor(ctypes.byref(clip))
        clip_bounds = (
            (clip.left, clip.top, clip.right, clip.bottom)
            if clip_read
            else "unavailable"
        )
        target_in_clip = (
            clip.left <= x < clip.right and clip.top <= y < clip.bottom
            if clip_read
            else "unknown"
        )
        raise WindowClickError(
            f"SetCursorPos failed for {screen_point}; cursor is {actual_point}, "
            f"clip bounds are {clip_bounds} (target allowed: {target_in_clip}), "
            f"virtual desktop is {virtual_desktop}. {detail}"
        )

    cursor_position = wintypes.POINT()
    get_cursor_pos = user32.GetCursorPos
    get_cursor_pos.argtypes = (ctypes.POINTER(wintypes.POINT),)
    get_cursor_pos.restype = wintypes.BOOL
    if not get_cursor_pos(ctypes.byref(cursor_position)):
        error_code = ctypes.get_last_error()
        detail = (
            ctypes.FormatError(error_code).strip()
            if error_code
            else "Windows could not read the cursor position."
        )
        raise WindowClickError(
            f"Could not verify the target cursor position: {detail}"
        )

    actual_point = (cursor_position.x, cursor_position.y)
    if max(abs(actual_point[0] - x), abs(actual_point[1] - y)) > 2:
        raise WindowClickError(
            f"Windows positioned the cursor at {actual_point}, not the "
            f"requested target {screen_point}; no click was sent."
        )


def _verify_cursor_position(screen_point: tuple[int, int]) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    cursor_position = wintypes.POINT()
    get_cursor_pos = user32.GetCursorPos
    get_cursor_pos.argtypes = (ctypes.POINTER(wintypes.POINT),)
    get_cursor_pos.restype = wintypes.BOOL
    if not get_cursor_pos(ctypes.byref(cursor_position)):
        error_code = ctypes.get_last_error()
        detail = (
            ctypes.FormatError(error_code).strip()
            if error_code
            else "Windows could not read the cursor position."
        )
        raise WindowClickError(
            f"Could not verify the cursor after focusing Raid: {detail}"
        )

    actual_point = (cursor_position.x, cursor_position.y)
    if max(
        abs(actual_point[0] - screen_point[0]),
        abs(actual_point[1] - screen_point[1]),
    ) > 2:
        raise WindowClickError(
            f"Focusing Raid moved the cursor to {actual_point}, away from "
            f"the requested target {screen_point}; no click was sent."
        )


def _post_left_click(handle: int, client_point: tuple[int, int]) -> None:
    import win32gui

    x, y = client_point
    if not (0 <= x <= 0x7FFF and 0 <= y <= 0x7FFF):
        raise WindowClickError(
            "The target cannot be encoded as a client-area mouse message."
        )
    packed_point = (y << 16) | x

    try:
        win32gui.PostMessage(handle, 0x0200, 0, packed_point)
        win32gui.PostMessage(handle, 0x0201, 0x0001, packed_point)
    except (OSError, win32gui.error) as error:
        raise WindowClickError(
            f"Windows could not post the mouse move or button press: {error}"
        ) from error

    try:
        sleep(0.05)
    finally:
        try:
            win32gui.PostMessage(handle, 0x0202, 0, packed_point)
        except (OSError, win32gui.error) as error:
            raise WindowClickError(
                f"Windows posted the button press but could not post its "
                f"release: {error}"
            ) from error


def _send_physical_left_click() -> None:
    import win32api

    try:
        win32api.mouse_event(0x0002, 0, 0, 0, 0)
    except (OSError, win32api.error) as error:
        raise WindowClickError(
            f"Windows could not send the mouse button press: {error}"
        ) from error

    try:
        sleep(0.05)
    finally:
        try:
            win32api.mouse_event(0x0004, 0, 0, 0, 0)
        except (OSError, win32api.error) as error:
            raise WindowClickError(
                f"Windows sent the mouse button press but could not send "
                f"its release: {error}"
            ) from error


def _frame_point_to_screen(
    handle: int,
    frame_size: tuple[int, int],
    point: tuple[int, int],
    client_size: tuple[int, int],
    window_rect: tuple[int, int, int, int],
    *,
    allow_top_header: bool = False,
    physical_mouse: bool = False,
) -> tuple[int, int]:
    import win32gui

    frame_width, frame_height = frame_size
    client_width, client_height = client_size
    window_left, window_top, window_right, window_bottom = window_rect
    window_width = window_right - window_left
    window_height = window_bottom - window_top
    if min(window_width, window_height) <= 0:
        raise WindowClickError("The selected Raid window has invalid bounds.")

    client_error = abs(frame_width / client_width - 1) + abs(
        frame_height / client_height - 1
    )
    window_error = abs(frame_width / window_width - 1) + abs(
        frame_height / window_height - 1
    )
    x, y = point
    if window_error + 0.01 < client_error:
        screen_point = (
            window_left + round(x * window_width / frame_width),
            window_top + round(y * window_height / frame_height),
        )
        if physical_mouse:
            screen_x, screen_y = screen_point
            if not (
                window_left <= screen_x < window_right
                and window_top <= screen_y < window_bottom
            ):
                raise WindowClickError(
                    "The detected close control does not map inside Raid's window."
                )
            return screen_point
        client_point = win32gui.ScreenToClient(handle, screen_point)
    else:
        client_point = (
            min(client_width - 1, round(x * client_width / frame_width)),
            min(client_height - 1, round(y * client_height / frame_height)),
        )
        screen_point = win32gui.ClientToScreen(handle, client_point)

    client_x, client_y = client_point
    if not (0 <= client_x < client_width and 0 <= client_y < client_height):
        raise WindowClickError(
            "The detected target does not map inside Raid's client area."
        )
    if not allow_top_header and client_y < int(client_height * 0.20):
        raise WindowClickError(
            "Clicks in the top header area are blocked to protect Refresh."
        )
    return screen_point


def click_window_client_point(
    handle: int,
    frame_size: tuple[int, int],
    point: tuple[int, int],
    *,
    allow_top_header: bool = False,
    physical_mouse: bool = False,
) -> tuple[int, int]:
    import win32api
    import win32gui

    if not win32gui.IsWindow(handle) or not win32gui.IsWindowVisible(handle):
        raise WindowClickError("The selected game window is no longer visible.")
    if win32gui.IsIconic(handle):
        raise WindowClickError("Restore the game window before enabling clicks.")
    title = win32gui.GetWindowText(handle).strip().casefold()
    if not title.startswith("raid: shadow legends"):
        raise WindowClickError("Clicks are restricted to Raid: Shadow Legends.")

    client_rect = win32gui.GetClientRect(handle)
    client_width = client_rect[2] - client_rect[0]
    client_height = client_rect[3] - client_rect[1]
    frame_width, frame_height = frame_size
    if min(client_width, client_height, frame_width, frame_height) <= 0:
        raise WindowClickError("The game client or captured frame has invalid dimensions.")

    x, y = point
    if not (0 <= x < frame_width and 0 <= y < frame_height):
        raise WindowClickError("The requested click is outside the captured game frame.")

    try:
        window_rect = win32gui.GetWindowRect(handle)
        screen_point = _frame_point_to_screen(
            handle,
            frame_size,
            point,
            (client_width, client_height),
            window_rect,
            allow_top_header=allow_top_header,
            physical_mouse=physical_mouse,
        )
        virtual_desktop = (
            win32api.GetSystemMetrics(76),
            win32api.GetSystemMetrics(77),
            win32api.GetSystemMetrics(78),
            win32api.GetSystemMetrics(79),
        )
        win32gui.SetForegroundWindow(handle)
        sleep(0.10)
        if win32gui.GetForegroundWindow() != handle:
            raise WindowClickError(
                "Raid could not be brought to the foreground; no target click "
                "was sent."
            )
        _position_cursor(screen_point, virtual_desktop)
        _verify_cursor_position(screen_point)

        updated_rect = win32gui.GetClientRect(handle)
        if (
            updated_rect[2] - updated_rect[0] != client_width
            or updated_rect[3] - updated_rect[1] != client_height
        ):
            raise WindowClickError(
                "The game client size changed; no click was sent."
            )

        updated_client_rect = win32gui.GetClientRect(handle)
        if (
            updated_client_rect[2] - updated_client_rect[0] != client_width
            or updated_client_rect[3] - updated_client_rect[1] != client_height
            or win32gui.GetWindowRect(handle) != window_rect
        ):
            raise WindowClickError(
                "The Raid window geometry changed; the target click was not sent."
            )

        screen_point = _frame_point_to_screen(
            handle,
            frame_size,
            point,
            (client_width, client_height),
            window_rect,
            allow_top_header=allow_top_header,
            physical_mouse=physical_mouse,
        )
        if win32gui.GetForegroundWindow() != handle:
            raise WindowClickError(
                "Raid lost foreground focus; the target click was not sent."
            )
        if physical_mouse:
            _send_physical_left_click()
        else:
            client_point = win32gui.ScreenToClient(handle, screen_point)
            client_x, client_y = client_point
            if not (0 <= client_x < client_width and 0 <= client_y < client_height):
                raise WindowClickError(
                    "The target no longer maps inside Raid's client area."
                )
            if not allow_top_header and client_y < int(client_height * 0.20):
                raise WindowClickError(
                    "Clicks in the top header area are blocked to protect Refresh."
                )
            _post_left_click(handle, client_point)
        return screen_point
    except WindowClickError:
        raise
    except (OSError, win32api.error, win32gui.error) as error:
        raise WindowClickError(f"Could not send the requested click: {error}") from error
