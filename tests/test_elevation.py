import unittest
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import elevation


class ElevationTests(unittest.TestCase):
    def test_is_admin_reads_windows_token_state(self):
        shell32 = MagicMock()
        shell32.IsUserAnAdmin.return_value = 1
        with patch("elevation.ctypes.WinDLL", return_value=shell32):
            self.assertTrue(elevation.is_admin())

        shell32.IsUserAnAdmin.assert_called_once_with()

    def test_launch_elevated_relaunches_script_with_original_arguments(self):
        shell32 = MagicMock()
        shell32.ShellExecuteW.return_value = 33
        with (
            patch("elevation.ctypes.WinDLL", return_value=shell32),
            patch("elevation.sys.executable", r"C:\Python\python.exe"),
            patch(
                "elevation.sys.argv",
                [r"C:\project\app.py", "--option", "two words"],
            ),
            patch("elevation.Path.cwd", return_value=Path(r"C:\project")),
        ):
            elevation.launch_elevated()

        arguments = shell32.ShellExecuteW.call_args.args
        self.assertEqual(arguments[1], "runas")
        self.assertEqual(arguments[2], r"C:\Python\python.exe")
        self.assertEqual(
            arguments[3],
            subprocess.list2cmdline(
                [
                    str(Path(elevation.__file__).with_name("app.py")),
                    "--option",
                    "two words",
                ]
            ),
        )
        self.assertEqual(arguments[4], r"C:\project")
        self.assertEqual(arguments[5], 1)

    def test_launch_elevated_reports_uac_cancel_or_windows_failure(self):
        shell32 = MagicMock()
        shell32.ShellExecuteW.return_value = 5
        with patch("elevation.ctypes.WinDLL", return_value=shell32):
            with self.assertRaises(OSError) as raised:
                elevation.launch_elevated()

        self.assertEqual(raised.exception.errno, 5)


if __name__ == "__main__":
    unittest.main()
