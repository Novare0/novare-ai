import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main


class TestEnvironmentDiagnostics(unittest.TestCase):
    def run_diagnostics_with_environment(
        self,
        *,
        modules=("numpy", "serial"),
        executables=("parec", "pactl"),
        version=(3, 14, 10),
        serial_devices=(Path("/dev/ttyACM0"),),
        serial_access=True,
    ):
        def module_spec(name):
            return object() if name in modules else None

        def import_module(name):
            if name in modules:
                return object()
            raise ModuleNotFoundError(name)

        def executable_path(name):
            return f"/usr/bin/{name}" if name in executables else None

        output = io.StringIO()
        with (
            patch.object(main.sys, "version_info", version),
            patch.object(main.sys, "platform", "linux"),
            patch.object(main.importlib.util, "find_spec", side_effect=module_spec),
            patch.object(
                main.importlib,
                "import_module",
                side_effect=import_module,
            ),
            patch.object(main.shutil, "which", side_effect=executable_path),
            patch.object(
                main,
                "_find_linux_serial_devices",
                return_value=serial_devices,
            ),
            patch.object(main.os, "access", return_value=serial_access),
            redirect_stdout(output),
        ):
            core_ok = main.run_diagnostics()
        return core_ok, output.getvalue()

    def test_core_and_optional_dependencies_present(self):
        core_ok, output = self.run_diagnostics_with_environment()

        self.assertTrue(core_ok)
        for expected in (
            "[PASS] Python:",
            "[PASS] NumPy:",
            "[PASS] parec:",
            "[PASS] pactl:",
            "[PASS] PySerial:",
            "[PASS] Serial ports:",
            "[WARNING] LIVE capture:",
            "[WARNING] Arduino transport:",
            "[PASS] Core requirements are met.",
        ):
            self.assertIn(expected, output)
        self.assertIn("no port was opened", output.lower())

    def test_missing_pyserial_is_a_warning_and_core_still_passes(self):
        core_ok, output = self.run_diagnostics_with_environment(
            modules=("numpy",),
        )

        self.assertTrue(core_ok)
        self.assertIn("[WARNING] PySerial:", output)
        self.assertIn("serial-library features are unavailable", output)

    def test_missing_parec_is_a_warning_and_core_still_passes(self):
        core_ok, output = self.run_diagnostics_with_environment(
            executables=("pactl",),
        )

        self.assertTrue(core_ok)
        self.assertIn("[WARNING] parec:", output)
        self.assertIn("LIVE audio capture is unavailable", output)

    def test_missing_pactl_is_a_warning_and_core_still_passes(self):
        core_ok, output = self.run_diagnostics_with_environment(
            executables=("parec",),
        )

        self.assertTrue(core_ok)
        self.assertIn("[WARNING] pactl:", output)
        self.assertIn("audio-source inspection is unavailable", output)

    def test_missing_numpy_fails_core(self):
        core_ok, output = self.run_diagnostics_with_environment(
            modules=("serial",),
        )

        self.assertFalse(core_ok)
        self.assertIn("[FAIL] NumPy:", output)
        self.assertIn("[FAIL] Core requirements are not met.", output)

    def test_numpy_initialization_errors_are_reported_as_core_failures(self):
        for error_type in (SyntaxError, TypeError, AttributeError):
            with self.subTest(error=error_type.__name__):
                error = error_type("simulated NumPy initialization failure")
                with patch.object(
                    main.importlib,
                    "import_module",
                    side_effect=error,
                ):
                    check = main.check_numpy()

                self.assertEqual(check.status, "FAIL")
                self.assertIn(str(error), check.message)

    def test_numpy_does_not_convert_process_interruptions_to_failures(self):
        for error_type in (KeyboardInterrupt, SystemExit):
            with self.subTest(error=error_type.__name__):
                with patch.object(
                    main.importlib,
                    "import_module",
                    side_effect=error_type(),
                ):
                    with self.assertRaises(error_type):
                        main.check_numpy()

    def test_unsupported_python_fails_core(self):
        core_ok, output = self.run_diagnostics_with_environment(
            version=(3, 10, 9),
        )

        self.assertFalse(core_ok)
        self.assertIn("[FAIL] Python:", output)
        self.assertIn("Python 3.11 or newer is required", output)

    def test_check_exit_code_only_depends_on_core_and_skips_directory_setup(self):
        with (
            patch.object(main.sys, "argv", ["main.py", "--check"]),
            patch.object(main, "run_diagnostics", side_effect=(True, False)),
            patch.object(main, "create_runtime_directories") as create_directories,
        ):
            self.assertEqual(main.main(), 0)
            self.assertEqual(main.main(), 1)

        create_directories.assert_not_called()

    def test_dont_write_bytecode_is_restored_after_diagnostics(self):
        for original_value in (False, True):
            with self.subTest(original_value=original_value):
                with (
                    patch.object(
                        main.sys,
                        "dont_write_bytecode",
                        original_value,
                    ),
                    patch.object(main, "_run_diagnostics", return_value=True),
                ):
                    self.assertTrue(main.run_diagnostics())
                    self.assertIs(
                        main.sys.dont_write_bytecode,
                        original_value,
                    )

        with (
            patch.object(main.sys, "dont_write_bytecode", False),
            patch.object(
                main,
                "_run_diagnostics",
                side_effect=RuntimeError("simulated diagnostic failure"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                main.run_diagnostics()
            self.assertFalse(main.sys.dont_write_bytecode)

    def test_check_does_not_create_files_or_runtime_directories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with (
                patch.object(main.sys, "argv", ["main.py", "--check"]),
                patch.object(main, "PROJECT_ROOT", root),
                patch.object(
                    main,
                    "create_runtime_directories",
                ) as create_directories,
                patch.object(
                    main,
                    "check_python",
                    return_value=main.DiagnosticCheck("PASS", "Python", "test"),
                ),
                patch.object(
                    main,
                    "check_numpy",
                    return_value=main.DiagnosticCheck("PASS", "NumPy", "test"),
                ),
                patch.object(
                    main,
                    "check_optional_executable",
                    return_value=main.DiagnosticCheck(
                        "WARNING",
                        "optional",
                        "test",
                    ),
                ),
                patch.object(
                    main,
                    "check_capture_source",
                    return_value=main.DiagnosticCheck(
                        "WARNING",
                        "source",
                        "test",
                    ),
                ),
                patch.object(
                    main,
                    "check_optional_module",
                    return_value=main.DiagnosticCheck(
                        "WARNING",
                        "PySerial",
                        "test",
                    ),
                ),
                patch.object(
                    main,
                    "check_serial_port_access",
                    return_value=main.DiagnosticCheck(
                        "WARNING",
                        "Serial ports",
                        "test",
                    ),
                ),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main.main(), 0)

            create_directories.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])

    def test_cli_check_does_not_create_project_runtime_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            shutil.copyfile(Path(main.__file__), root / "main.py")
            shutil.copyfile(
                Path(main.__file__).with_name("config.py"),
                root / "config.py",
            )
            environment = os.environ.copy()
            environment.pop("PYTHONDONTWRITEBYTECODE", None)

            result = subprocess.run(
                [sys.executable, str(root / "main.py"), "--check"],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=15,
            )

            self.assertIn(result.returncode, (0, 1), result.stderr)
            entries = {path.name for path in root.iterdir()}
            self.assertTrue(entries <= {"main.py", "config.py", "__pycache__"})
            self.assertNotIn("cache", entries)
            self.assertNotIn("models", entries)

    def test_cli_check_observes_pythonpycacheprefix_bytecode_writes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            project = root / "project"
            project.mkdir()
            bytecode_cache = root / "bytecode-cache"
            shutil.copyfile(Path(main.__file__), project / "main.py")
            shutil.copyfile(
                Path(main.__file__).with_name("config.py"),
                project / "config.py",
            )
            environment = os.environ.copy()
            environment.pop("PYTHONDONTWRITEBYTECODE", None)
            environment["PYTHONPYCACHEPREFIX"] = str(bytecode_cache)

            result = subprocess.run(
                [sys.executable, str(project / "main.py"), "--check"],
                cwd=project,
                env=environment,
                capture_output=True,
                text=True,
                timeout=15,
            )

            self.assertIn(result.returncode, (0, 1), result.stderr)
            self.assertEqual(
                {path.name for path in project.iterdir()},
                {"main.py", "config.py"},
            )
            self.assertTrue(
                any(bytecode_cache.rglob("*.pyc")),
                "Expected interpreter bytecode to be written to the configured "
                "cache prefix before diagnostics begin.",
            )

    def test_unavailable_live_source_is_not_a_core_failure(self):
        core_ok, output = self.run_diagnostics_with_environment(
            modules=("numpy", "serial"),
            executables=("parec", "pactl"),
        )

        self.assertTrue(core_ok)
        self.assertIn("source availability was not checked", output)
        self.assertIn("do not prove capture works", output)

    def test_serial_permission_problem_is_a_warning(self):
        core_ok, output = self.run_diagnostics_with_environment(
            serial_access=False,
        )

        self.assertTrue(core_ok)
        self.assertIn("[WARNING] Serial ports:", output)
        self.assertIn("Not accessible at the time of this check", output)
        self.assertIn("no port was opened", output.lower())

    def test_serial_access_false_reports_possible_permission_or_device_loss(self):
        device = Path("/dev/ttyACM0")
        with (
            patch.object(main.sys, "platform", "linux"),
            patch.object(
                main,
                "_find_linux_serial_devices",
                return_value=(device,),
            ),
            patch.object(main.os, "access", return_value=False) as access,
        ):
            check = main.check_serial_port_access()

        self.assertEqual(check.status, "WARNING")
        self.assertIn("Not accessible at the time of this check", check.message)
        self.assertIn("permissions or a device that disappeared", check.message)
        self.assertIn("No port was opened", check.message)
        self.assertIn("does not guarantee a later connection", check.message)
        access.assert_called_once_with(device, os.R_OK | os.W_OK)

    def test_no_serial_device_is_reported_without_assuming_arduino(self):
        core_ok, output = self.run_diagnostics_with_environment(
            serial_devices=(),
        )

        self.assertTrue(core_ok)
        self.assertIn("No USB/CDC serial device nodes were found", output)
        self.assertIn("no Arduino is assumed or tested", output)

    def test_missing_capture_source_is_a_warning(self):
        with patch.object(main, "AUDIO", SimpleNamespace(monitor_source=" ")):
            check = main.check_capture_source()

        self.assertEqual(check.status, "WARNING")
        self.assertIn("No source is configured", check.message)


if __name__ == "__main__":
    unittest.main()
