"""
NOVARE AI 0.1.0
Punto de entrada de la aplicación.
"""

import argparse
from dataclasses import dataclass
import importlib
import importlib.util
import logging
import os
import platform
from pathlib import Path
import shutil
import sys
from typing import Literal

from config import (
    APP_NAME,
    APP_VERSION,
    AUDIO,
    PROJECT_ROOT,
    create_runtime_directories,
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)

logger = logging.getLogger("NOVARE")


# ============================================================
# TERMINAL DISPLAY
# ============================================================

def print_header() -> None:
    print()
    print("=" * 48)
    print(f"  {APP_NAME}  |  Version {APP_VERSION}")
    print("  Local Audio Intelligence System")
    print("=" * 48)
    print()


def print_section(title: str) -> None:
    print(f"\n--- {title} ---")


# ============================================================
# ENVIRONMENT DIAGNOSTICS
# ============================================================

DiagnosticStatus = Literal["PASS", "WARNING", "FAIL"]


@dataclass(frozen=True)
class DiagnosticCheck:
    status: DiagnosticStatus
    subject: str
    message: str


def check_python() -> DiagnosticCheck:
    version = ".".join(str(part) for part in sys.version_info[:3])
    compatible = sys.version_info >= (3, 11)
    return DiagnosticCheck(
        "PASS" if compatible else "FAIL",
        "Python",
        f"{version} ({sys.executable}); Python 3.11 or newer is required.",
    )


def check_numpy() -> DiagnosticCheck:
    try:
        importlib.import_module("numpy")
    except Exception as exc:
        return DiagnosticCheck("FAIL", "NumPy", f"Could not import module: {exc}")

    return DiagnosticCheck(
        "PASS",
        "NumPy",
        "Module imports successfully.",
    )


def check_optional_module(
    module_name: str,
    subject: str,
    missing_message: str,
) -> DiagnosticCheck:
    try:
        available = importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        available = False
    if available:
        return DiagnosticCheck(
            "PASS",
            subject,
            "Module is available; no hardware connection was attempted.",
        )
    return DiagnosticCheck("WARNING", subject, missing_message)


def check_optional_executable(
    executable: str,
    subject: str,
    missing_message: str,
) -> DiagnosticCheck:
    location = shutil.which(executable)
    if location is None:
        return DiagnosticCheck("WARNING", subject, missing_message)
    return DiagnosticCheck(
        "PASS",
        subject,
        f"Executable found at {location}; it was not invoked.",
    )


def check_capture_source() -> DiagnosticCheck:
    source = AUDIO.monitor_source
    if not isinstance(source, str) or not source.strip():
        return DiagnosticCheck(
            "WARNING",
            "Capture source",
            "No source is configured; LIVE capture will need configuration.",
        )
    return DiagnosticCheck(
        "PASS",
        "Capture source",
        f"Configured as {source!r}; source availability was not checked.",
    )


def _find_linux_serial_devices() -> tuple[Path, ...]:
    device_directory = Path("/dev")
    patterns = ("ttyUSB*", "ttyACM*")
    return tuple(
        sorted(
            {
                path
                for pattern in patterns
                for path in device_directory.glob(pattern)
            },
            key=str,
        )
    )


def check_serial_port_access() -> DiagnosticCheck:
    if not sys.platform.startswith("linux"):
        return DiagnosticCheck(
            "WARNING",
            "Serial ports",
            f"Permission inspection is not implemented for "
            f"{sys.platform}; no port was opened.",
        )

    try:
        devices = _find_linux_serial_devices()
    except OSError as exc:
        return DiagnosticCheck(
            "WARNING",
            "Serial ports",
            f"Could not inspect Linux device nodes: {exc}",
        )
    if not devices:
        return DiagnosticCheck(
            "WARNING",
            "Serial ports",
            "No USB/CDC serial device nodes were found; "
            "no Arduino is assumed or tested.",
        )

    inaccessible = [
        str(device)
        for device in devices
        if not os.access(device, os.R_OK | os.W_OK)
    ]
    if inaccessible:
        return DiagnosticCheck(
            "WARNING",
            "Serial ports",
            "Not accessible at the time of this check (possibly due to "
            "permissions or a device that disappeared): "
            + ", ".join(inaccessible)
            + ". No port was opened, and this does not guarantee a later "
            "connection.",
        )
    return DiagnosticCheck(
        "PASS",
        "Serial ports",
        "Read/write access was reported at the time of this check for "
        + ", ".join(str(device) for device in devices)
        + ". No port was opened, and this does not guarantee a later "
        "connection.",
    )


def print_checks(checks: tuple[DiagnosticCheck, ...]) -> None:
    for check in checks:
        print(f"[{check.status}] {check.subject}: {check.message}")


# ============================================================
# SYSTEM DIAGNOSTICS
# ============================================================

def run_diagnostics() -> bool:
    previous_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return _run_diagnostics()
    finally:
        sys.dont_write_bytecode = previous_dont_write_bytecode


def _run_diagnostics() -> bool:
    print_header()

    print_section("SYSTEM")
    print(f"Operating system: {platform.system()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Project: {PROJECT_ROOT}")

    print_section("CORE (required)")
    core_checks = (check_python(), check_numpy())
    print_checks(core_checks)

    print_section("AUDIO LIVE (optional)")
    audio_checks = (
        check_optional_executable(
            "parec",
            "parec",
            "Not found; LIVE audio capture is unavailable.",
        ),
        check_optional_executable(
            "pactl",
            "pactl",
            "Not found; audio-source inspection is unavailable.",
        ),
        check_capture_source(),
        DiagnosticCheck(
            "WARNING",
            "LIVE capture",
            "Not tested; executable presence and source configuration "
            "do not prove capture works.",
        ),
    )
    print_checks(audio_checks)

    print_section("HARDWARE (optional)")
    hardware_checks = (
        check_optional_module(
            "serial",
            "PySerial",
            "Not installed; serial-library features are unavailable.",
        ),
        check_serial_port_access(),
        DiagnosticCheck(
            "WARNING",
            "Arduino transport",
            "Not implemented; no device connection was attempted.",
        ),
    )
    print_checks(hardware_checks)

    core_ok = all(check.status == "PASS" for check in core_checks)
    print_section("RESULT")
    print(
        f"[{'PASS' if core_ok else 'FAIL'}] Core requirements "
        f"{'are met.' if core_ok else 'are not met.'}"
    )
    if core_ok:
        print("Optional warnings do not prevent core analysis from running.")
    return core_ok


# ============================================================
# APPLICATION ENTRY
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="NOVARE AI - Local Audio Intelligence"
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Run system diagnostics.",
    )

    args = parser.parse_args()

    try:
        if args.check:
            return 0 if run_diagnostics() else 1

        create_runtime_directories()
        print_header()
        print("NOVARE AI core initialized.")
        print("No audio capture or hardware connection started yet.")
        print("Run with --check to inspect your environment.")

        return 0

    except KeyboardInterrupt:
        logger.warning("Startup interrupted.")
        return 130

    except Exception:
        logger.exception("Unexpected startup error.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
