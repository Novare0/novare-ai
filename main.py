"""
NOVARE AI 0.1.0
Punto de entrada de la aplicación.
"""

import argparse
import importlib.util
import logging
import platform
import shutil
import sys

from config import (
    APP_NAME,
    APP_VERSION,
    AUDIO,
    ARDUINO,
    CHANNELS,
    PROJECT_ROOT,
    validate_config,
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

def check_python() -> bool:
    print_section("PYTHON")

    version = sys.version.split()[0]
    print(f"Version: {version}")
    print(f"Executable: {sys.executable}")

    compatible = sys.version_info >= (3, 11)

    print(
        "Status:",
        "OK" if compatible else "UNSUPPORTED VERSION",
    )

    return compatible


def check_dependencies() -> dict[str, bool]:
    print_section("DEPENDENCIES")

    dependencies = {
        "numpy": "NumPy",
        "serial": "PySerial",
        "tkinter": "Tkinter",
    }

    results = {}

    for module, label in dependencies.items():
        available = importlib.util.find_spec(module) is not None
        results[label] = available

        status = "AVAILABLE" if available else "NOT FOUND"
        print(f"{label}: {status}")

    return results


def check_audio_tools() -> dict[str, bool]:
    print_section("AUDIO SYSTEM")

    tools = {
        "parec": shutil.which("parec"),
        "pactl": shutil.which("pactl"),
    }

    results = {}

    for name, path in tools.items():
        available = path is not None
        results[name] = available

        print(
            f"{name}: "
            f"{'AVAILABLE' if available else 'NOT FOUND'}"
        )

    print(f"Monitor source: {AUDIO.monitor_source}")
    print(f"Sample rate: {AUDIO.sample_rate} Hz")
    print(f"Block size: {AUDIO.block_size} samples")

    return results


def check_hardware_config() -> None:
    print_section("ARDUINO CONFIGURATION")

    print(f"Baud rate: {ARDUINO.baud_rate}")
    print(
        f"USB identifier: "
        f"{ARDUINO.vendor_id:04X}:{ARDUINO.product_id:04X}"
    )

    for channel in CHANNELS:
        print(
            f"{channel.name.upper():8} "
            f"| Pin D{channel.pin} "
            f"| {channel.color}"
        )

    print("Physical connection: NOT TESTED")


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def check_configuration() -> bool:
    print_section("CONFIGURATION")

    errors = validate_config()

    if errors:
        for error in errors:
            logger.error(error)

        return False

    print("Configuration: VALID")
    return True


# ============================================================
# SYSTEM DIAGNOSTICS
# ============================================================

def run_diagnostics() -> bool:
    print_header()

    print_section("SYSTEM")
    print(f"Operating system: {platform.system()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Project: {PROJECT_ROOT}")

    python_ok = check_python()
    dependencies = check_dependencies()
    audio_tools = check_audio_tools()

    check_hardware_config()
    config_ok = check_configuration()

    print_section("SUMMARY")

    required_checks = {
        "Python": python_ok,
        "Configuration": config_ok,
        "NumPy": dependencies["NumPy"],
        "PySerial": dependencies["PySerial"],
        "parec": audio_tools["parec"],
    }

    for name, passed in required_checks.items():
        print(f"{name:16}: {'OK' if passed else 'MISSING / ERROR'}")

    # Tkinter y pactl se muestran como diagnósticos adicionales.
    optional_checks = {
        "Tkinter": dependencies["Tkinter"],
        "pactl": audio_tools["pactl"],
    }

    for name, passed in optional_checks.items():
        print(f"{name:16}: {'OK' if passed else 'OPTIONAL / MISSING'}")

    success = all(required_checks.values())

    print()
    print("=" * 48)

    if success:
        print("  NOVARE AI INITIAL CHECK PASSED")
    else:
        print("  NOVARE AI CHECK FOUND PROBLEMS")

    print("=" * 48)
    print()

    return success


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
        create_runtime_directories()

        if args.check:
            return 0 if run_diagnostics() else 1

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
