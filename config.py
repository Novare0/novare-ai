"""
NOVARE AI 0.1.0
Configuración central del sistema.
"""

from dataclasses import dataclass
from pathlib import Path


# ============================================================
# PROJECT
# ============================================================

APP_NAME = "NOVARE AI"
APP_VERSION = "0.1.0"
PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# AUDIO
# ============================================================

@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 48000
    channels: int = 2
    block_size: int = 2048
    sample_format: str = "float32le"
    latency_ms: int = 10

    # Fuente de audio de PipeWire/PulseAudio.
    monitor_source: str = (
        "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor"
    )


AUDIO = AudioConfig()


# ============================================================
# INSTRUMENT CHANNELS
# ============================================================

@dataclass(frozen=True)
class InstrumentChannel:
    name: str
    pin: int
    color: str
    description: str


CHANNELS = (
    InstrumentChannel(
        name="voice",
        pin=2,
        color="#50FA7B",
        description="Voz y componentes vocales",
    ),
    InstrumentChannel(
        name="melody",
        pin=3,
        color="#F1FA8C",
        description="Melodías e instrumentos tonales",
    ),
    InstrumentChannel(
        name="kick",
        pin=4,
        color="#FF5555",
        description="Kick y golpes graves",
    ),
    InstrumentChannel(
        name="drums",
        pin=5,
        color="#FF3030",
        description="Resto de la percusión",
    ),
    InstrumentChannel(
        name="bass",
        pin=6,
        color="#FF0000",
        description="Bajo y 808",
    ),
)


# ============================================================
# ARDUINO
# ============================================================

@dataclass(frozen=True)
class ArduinoConfig:
    baud_rate: int = 115200
    potentiometer_pin: str = "A0"
    potentiometer_interval_ms: int = 50
    serial_timeout: float = 1.0

    # Conservamos el protocolo de 7 valores:
    # 5 LEDs + 2 canales RGB reservados.
    packet_channels: int = 7
    reserved_channels: int = 2

    vendor_id: int = 0x1A86
    product_id: int = 0x7523


ARDUINO = ArduinoConfig()


# ============================================================
# PROCESSING
# ============================================================

@dataclass(frozen=True)
class ProcessingConfig:
    default_mode: str = "LIVE"

    # Prioridades conceptuales del planificador.
    live_priority: int = 100
    hardware_priority: int = 90
    interface_priority: int = 50
    file_priority: int = 10

    # Límites iniciales conservadores.
    max_cpu_workers: int = 2
    max_audio_queue_blocks: int = 4

    # Suavizado temporal inicial.
    attack: float = 0.65
    release: float = 0.20


PROCESSING = ProcessingConfig()


# ============================================================
# CACHE
# ============================================================

CACHE_ROOT = PROJECT_ROOT / "cache"

CACHE_PATHS = {
    "database": CACHE_ROOT / "database",
    "analyses": CACHE_ROOT / "analyses",
}

DATABASE_FILE = CACHE_PATHS["database"] / "novare.db"


# ============================================================
# MODELS
# ============================================================

MODELS_ROOT = PROJECT_ROOT / "models"
MODEL_VERSIONS_FILE = MODELS_ROOT / "model_versions.json"


# ============================================================
# VALIDATION
# ============================================================

def validate_config() -> list[str]:
    """Devuelve los problemas encontrados en la configuración."""

    errors = []

    if AUDIO.sample_rate <= 0:
        errors.append("La frecuencia de muestreo debe ser positiva.")

    if AUDIO.channels not in (1, 2):
        errors.append("Solo se admite audio mono o estéreo.")

    if AUDIO.block_size <= 0:
        errors.append("El tamaño del bloque debe ser positivo.")

    if ARDUINO.baud_rate <= 0:
        errors.append("La velocidad serial debe ser positiva.")

    if len(CHANNELS) != 5:
        errors.append("Deben existir exactamente cinco canales.")

    pins = [channel.pin for channel in CHANNELS]

    if len(pins) != len(set(pins)):
        errors.append("Hay pines Arduino duplicados.")

    if ARDUINO.packet_channels != (
        len(CHANNELS) + ARDUINO.reserved_channels
    ):
        errors.append("El protocolo serial no coincide con los canales.")

    if PROCESSING.default_mode not in ("LIVE", "FILE"):
        errors.append("El modo inicial debe ser LIVE o FILE.")

    return errors


def create_runtime_directories() -> None:
    """Crea las carpetas necesarias para los datos de ejecución."""

    for path in CACHE_PATHS.values():
        path.mkdir(parents=True, exist_ok=True)

    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
