"""
NOVARE AI 0.1.0
Audio Capture Engine

Captura audio del sistema mediante parec (PipeWire/PulseAudio).
Entrega bloques NumPy estéreo sin realizar análisis musical.
"""

import logging
import queue
import subprocess
import threading
import time

import numpy as np

from config import AUDIO, PROCESSING


logger = logging.getLogger("NOVARE.AudioCapture")


class AudioCapture:
    """Capturador de audio con lectura en segundo plano."""

    def __init__(self):
        self._process = None
        self._thread = None

        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(
            maxsize=PROCESSING.max_audio_queue_blocks
        )

        self._error = None
        self._running = False
        self._dropped_blocks = 0
        self._blocks_received = 0

        self._bytes_per_sample = 4
        self._block_bytes = (
            AUDIO.block_size
            * AUDIO.channels
            * self._bytes_per_sample
        )

    # --------------------------------------------------------
    # PUBLIC PROPERTIES
    # --------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running and self._process is not None

    @property
    def error(self):
        return self._error

    @property
    def dropped_blocks(self) -> int:
        return self._dropped_blocks

    @property
    def blocks_received(self) -> int:
        return self._blocks_received

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    # --------------------------------------------------------
    # PROCESS MANAGEMENT
    # --------------------------------------------------------

    def _build_command(self) -> list[str]:
        return [
            "parec",
            f"--device={AUDIO.monitor_source}",
            f"--format={AUDIO.sample_format}",
            f"--rate={AUDIO.sample_rate}",
            f"--channels={AUDIO.channels}",
            f"--latency-msec={AUDIO.latency_ms}",
        ]

    def start(self) -> None:
        """Inicia el proceso de captura y su hilo lector."""

        with self._lock:
            if self._running:
                logger.warning("Capture is already running.")
                return

            self._stop_event.clear()
            self._error = None

            self._clear_queue()

            command = self._build_command()

            try:
                self._process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                )

            except FileNotFoundError as exc:
                self._error = "parec was not found."
                logger.exception("Audio capture executable missing.")
                raise RuntimeError(self._error) from exc

            except OSError as exc:
                self._error = str(exc)
                logger.exception("Could not start audio capture.")
                raise RuntimeError(self._error) from exc

            self._running = True

            self._thread = threading.Thread(
                target=self._capture_loop,
                name="NOVARE-AudioCapture",
                daemon=True,
            )

            self._thread.start()

            logger.info("Audio capture started.")

    def stop(self) -> None:
        """Detiene la captura y libera el proceso."""

        self._stop_event.set()

        process = self._process

        if process is not None:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=2)

                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

        thread = self._thread

        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2)

        self._process = None
        self._thread = None
        self._running = False

        logger.info("Audio capture stopped.")

    # --------------------------------------------------------
    # AUDIO READING
    # --------------------------------------------------------

    def _read_exact(self, size: int) -> bytes | None:
        """
        Lee exactamente la cantidad de bytes solicitada.

        Devuelve None si el proceso termina antes de completar
        el bloque.
        """

        if self._process is None:
            return None

        stdout = self._process.stdout

        if stdout is None:
            return None

        data = bytearray()

        while len(data) < size and not self._stop_event.is_set():
            chunk = stdout.read(size - len(data))

            if not chunk:
                return None

            data.extend(chunk)

        if len(data) != size:
            return None

        return bytes(data)

    def _capture_loop(self) -> None:
        """Lee y publica bloques continuamente."""

        try:
            while not self._stop_event.is_set():

                if self._process is None:
                    break

                if self._process.poll() is not None:
                    raise RuntimeError(
                        "parec terminated unexpectedly."
                    )

                raw_data = self._read_exact(self._block_bytes)

                if raw_data is None:
                    if not self._stop_event.is_set():
                        raise RuntimeError(
                            "Audio stream ended unexpectedly."
                        )

                    break

                received_at = time.perf_counter()
                samples = np.frombuffer(
                    raw_data,
                    dtype="<f4",
                )

                expected_samples = (
                    AUDIO.block_size * AUDIO.channels
                )

                if samples.size != expected_samples:
                    raise RuntimeError(
                        "Invalid audio block size."
                    )

                # Shape: (frames, channels)
                block = samples.reshape(
                    AUDIO.block_size,
                    AUDIO.channels,
                ).copy()

                if not np.isfinite(block).all():
                    block = np.nan_to_num(
                        block,
                        copy=False,
                    )

                self._publish_block(block, received_at)

                self._blocks_received += 1

        except Exception as exc:
            if not self._stop_event.is_set():
                self._error = str(exc)
                logger.exception("Audio capture failed.")

        finally:
            self._running = False

    # --------------------------------------------------------
    # QUEUE MANAGEMENT
    # --------------------------------------------------------

    def _publish_block(self, block: np.ndarray, received_at: float) -> None:
        """Publica el bloque y su hora monotónica de recepción."""
        item = (block, received_at)

        try:
            self._queue.put_nowait(item)

        except queue.Full:
            try:
                self._queue.get_nowait()
                self._dropped_blocks += 1

            except queue.Empty:
                pass

            try:
                self._queue.put_nowait(item)

            except queue.Full:
                self._dropped_blocks += 1

    def get_block(self, timeout: float = 0.1):
        """
        Obtiene el siguiente bloque.

        Devuelve un array NumPy con forma:
        (block_size, channels)
        """
        item = self.get_block_with_timestamp(timeout=timeout)
        return None if item is None else item[0]

    def get_block_with_timestamp(
        self,
        timeout: float = 0.1,
    ) -> tuple[np.ndarray, float] | None:
        """Devuelve el bloque y el perf_counter registrado al terminar su lectura.

        La hora refleja la recepción del bloque por el hilo de captura, no el
        instante de adquisición de las muestras en el dispositivo.
        """
        try:
            return self._queue.get(timeout=timeout)

        except queue.Empty:
            return None

    def _clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()

            except queue.Empty:
                break

    # --------------------------------------------------------
    # CONTEXT MANAGER
    # --------------------------------------------------------

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
        return False
