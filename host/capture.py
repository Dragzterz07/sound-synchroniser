import subprocess
import threading
import time
from collections.abc import Callable

from audio_sync.protocol import (
    CHANNELS,
    CHUNK_DURATION_S,
    CHUNK_FRAMES,
    SAMPLE_RATE,
    SAMPLE_WIDTH_BYTES,
)

CHUNK_PCM_BYTES = CHUNK_FRAMES * CHANNELS * SAMPLE_WIDTH_BYTES  # 1920 bytes for 10 ms
CHUNK_LATENCY_MS = int(CHUNK_DURATION_S * 1000)
UINT32_MASK = 0xFFFFFFFF


# Pipe reads can return fewer bytes than requested; loop until `size` bytes arrive or EOF.
def _read_exact(stream, size: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < size:
        part = stream.read(size - len(buf))
        if not part:
            return None
        buf.extend(part)
    return bytes(buf)


# Captures fixed-size raw 16-bit stereo PCM chunks from a PipeWire/PulseAudio source.
class PipeWireCapture:
    # Configure the monitor source, chunk callback, and playback delay.
    def __init__(
        self,
        source: str = "sound_sync_sink.monitor",
        on_chunk: Callable[[int, float, bytes], None] | None = None,
        delay_s: float = 0.200,
    ) -> None:
        self.source = source
        self.on_chunk = on_chunk
        self.delay_s = delay_s
        self._stop_evt = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    # Reads PCM chunks from parec, stamps play_at, and invokes on_chunk.
    def _capture_loop(self) -> None:
        assert self._proc and self._proc.stdout
        seq = 0

        while not self._stop_evt.is_set():
            pcm = _read_exact(self._proc.stdout, CHUNK_PCM_BYTES)
            if pcm is None:
                break

            play_at = time.monotonic() + self.delay_s
            if self.on_chunk:
                self.on_chunk(seq, play_at, pcm)

            seq = (seq + 1) & UINT32_MASK  # wrap cleanly for the uint32 header

    # Spawns parec and starts the background capture thread (no-op if already running).
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        self._stop_evt.clear()
        cmd = [
            "parec",
            f"--device={self.source}",
            "--raw",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={CHANNELS}",
            f"--latency-msec={CHUNK_LATENCY_MS}",
        ]
        # bufsize=0 avoids Python adding extra buffering delay on top of parec.
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)
        self._thread = threading.Thread(
            target=self._capture_loop, name="pw-capture", daemon=True
        )
        self._thread.start()

    # Stops the capture thread, terminates parec (with kill fallback), and closes stdout.
    def stop(self) -> None:
        self._stop_evt.set()
        proc = self._proc
        thread = self._thread

        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        if thread:
            thread.join(timeout=1.0)

        if proc and proc.stdout:
            proc.stdout.close()

        self._proc = None
        self._thread = None
