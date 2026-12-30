# Smoke test for host.capture.PipeWireCapture using a temporary PipeWire null sink.
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from audio_sync.protocol import CHUNK_DURATION_S
from host.capture import CHUNK_PCM_BYTES, UINT32_MASK, PipeWireCapture

SINK_NAME = "sound_sync_sink"
SOURCE_NAME = f"{SINK_NAME}.monitor"
DELAY_S = 0.200
ATTACH_WAIT_S = 0.1  # give parec time to attach before playback begins
FLUSH_WAIT_S = 0.1  # give trailing chunks time to flush out of parec


# Returns the device names from `pactl list short <kind>` (e.g. "sinks" or "sources").
def _list_pactl_names(kind: str) -> list[str]:
    result = subprocess.run(
        ["pactl", "list", "short", kind],
        capture_output=True,
        text=True,
        check=True,
    )

    names = []
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) > 1:
            names.append(parts[1])
    return names


def _sink_exists(sink_name: str) -> bool:
    return sink_name in _list_pactl_names("sinks")


def _wait_for_source(source_name: str, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if source_name in _list_pactl_names("sources"):
            return True
        time.sleep(0.05)
    return False


def _load_null_sink(sink_name: str) -> str:
    result = subprocess.run(
        [
            "pactl",
            "load-module",
            "module-null-sink",
            f"sink_name={sink_name}",
            "sink_properties=device.description=SoundSync",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _unload_module(module_id: str) -> None:
    subprocess.run(["pactl", "unload-module", module_id], check=False)


# Thread-safe tracker for chunks produced by PipeWireCapture.
class CaptureStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.chunks = 0
        self.bad_sizes = 0
        self.seq_gaps = 0
        self.expected_seq = 0
        self.non_silent = 0
        self.peak = 0
        self.min_lead_ms = float("inf")
        self.max_lead_ms = float("-inf")

    # Callback passed to PipeWireCapture.on_chunk.
    def record(self, seq: int, play_at: float, pcm: bytes) -> None:
        lead_ms = (play_at - time.monotonic()) * 1000.0
        samples = np.frombuffer(pcm, dtype=np.int16)
        peak = int(np.max(np.abs(samples))) if samples.size else 0

        with self._lock:
            self.chunks += 1

            if len(pcm) != CHUNK_PCM_BYTES:
                self.bad_sizes += 1

            if seq != self.expected_seq:
                self.seq_gaps += 1
            self.expected_seq = (seq + 1) & UINT32_MASK

            if peak > 0:
                self.non_silent += 1

            self.peak = max(self.peak, peak)
            self.min_lead_ms = min(self.min_lead_ms, lead_ms)
            self.max_lead_ms = max(self.max_lead_ms, lead_ms)

    def print_summary(self, elapsed_s: float) -> bool:
        with self._lock:
            rate = self.chunks / elapsed_s if elapsed_s > 0 else 0.0
            expected_rate = 1.0 / CHUNK_DURATION_S

            print("\n--- Capture Test Summary ---")
            print(
                f"Chunks captured : {self.chunks} ({rate:.1f}/s, expected ~{expected_rate:.0f}/s)"
            )
            print(f"Chunk byte size : expected {CHUNK_PCM_BYTES}, bad={self.bad_sizes}")
            print(f"Seq gaps        : {self.seq_gaps}")
            print(
                f"Non-silent      : {self.non_silent} / {self.chunks} (peak={self.peak})"
            )
            if self.chunks > 0:
                print(
                    f"play_at lead    : {self.min_lead_ms:.2f}–{self.max_lead_ms:.2f} ms "
                    f"(target ~{DELAY_S * 1000:.0f} ms)"
                )

            return (
                self.chunks > 0
                and self.bad_sizes == 0
                and self.seq_gaps == 0
                and self.non_silent > 0
            )


def main() -> int:
    wav_path = Path(sys.argv[1] if len(sys.argv) > 1 else "test/test.wav")
    if not wav_path.exists():
        print(f"Missing {wav_path}. Run: .venv/bin/python -m tools.gen_wav")
        return 1

    stats = CaptureStats()
    capture = PipeWireCapture(
        source=SOURCE_NAME, on_chunk=stats.record, delay_s=DELAY_S
    )
    module_id: str | None = None
    play_proc: subprocess.Popen[bytes] | None = None

    try:
        if _sink_exists(SINK_NAME):
            print(f"Using existing sink: {SINK_NAME}")

        else:
            module_id = _load_null_sink(SINK_NAME)
            print(f"Created null sink '{SINK_NAME}' (module id={module_id})")

        if not _wait_for_source(SOURCE_NAME):
            print(f"ERROR: monitor source '{SOURCE_NAME}' did not appear")
            return 1

        capture.start()
        time.sleep(ATTACH_WAIT_S)

        print(
            f"Playing {wav_path} into '{SINK_NAME}' and capturing from '{SOURCE_NAME}'..."
        )
        start_time = time.monotonic()
        play_proc = subprocess.Popen(["paplay", f"--device={SINK_NAME}", str(wav_path)])
        play_proc.wait()
        time.sleep(FLUSH_WAIT_S)
        elapsed_s = time.monotonic() - start_time

    finally:
        if play_proc and play_proc.poll() is None:
            play_proc.terminate()
            play_proc.wait(timeout=1.0)
        capture.stop()

        if module_id is not None:
            _unload_module(module_id)
            print(f"Unloaded null sink module id={module_id}")

    passed = stats.print_summary(elapsed_s)
    print("RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
