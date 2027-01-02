import socket
import threading
import time
from collections import deque

from audio_sync.protocol import SYNC_PORT, SYNC_REPLY, SYNC_REQUEST


class ClockEstimator:
    def __init__(
        self,
        window_size: int = 16,
        offset_alpha: float = 0.2,
        rtt_alpha: float = 0.2,
        min_samples: int = 3,
    ) -> None:
        self.offset_alpha = offset_alpha
        self.rtt_alpha = rtt_alpha
        self.min_samples = min_samples

        self._samples: deque[tuple[float, float]] = deque(maxlen=window_size)
        self._offset_s: float | None = None
        self._rtt_s: float | None = None

    # Record one mini-NTP exchange; returns (rtt_s, raw_offset_s) or None if invalid.
    def add_sample(
        self, t0: float, t1: float, t2: float, t3: float
    ) -> tuple[float, float] | None:
        rtt_s = (t3 - t0) - (t2 - t1)
        if rtt_s < 0:
            return None

        raw_offset_s = ((t1 - t0) + (t2 - t3)) / 2.0
        self._samples.append((rtt_s, raw_offset_s))

        # Trust the lowest-RTT sample in the window (least asymmetric Wi-Fi delay).
        best_rtt, best_offset = self._samples[0]
        for rtt, offset in self._samples:
            if rtt < best_rtt:
                best_rtt = rtt
                best_offset = offset

        if self._offset_s is None or self._rtt_s is None:
            self._offset_s = best_offset
            self._rtt_s = rtt_s

        else:
            self._offset_s = (
                self.offset_alpha * best_offset
                + (1.0 - self.offset_alpha) * self._offset_s
            )
            self._rtt_s = self.rtt_alpha * rtt_s + (1.0 - self.rtt_alpha) * self._rtt_s
        return rtt_s, raw_offset_s

    @property
    def offset_s(self) -> float:
        return self._offset_s or 0.0

    @property
    def rtt_ms(self) -> float:
        return (self._rtt_s or 0.0) * 1000.0

    def is_synced(self) -> bool:
        return len(self._samples) >= self.min_samples

    def reset(self) -> None:
        self._samples.clear()
        self._offset_s = None
        self._rtt_s = None


# Periodically exchanges mini-NTP UDP probes with the host to track clock offset and RTT.
class ClockSync:
    def __init__(
        self,
        host: str,
        sync_port: int = SYNC_PORT,
        burst_count: int = 10,
        burst_interval_s: float = 0.05,
        probe_interval_s: float = 1.5,
        timeout_s: float = 0.2,
    ) -> None:
        self.host = host
        self.sync_port = sync_port
        self.burst_count = burst_count
        self.burst_interval_s = burst_interval_s
        self.probe_interval_s = probe_interval_s
        self.timeout_s = timeout_s

        self._estimator = ClockEstimator()
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

        self._probes_sent = 0
        self._probes_ok = 0
        self._probes_timeout = 0

    def _send_probe(self, sock: socket.socket) -> None:
        t0 = time.monotonic()
        with self._lock:
            self._probes_sent += 1

        try:
            sock.sendto(SYNC_REQUEST.pack(t0), (self.host, self.sync_port))
            data, _ = sock.recvfrom(64)

        except (TimeoutError, OSError):
            with self._lock:
                self._probes_timeout += 1
            return

        t3 = time.monotonic()
        if len(data) != SYNC_REPLY.size:
            return

        echoed_t0, t1, t2 = SYNC_REPLY.unpack(data)
        # ignore late reply from an earlier probe
        if echoed_t0 != t0:
            return

        with self._lock:
            if self._estimator.add_sample(t0, t1, t2, t3) is not None:
                self._probes_ok += 1

    # Sends a fast startup burst to lock quickly, then probes periodically.
    def _sync_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return

        for _ in range(self.burst_count):
            if self._stop_evt.is_set():
                return

            self._send_probe(sock)
            if self._stop_evt.wait(self.burst_interval_s):
                return

        while not self._stop_evt.is_set():
            self._send_probe(sock)
            self._stop_evt.wait(self.probe_interval_s)

    # Opens the UDP socket and starts the background sync thread (no-op if running).
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        with self._lock:
            self._estimator.reset()
            self._probes_sent = 0
            self._probes_ok = 0
            self._probes_timeout = 0

        self._stop_evt.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(self.timeout_s)

        self._sock = sock
        self._thread = threading.Thread(
            target=self._sync_loop, name="clock-sync", daemon=True
        )
        self._thread.start()

    # Stops the sync thread and closes the UDP socket cleanly.
    def stop(self) -> None:
        self._stop_evt.set()
        thread = self._thread
        sock = self._sock

        if thread:
            thread.join(timeout=1.0)

        if sock:
            sock.close()

        self._thread = None
        self._sock = None

    # Thread-safe clock offset (host_clock - client_clock) in seconds.
    def offset_s(self) -> float:
        with self._lock:
            return self._estimator.offset_s

    def is_synced(self) -> bool:
        with self._lock:
            return self._estimator.is_synced()

    def stats(self) -> dict:
        with self._lock:
            return {
                "synced": self._estimator.is_synced(),
                "offset_ms": self._estimator.offset_s * 1000.0,
                "rtt_ms": self._estimator.rtt_ms,
                "probes_sent": self._probes_sent,
                "probes_ok": self._probes_ok,
                "probes_timeout": self._probes_timeout,
            }
