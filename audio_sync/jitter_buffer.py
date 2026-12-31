import threading

from audio_sync.protocol import UINT32_MASK


# Signed difference (a - b) accounting for 32-bit wraparound.
def _seq_diff(a: int, b: int) -> int:
    uint32_mod = UINT32_MASK + 1
    uint32_mask = UINT32_MASK
    half_uint32 = uint32_mod // 2

    diff = (a - b) & uint32_mask
    if diff >= half_uint32:
        diff -= uint32_mod
    return diff


class JitterBuffer:
    def __init__(
        self,
        min_chunks: int = 5,  # pre-roll before playback (50 ms at 10 ms/chunk)
        max_chunks: int = 64,  # upper bound on stored chunks (640 ms)
        reset_threshold: int = 200,  # jump bigger than ~2 s => host restarted
    ) -> None:
        self.min_chunks = min_chunks
        self.max_chunks = max_chunks
        self.reset_threshold = reset_threshold

        self._lock = threading.Lock()
        self._buf: dict[int, tuple[float, bytes]] = {}
        self._expected_sequence: int | None = None

        self._dropped_late = 0
        self._dropped_missing = 0
        self._dropped_overflow = 0
        self._reset = 0

    def _reset_unlocked(self) -> None:
        self._buf.clear()
        self._expected_sequence = None

    def push(self, seq: int, play_at: float, pcm: bytes) -> None:
        with self._lock:
            seq &= UINT32_MASK
            if self._expected_sequence is None:
                self._expected_sequence = seq

            diff = _seq_diff(seq, self._expected_sequence)
            if abs(diff) > self.reset_threshold:
                self._reset_unlocked()
                self._expected_sequence = seq
                self._reset += 1
                self._buf[seq] = (play_at, pcm)
                return

            if diff < 0:
                self._dropped_late += 1
                return

            if seq in self._buf:
                return

            while len(self._buf) >= self.max_chunks:
                self._buf.pop(self._expected_sequence, None)
                self._expected_sequence = (self._expected_sequence + 1) & UINT32_MASK
                self._dropped_overflow += 1

            if _seq_diff(seq, self._expected_sequence) < 0:
                self._dropped_overflow += 1
                return
            self._buf[seq] = (play_at, pcm)

    def pop(self) -> tuple[float, bytes] | None:
        with self._lock:
            if self._expected_sequence is None:
                return None

            item = self._buf.pop(self._expected_sequence, None)
            self._expected_sequence = (self._expected_sequence + 1) & UINT32_MASK

            if item is None:
                self._dropped_missing += 1
            return item

    def is_ready(self) -> bool:
        with self._lock:
            return len(self._buf) >= self.min_chunks

    def reset(self) -> None:
        with self._lock:
            self._reset_unlocked()

    def stats(self) -> dict:
        with self._lock:
            return {
                "buffered_chunks": len(self._buf),
                "dropped_late": self._dropped_late,
                "dropped_missing": self._dropped_missing,
                "dropped_overflow": self._dropped_overflow,
                "resets": self._reset,
            }
