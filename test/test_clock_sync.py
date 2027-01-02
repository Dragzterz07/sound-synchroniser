import socket
import threading
import time

from audio_sync.clock_sync import ClockEstimator, ClockSync
from audio_sync.protocol import SYNC_REPLY, SYNC_REQUEST

# 1. Defaults before any samples arrive
est = ClockEstimator(window_size=4, offset_alpha=0.2, rtt_alpha=0.2, min_samples=3)
assert est.offset_s == 0.0
assert est.rtt_ms == 0.0
assert not est.is_synced()

# 2. Exact offset and RTT (host = client + 50.0 s, 5 ms each way, 2 ms host work)
res = est.add_sample(50.000, 100.005, 100.007, 50.012)
assert res is not None

rtt_s, raw_offset_s = res
assert abs(rtt_s - 0.010) < 1e-9
assert abs(raw_offset_s - 50.0) < 1e-9
assert abs(est.offset_s - 50.0) < 1e-9
assert abs(est.rtt_ms - 10.0) < 1e-6
assert not est.is_synced()

# 3. Asymmetric Wi-Fi spike (5 ms up, 40 ms down) ignored by min-RTT selection
res_spike = est.add_sample(51.000, 101.005, 101.007, 51.047)
assert res_spike is not None
assert abs(res_spike[0] - 0.045) < 1e-9
assert abs(est.offset_s - 50.0) < 1e-9

# RTT EWMA still moves toward the new RTT: 0.2 * 45 + 0.8 * 10 = 17 ms
assert abs(est.rtt_ms - 17.0) < 1e-6
assert not est.is_synced()

# 4. Negative RTT rejected without affecting state or synced status
before_len = len(est._samples)
assert est.add_sample(10.0, 60.0, 60.010, 10.005) is None
assert len(est._samples) == before_len
assert not est.is_synced()

# 5. Third valid sample flips is_synced() to True
est.add_sample(52.000, 102.005, 102.005, 52.010)
assert est.is_synced()

# 6. reset() clears all state back to unsynced defaults
est.reset()
assert est.offset_s == 0.0
assert est.rtt_ms == 0.0
assert not est.is_synced()
assert len(est._samples) == 0

# 7. Better RTT replaces old estimate via EWMA
est2 = ClockEstimator(window_size=2, offset_alpha=0.5, rtt_alpha=0.5, min_samples=1)
est2.add_sample(0.000, 10.010, 10.010, 0.020)  # rtt=20 ms, offset=10.0 s
est2.add_sample(1.000, 12.005, 12.005, 1.010)  # rtt=10 ms, offset=11.0 s (best!)

assert abs(est2.offset_s - 10.5) < 1e-9  # 0.5 * 11.0 + 0.5 * 10.0
assert est2.is_synced()

# 8. Sliding window respects window_size
est3 = ClockEstimator(window_size=3)
for i in range(6):
    est3.add_sample(float(i), float(i) + 5.005, float(i) + 5.005, float(i) + 0.010)
assert len(est3._samples) == 3

# 9. ClockSync loopback UDP test with synthetic +25.0 s host clock offset
FAKE_OFFSET_S = 25.0
stop_host = threading.Event()
host_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
host_sock.bind(("127.0.0.1", 0))
host_sock.settimeout(0.1)
port = host_sock.getsockname()[1]


def _fake_responder() -> None:
    while not stop_host.is_set():
        try:
            data, addr = host_sock.recvfrom(64)

        except TimeoutError:
            continue

        if len(data) != SYNC_REQUEST.size:
            continue

        t1 = time.monotonic() + FAKE_OFFSET_S
        (t0,) = SYNC_REQUEST.unpack(data)
        t2 = time.monotonic() + FAKE_OFFSET_S
        host_sock.sendto(SYNC_REPLY.pack(t0, t1, t2), addr)


host_thread = threading.Thread(target=_fake_responder, daemon=True)
host_thread.start()

sync = ClockSync(
    host="127.0.0.1",
    sync_port=port,
    burst_count=5,
    burst_interval_s=0.02,
    probe_interval_s=0.5,
    timeout_s=0.1,
)

try:
    sync.start()
    deadline = time.monotonic() + 1.0
    while not sync.is_synced() and time.monotonic() < deadline:
        time.sleep(0.02)

    assert sync.is_synced()
    assert abs(sync.offset_s() - FAKE_OFFSET_S) < 0.010
    s = sync.stats()
    assert s["synced"] is True
    assert s["probes_ok"] >= 3
    assert s["probes_timeout"] == 0

finally:
    sync.stop()
    stop_host.set()
    host_thread.join(timeout=1.0)
    host_sock.close()

assert sync._thread is None

print("ALL CLOCK SYNC CHECKS PASSED")
