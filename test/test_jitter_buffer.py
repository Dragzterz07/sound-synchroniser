from audio_sync.jitter_buffer import JitterBuffer, _seq_diff
from audio_sync.protocol import UINT32_MASK

# 1. _seq_diff wraparound
assert _seq_diff(0, UINT32_MASK) == 1
assert _seq_diff(UINT32_MASK, 0) == -1
assert _seq_diff(5, 4) == 1
assert _seq_diff(4, 5) == -1

# 2. pop() before any push returns None safely
jb = JitterBuffer(min_chunks=3, max_chunks=4, reset_threshold=100)
assert jb.pop() is None
assert not jb.is_ready()

# 3. in-order + is_ready
jb.push(10, 1.0, b"a")
jb.push(11, 1.1, b"b")
assert not jb.is_ready()

jb.push(12, 1.2, b"c")
assert jb.is_ready()
assert jb.pop() == (1.0, b"a")
assert jb.pop() == (1.1, b"b")
assert jb.pop() == (1.2, b"c")
assert jb.stats()["buffered_chunks"] == 0

# 4. out-of-order + duplicate + late
jb.push(13, 1.3, b"d")
jb.push(15, 1.5, b"f")
jb.push(14, 1.4, b"e")
jb.push(14, 9.9, b"dup")  # duplicate ignored
jb.push(12, 0.0, b"late")  # late dropped

assert jb.pop() == (1.3, b"d")
assert jb.pop() == (1.4, b"e")
assert jb.pop() == (1.5, b"f")
assert jb.stats()["dropped_late"] == 1

# 5. missing packet gap
jb.push(16, 1.6, b"g")
jb.push(18, 1.8, b"i")

assert jb.pop() == (1.6, b"g")
assert jb.pop() is None
assert jb.pop() == (1.8, b"i")
assert jb.stats()["dropped_missing"] == 1

# 6. overflow evicts oldest and keeps len <= max_chunks
for s in range(19, 25):
    jb.push(s, float(s), f"p{s}".encode())

assert jb.stats()["buffered_chunks"] == 4
assert jb.stats()["dropped_overflow"] == 2
assert jb.pop() == (21.0, b"p21")

# 7. overflow when expected_sequence is a missing gap + gap arrives late
jb2 = JitterBuffer(max_chunks=3, reset_threshold=100)
jb2.push(1, 1.0, b"1")
jb2.push(2, 2.0, b"2")
jb2.push(3, 3.0, b"3")
jb2.reset()
jb2.push(0, 0.0, b"0")
jb2.pop()  # expected is now 1
jb2.push(2, 2.0, b"2")
jb2.push(3, 3.0, b"3")
jb2.push(4, 4.0, b"4")  # buf={2,3,4}, expected=1 (missing!)
jb2.push(1, 1.0, b"1")  # evicts missing 1 & 2, expected=3, post-loop guard drops 1

assert jb2.stats()["buffered_chunks"] == 2
assert jb2.pop() == (3.0, b"3")

# 8. reset on huge forward jump & backward jump (host restart to 0)
jb.push(5000, 50.0, b"fwd")
assert jb.stats()["resets"] == 1
assert jb.pop() == (50.0, b"fwd")

jb.push(0, 0.0, b"restart")
assert jb.stats()["resets"] == 2
assert jb.pop() == (0.0, b"restart")

# 9. uint32 wraparound sequence
jb3 = JitterBuffer(max_chunks=8, reset_threshold=100)
for s in (UINT32_MASK - 1, UINT32_MASK, 0, 1):
    jb3.push(s, float(s), str(s).encode())

expected = [str(s).encode() for s in (UINT32_MASK - 1, UINT32_MASK, 0, 1)]
for want in expected:
    item = jb3.pop()
    assert item is not None
    assert item[1] == want
assert jb3.stats()["dropped_late"] == 0
assert jb3.stats()["resets"] == 0

print("ALL JITTER BUFFER CHECKS PASSED")
