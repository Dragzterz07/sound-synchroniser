import struct

SAMPLE_RATE = 48000
CHANNELS = 2
DTYPE = "int16"
SAMPLE_WIDTH_BYTES = 2
CHUNK_FRAMES = 480  # 10 ms at 48 kHz
CHUNK_DURATION_S = CHUNK_FRAMES / SAMPLE_RATE
CHUNK_LATENCY_MS = int(CHUNK_DURATION_S * 1000)
CHUNK_PCM_BYTES = CHUNK_FRAMES * CHANNELS * SAMPLE_WIDTH_BYTES  # 1920 bytes for 10 ms
UINT32_MASK = 0xFFFFFFFF

AUDIO_PORT = 50005
SYNC_PORT = 50006

SYNC_REQUEST = struct.Struct("!d")    # client sends t0 (8 bytes)
SYNC_REPLY = struct.Struct("!ddd")    # host replies t0, t1, t2 (24 bytes)

# Network byte order: uint32 seq (4 bytes) + float64 play_at (8 bytes)
HEADER = struct.Struct("!Id")
HEADER_SIZE = HEADER.size
