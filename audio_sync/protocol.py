import struct

SAMPLE_RATE = 48000
CHANNELS = 2
DTYPE = "int16"
SAMPLE_WIDTH_BYTES = 2
CHUNK_FRAMES = 480  # 10 ms at 48 kHz
CHUNK_DURATION_S = CHUNK_FRAMES / SAMPLE_RATE

AUDIO_PORT = 50005
SYNC_PORT = 50006

# Network byte order: uint32 seq (4 bytes) + float64 play_at (8 bytes)
HEADER = struct.Struct("!Id")
HEADER_SIZE = HEADER.size
