import wave
from pathlib import Path

import numpy as np

from audio_sync.protocol import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH_BYTES


# Generate a 16-bit stereo test WAV (440 Hz L, 659.25 Hz R) with 20 ms fades
def gen_test_wav(path: str = "test/test.wav", dur: float = 3.0) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    time = np.arange(int(SAMPLE_RATE * dur)) / SAMPLE_RATE
    left = 0.25 * np.sin(2 * np.pi * 440.0 * time)
    right = 0.25 * np.sin(2 * np.pi * 659.25 * time)
    stereo = np.stack([left, right], axis=1)

    fade = int(0.02 * SAMPLE_RATE)
    stereo[:fade] *= np.linspace(0, 1, fade)[:, None]
    stereo[-fade:] *= np.linspace(1, 0, fade)[:, None]

    pcm = (stereo * 32767).astype(np.int16)

    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm.tobytes())


if __name__ == "__main__":
    gen_test_wav()
