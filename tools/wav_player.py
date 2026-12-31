import queue
import sys
import threading
import time
import wave

import numpy as np
import sounddevice as sd

from audio_sync.protocol import CHUNK_FRAMES, DTYPE, SAMPLE_WIDTH_BYTES


class WavPlayer:
    # Plays a 16-bit PCM WAV file in fixed chunks via a sounddevice callback.
    def __init__(self, path: str, device=None) -> None:
        self.path = path
        self.device = device

        with wave.open(path, "rb") as wav_file:
            if wav_file.getsampwidth() != SAMPLE_WIDTH_BYTES:
                raise ValueError("Only 16-bit PCM WAV files are supported")
            self.channels = wav_file.getnchannels()
            self.sample_rate = wav_file.getframerate()

        # Queue holds type ndarray
        self._q = queue.Queue(maxsize=32)

        self._remaining = np.empty((0, self.channels), dtype=np.int16)
        self._finished = threading.Event()
        self._stop_evt = threading.Event()
        self.underruns = 0

    # Producer thread: reads fixed-size PCM chunks into the queue, then sends None for EOF
    def _reader(self) -> None:
        with wave.open(self.path, "rb") as wav_file:
            while not self._stop_evt.is_set():
                raw = wav_file.readframes(CHUNK_FRAMES)
                if not raw:
                    break

                chunk = np.frombuffer(raw, dtype=np.int16).reshape(-1, self.channels)
                self._q.put(chunk)
        self._q.put(None)

    # PortAudio callback: fills outdata non-blockingly, zero-pads on underrun/EOF
    def _callback(self, outdata, frames, time_info, status) -> None:
        if status.output_underflow:
            self.underruns += 1

        written = 0
        if len(self._remaining) > 0:
            take = min(frames, len(self._remaining))
            outdata[:take] = self._remaining[:take]
            self._remaining = self._remaining[take:]
            written += take

        while written < frames:
            try:
                chunk = self._q.get_nowait()

            except queue.Empty:
                self.underruns += 1
                outdata[written:] = 0
                return

            if chunk is None:
                outdata[written:] = 0
                self._finished.set()
                raise sd.CallbackStop()

            need = frames - written
            if len(chunk) <= need:
                outdata[written : written + len(chunk)] = chunk
                written += len(chunk)

            else:
                outdata[written:] = chunk[:need]
                self._remaining = chunk[need:]
                written = frames

    # Starts reader thread, pre-fills queue, and streams audio until finished
    def play(self) -> None:
        reader = threading.Thread(target=self._reader, name="wav-reader", daemon=True)
        reader.start()

        while self._q.qsize() < 4 and reader.is_alive():
            time.sleep(0.005)

        with sd.OutputStream(
            samplerate=self.sample_rate,
            blocksize=CHUNK_FRAMES,
            device=self.device,
            channels=self.channels,
            dtype=DTYPE,
            callback=self._callback,
            finished_callback=self._finished.set,
        ):
            self._finished.wait()

        self._stop_evt.set()
        reader.join(timeout=1.0)
        print(f"Finished. Underruns: {self.underruns}")


if __name__ == "__main__":
    path = "test/test.wav"

    if len(sys.argv) > 1:
        path = sys.argv[1]
    player = WavPlayer(path)
    player.play()
