"""落子音效：WAV 可播放，过密的重复触发并成一声。"""

import os
import sys
import unittest
import wave
from io import BytesIO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui import sound


class TestMoveSound(unittest.TestCase):
    def test_wav_is_loud_knock(self):
        raw = sound.move_wav()
        with wave.open(BytesIO(raw), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            seconds = wav.getnframes() / wav.getframerate()
            self.assertGreater(seconds, 0.2)
            self.assertLess(seconds, 0.4)
            samples = wav.readframes(wav.getnframes())
        peak = max(abs(int.from_bytes(samples[i:i + 2], "little", signed=True))
                    for i in range(0, len(samples), 2))
        self.assertGreaterEqual(peak, 12000)
        self.assertLessEqual(peak, 18000)

    def test_rapid_calls_collapse(self):
        sound._LAST = sound.time.monotonic()
        stamped = sound._LAST
        sound.play_move_sound()
        self.assertEqual(sound._LAST, stamped)


if __name__ == "__main__":
    unittest.main()
