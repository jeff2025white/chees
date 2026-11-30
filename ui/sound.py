"""棋子走动时的落子声。Windows 用系统播放，其它平台不响。"""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
import threading
import time

_LAST = 0.0
_GAP = 0.35
_PATH = None


def move_wav() -> bytes:
    """约 0.28 秒的落子声。峰值约为满幅的一半，能听清但不顶满。"""
    rate = 22050
    n = int(rate * 0.28)
    frames = bytearray()
    for i in range(n):
        t = i / rate
        env = 1.0 if t < 0.08 else math.exp(-9 * (t - 0.08))
        body = math.sin(2 * math.pi * 196 * t)
        body += 0.72 * math.sin(2 * math.pi * 392 * t)
        body += 0.4 * math.sin(2 * math.pi * 784 * t)
        noise = ((i * 17) % 100) / 100.0 - 0.5
        attack = 1.0 if t < 0.015 else math.exp(-70 * (t - 0.015))
        sample = (body * 0.62 + noise * attack) * env
        value = int(max(-32767, min(32767, sample * 11000)))
        frames += struct.pack("<h", value)
    data = bytes(frames)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        rate,
        rate * 2,
        2,
        16,
        b"data",
        len(data),
    )
    return header + data


def _wav_path() -> str:
    global _PATH
    if _PATH and os.path.isfile(_PATH):
        return _PATH
    path = os.path.join(tempfile.gettempdir(), "chesscn-move.wav")
    with open(path, "wb") as fh:
        fh.write(move_wav())
    _PATH = path
    return path


def _play_file(path: str) -> None:
    try:
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_NODEFAULT)
    except (RuntimeError, OSError):
        pass


def play_move_sound() -> None:
    """后台播放一声。间隔太近的重复触发并成一声。"""
    global _LAST
    if sys.platform != "win32":
        return
    now = time.monotonic()
    if now - _LAST < _GAP:
        return
    _LAST = now
    threading.Thread(target=_play_file, args=(_wav_path(),), daemon=True).start()
