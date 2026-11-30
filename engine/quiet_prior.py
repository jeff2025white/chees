"""安静着法先验：8100 格的 from-to 加分，只参与非吃子排序。

缺文件或全零时，排序与没有先验时相同。加分上限低于杀手着法，
不会把安静着法排到吃子或杀手前面。
"""

from __future__ import annotations

import array
import math
import os

PRIOR_SLOTS = 90 * 90
MAX_BONUS = 64
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "quiet_prior.bin")

_TABLE = [0] * PRIOR_SLOTS
_READY = False


def scores_from_counts(counts) -> list:
    """出现次数 → 0..MAX_BONUS 的对数加分。"""
    if len(counts) != PRIOR_SLOTS:
        raise ValueError(f"先验长度应为 {PRIOR_SLOTS}")
    peak = max(counts) if counts else 0
    if peak <= 0:
        return [0] * PRIOR_SLOTS
    denom = math.log1p(peak)
    scores = []
    for count in counts:
        if count <= 0:
            scores.append(0)
        else:
            bonus = int(round(MAX_BONUS * math.log1p(count) / denom))
            if bonus > MAX_BONUS:
                bonus = MAX_BONUS
            scores.append(bonus)
    return scores


def pack_scores(scores) -> bytes:
    if len(scores) != PRIOR_SLOTS:
        raise ValueError(f"先验长度应为 {PRIOR_SLOTS}")
    vals = array.array("h")
    for score in scores:
        bonus = int(score)
        if bonus < 0:
            bonus = 0
        elif bonus > MAX_BONUS:
            bonus = MAX_BONUS
        vals.append(bonus)
    return vals.tobytes()


def unpack_scores(raw: bytes) -> list:
    if len(raw) != PRIOR_SLOTS * 2:
        raise ValueError(f"先验文件长度应为 {PRIOR_SLOTS * 2} 字节")
    vals = array.array("h")
    vals.frombytes(raw)
    if len(vals) != PRIOR_SLOTS:
        raise ValueError("先验文件格数不对")
    out = []
    for score in vals:
        bonus = int(score)
        if bonus < 0:
            bonus = 0
        elif bonus > MAX_BONUS:
            bonus = MAX_BONUS
        out.append(bonus)
    return out


def save_table(scores, path: str = None) -> str:
    dest = path or MODEL_PATH
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as handle:
        handle.write(pack_scores(scores))
    return dest


def load_table(path: str = None) -> list:
    """读文件。缺失或损坏时返回全零。"""
    dest = path or MODEL_PATH
    try:
        with open(dest, "rb") as handle:
            raw = handle.read()
        return unpack_scores(raw)
    except (OSError, ValueError):
        return [0] * PRIOR_SLOTS


def install_table(scores=None, path: str = None) -> list:
    """装入本进程的表，并尽量同步到已加载的原生核。"""
    global _TABLE, _READY
    if scores is None:
        scores = load_table(path)
    if len(scores) != PRIOR_SLOTS:
        raise ValueError(f"先验长度应为 {PRIOR_SLOTS}")
    _TABLE = [int(v) if 0 <= int(v) <= MAX_BONUS else 0 for v in scores]
    _READY = True
    try:
        from engine._xiangqi import reload_quiet_prior
    except ImportError:
        return _TABLE
    reload_quiet_prior()
    return _TABLE


def ensure_loaded() -> list:
    """文件只读一次。之后 install_table 写入的表保持不变。"""
    if _READY:
        return _TABLE
    return install_table()


def table() -> list:
    return _TABLE


def bonus_at(frm: int, to: int) -> int:
    return _TABLE[frm * 90 + to]


install_table()
