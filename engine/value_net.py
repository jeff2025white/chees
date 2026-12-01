"""可增量更新的价值网络。

红方、黑方各有一条累加器，格子翻到「自己的底线在下」，两边共用一套向量。
对称局面在行棋方特征为零时分数是 0。走子时两条累加器只改动过的棋子；
行棋方特征只加在即将走子的那一方。前向是 ReLU 后线性输出，红方视角厘兵。

缺文件时不启用，evaluate() 仍走手写评估。
隐藏宽度必须与 ext/value.pxi 的 VALUE_H 一致。
"""

from __future__ import annotations

import array
import os
import struct

from .constants import BLACK, KING, PIECE_VALUE

HIDDEN = 128
N_KINDS = 14
N_SQUARES = 90
SIDE_FEAT = N_KINDS * N_SQUARES
N_FEAT = SIDE_FEAT + 1
CP_CLAMP = 8000
# 网络分相对子力（不含将帅）的偏移上限。小于一马，丢车换炮不能被评成优势。
NET_POS_CAP = 300
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "value_net.bin")
_MAGIC = b"XQVN"
_VERSION = 2

_EMBED = array.array("f", [0.0] * (N_FEAT * HIDDEN))
_OUT = array.array("f", [0.0] * HIDDEN)
_BIAS = 0.0
_READY = False


def feature_index(piece: int, sq: int, viewer_black: bool = False) -> int:
    """从某一视角看，棋子所在格的特征下标。

    视角方的底线翻到第 9 行。己方兵种 0..6，对方 7..13。
    """
    if viewer_black:
        row, col = divmod(sq, N_SQUARES // 10)
        sq = (9 - row) * 9 + col
    ptype = (piece & 7) - 1
    friendly = (piece >= 8) if viewer_black else (piece < 8)
    kind = ptype if friendly else 7 + ptype
    return kind * N_SQUARES + sq


def active() -> bool:
    return _READY


def embed_flat() -> array.array:
    return _EMBED


def out_weights() -> array.array:
    return _OUT


def bias() -> float:
    return _BIAS


def _round_cp(raw: float) -> int:
    if raw > CP_CLAMP:
        raw = CP_CLAMP
    elif raw < -CP_CLAMP:
        raw = -CP_CLAMP
    if raw >= 0:
        return int(raw + 0.5)
    return -int(-raw + 0.5)


def _dot_relu(acc, out_w) -> float:
    raw = 0.0
    for h in range(HIDDEN):
        x = acc[h]
        if x > 0.0:
            raw += x * out_w[h]
    return raw


def _accumulate(embed, cells, viewer_black: bool):
    acc = [0.0] * HIDDEN
    for sq, piece in enumerate(cells):
        if not piece:
            continue
        base = feature_index(piece, sq, viewer_black) * HIDDEN
        for h in range(HIDDEN):
            acc[h] += embed[base + h]
    return acc


def material_cp(cells) -> int:
    """红方视角的子力，不含将帅。与原生核 material_cp 同一算法。"""
    score = 0
    for piece in cells:
        if not piece:
            continue
        ptype = piece & 7
        if ptype == KING:
            continue
        value = PIECE_VALUE[ptype]
        score += value if piece < 8 else -value
    return score


def anchor_net(net: int, material: int) -> int:
    """位置分最多加减 NET_POS_CAP，子力差保持原符号。"""
    gap = net - material
    if gap > NET_POS_CAP:
        gap = NET_POS_CAP
    elif gap < -NET_POS_CAP:
        gap = -NET_POS_CAP
    return material + gap


def _raw_from_parts(embed, out_w, out_b, cells, turn: int) -> int:
    """夹紧前的网络分。搜索叶子用的是 anchor_net 之后的数。"""
    red = _accumulate(embed, cells, False)
    black = _accumulate(embed, cells, True)
    tempo = red if turn != BLACK else black
    base = SIDE_FEAT * HIDDEN
    for h in range(HIDDEN):
        tempo[h] += embed[base + h]
    raw = float(out_b) + _dot_relu(red, out_w) - _dot_relu(black, out_w)
    return _round_cp(raw)


def score_from_parts(embed, out_w, out_b, cells, turn: int) -> int:
    """用给定权重对局面打分。与原生核同一公式。"""
    return anchor_net(_raw_from_parts(embed, out_w, out_b, cells, turn), material_cp(cells))


def raw_net_cp(cells, turn: int) -> int:
    """当前权重下、夹紧前的网络分。统计 ±300 是否绑住时用，不进搜索。"""
    if not _READY:
        raise RuntimeError("价值网络未装入")
    return _raw_from_parts(_EMBED, _OUT, _BIAS, cells, turn)


def score_position(cells, turn: int) -> int:
    return score_from_parts(_EMBED, _OUT, _BIAS, cells, turn)


def pack_weights(embed, out_w, out_b) -> bytes:
    if len(embed) != N_FEAT * HIDDEN:
        raise ValueError("嵌入长度不对")
    if len(out_w) != HIDDEN:
        raise ValueError("输出长度不对")
    header = struct.pack("<4sIII", _MAGIC, _VERSION, HIDDEN, N_FEAT)
    body = array.array("f")
    body.extend(float(v) for v in embed)
    body.extend(float(v) for v in out_w)
    body.append(float(out_b))
    return header + body.tobytes()


def unpack_weights(raw: bytes):
    header = struct.calcsize("<4sIII")
    if len(raw) < header:
        raise ValueError("价值网络文件过短")
    magic, version, hidden, n_feat = struct.unpack_from("<4sIII", raw, 0)
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("价值网络文件头不对")
    if hidden != HIDDEN or n_feat != N_FEAT:
        raise ValueError("价值网络宽度与引擎不一致")
    need = header + (n_feat * hidden + hidden + 1) * 4
    if len(raw) != need:
        raise ValueError("价值网络文件长度不对")
    vals = array.array("f")
    vals.frombytes(raw[header:])
    embed_n = n_feat * hidden
    embed = vals[:embed_n]
    out_w = vals[embed_n:embed_n + hidden]
    out_b = float(vals[embed_n + hidden])
    return embed, out_w, out_b


def save_weights(embed, out_w, out_b, path: str = None) -> str:
    dest = path or MODEL_PATH
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as handle:
        handle.write(pack_weights(embed, out_w, out_b))
    return dest


def _store(embed, out_w, out_b) -> None:
    global _BIAS, _READY
    _EMBED[:] = array.array("f", (float(v) for v in embed))
    _OUT[:] = array.array("f", (float(v) for v in out_w))
    _BIAS = float(out_b)
    _READY = True


def _sync_native() -> None:
    try:
        from engine._xiangqi import reload_value_net
    except ImportError:
        return
    reload_value_net()


def install(embed=None, out_w=None, out_b=0.0) -> bool:
    """装入权重。embed 为 None 时关闭网络，评估退回手写。"""
    global _READY, _BIAS
    if embed is None:
        _READY = False
        _BIAS = 0.0
        _sync_native()
        return False
    _store(embed, out_w, out_b)
    _sync_native()
    return True


def load_file(path: str = None) -> bool:
    dest = path or MODEL_PATH
    try:
        with open(dest, "rb") as handle:
            raw = handle.read()
        embed, out_w, out_b = unpack_weights(raw)
    except (OSError, ValueError):
        return install(None)
    return install(embed, out_w, out_b)


def ensure_loaded() -> bool:
    if _READY:
        return True
    return load_file()
