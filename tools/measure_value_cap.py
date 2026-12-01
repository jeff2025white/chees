"""统计价值网络的 ±300 夹紧，以及夹住的残差能不能比子力更准。

不改 NET_POS_CAP。标签仍是整局胜负：红胜 +1、黑胜 -1、和局不计入准确率。
残差 = 夹紧前的网络分 − 子力。|残差| > 300 算被夹住。

用法：
  python tools/measure_value_cap.py
  python tools/measure_value_cap.py datasets/moonrivermasters.ocgdb.db3 --max-positions 20000
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.board import Board
from engine.constants import BLACK, START_FEN
from engine.movegen import generate_legal
from engine.value_net import (
    HIDDEN,
    MODEL_PATH,
    NET_POS_CAP,
    SIDE_FEAT,
    feature_index,
    load_file,
    material_cp,
    raw_net_cp,
    unpack_weights,
)
from tools.train_quiet_prior import iter_ocgdb_mainline

# 夹住的胜负样本少于此数，不据此声称残差更准。
_MIN_CLAMPED = 200
# 准确率至少高出这么多，才算残差比子力更准。
_ACC_MARGIN = 0.02
_RARE_CLAMP = 0.05


def recommend(clamp_rate: float, clamped_decisive: int, raw_acc: float, mat_acc: float) -> str:
    """返回 close-rare / close-sample / close-no-signal / relabel。"""
    if clamp_rate < _RARE_CLAMP:
        return "close-rare"
    if clamped_decisive < _MIN_CLAMPED:
        return "close-sample"
    if raw_acc > mat_acc + _ACC_MARGIN:
        return "relabel"
    return "close-no-signal"


def _recommend_text(code: str) -> str:
    if code == "close-rare":
        return "夹紧很少触发，放宽评估这个项目关掉。"
    if code == "close-sample":
        return "被夹住的胜负样本不够，不能说残差更准。放宽评估这个项目先关掉。"
    if code == "relabel":
        return "被夹住时，未夹紧的网络分比纯子力更能预测胜负。可以另立项改训练标签，这轮不改上限。"
    return "被夹住的残差没有比子力更准。放宽评估这个项目关掉。"


class _Scorer:
    def __init__(self, path: str):
        with open(path, "rb") as handle:
            embed, out_w, out_b = unpack_weights(handle.read())
        self.embed = np.asarray(embed, dtype=np.float32).reshape(-1, HIDDEN)
        self.out_w = np.asarray(out_w, dtype=np.float32)
        self.out_b = float(out_b)

    def raw_cp(self, cells, turn: int) -> int:
        red = np.zeros(HIDDEN, dtype=np.float32)
        black = np.zeros(HIDDEN, dtype=np.float32)
        for sq, piece in enumerate(cells):
            if not piece:
                continue
            red += self.embed[feature_index(piece, sq, False)]
            black += self.embed[feature_index(piece, sq, True)]
        if turn == BLACK:
            black += self.embed[SIDE_FEAT]
        else:
            red += self.embed[SIDE_FEAT]
        raw = self.out_b + float(np.dot(np.maximum(red, 0.0), self.out_w))
        raw -= float(np.dot(np.maximum(black, 0.0), self.out_w))
        if raw > 8000:
            raw = 8000.0
        elif raw < -8000:
            raw = -8000.0
        if raw >= 0:
            return int(raw + 0.5)
        return -int(-raw + 0.5)


def _label(result):
    if result == "1-0":
        return 1
    if result == "0-1":
        return -1
    if result == "1/2-1/2":
        return 0
    return None


def _agrees(score: int, result: int):
    if result == 0 or score == 0:
        return None
    return (score > 0) == (result > 0)


def _rate(flags) -> tuple:
    decided = [flag for flag in flags if flag is not None]
    if not decided:
        return 0.0, 0
    return sum(1 for flag in decided if flag) / len(decided), len(decided)


def collect(path: str, stride: int, max_positions: int):
    scorer = _Scorer(MODEL_PATH)
    if not load_file():
        raise RuntimeError("价值网络未装入，无法对照 raw_net_cp")
    checked = False
    rows = []
    con = sqlite3.connect(path)
    try:
        query = con.execute(
            "SELECT ID, Result, FEN, Moves2 FROM Games WHERE (ID % ?) = 0",
            (stride,),
        )
        for game_id, result, fen, blob in query:
            target = _label(result)
            if target is None:
                continue
            text = fen.strip() if fen else ""
            try:
                board = Board.from_fen(text or START_FEN)
            except ValueError:
                continue
            ply = 0
            for move in iter_ocgdb_mainline(blob):
                if move not in generate_legal(board):
                    break
                if ply % 3 == 0:
                    material = material_cp(board.cells)
                    raw = scorer.raw_cp(board.cells, board.turn)
                    if not checked:
                        if raw != raw_net_cp(board.cells, board.turn):
                            raise RuntimeError("numpy 打分与 raw_net_cp 不一致")
                        checked = True
                    rows.append((target, material, raw))
                    if len(rows) >= max_positions:
                        return rows
                board.apply(move)
                ply += 1
            if ply % 3 == 0 and len(rows) < max_positions:
                material = material_cp(board.cells)
                raw = scorer.raw_cp(board.cells, board.turn)
                rows.append((target, material, raw))
            if game_id % (stride * 200) == 0:
                print(f"id={game_id} positions={len(rows)}", flush=True)
    finally:
        con.close()
    return rows


def summarize(rows) -> dict:
    clamp_flags = []
    raw_flags = []
    mat_flags = []
    clamped_raw = []
    clamped_mat = []
    disagree_n = 0
    disagree_raw_right = 0
    for result, material, raw in rows:
        gap = raw - material
        clamped = abs(gap) > NET_POS_CAP
        clamp_flags.append(clamped)
        raw_flags.append(_agrees(raw, result))
        mat_flags.append(_agrees(material, result))
        if not clamped:
            continue
        raw_flag = _agrees(raw, result)
        mat_flag = _agrees(material, result)
        # 两边都有符号才放在同一批里比，避免一方为 0 时分母不同。
        if raw_flag is None or mat_flag is None:
            continue
        clamped_raw.append(raw_flag)
        clamped_mat.append(mat_flag)
        if (raw > 0) != (material > 0):
            disagree_n += 1
            if raw_flag:
                disagree_raw_right += 1
    raw_acc, raw_n = _rate(raw_flags)
    mat_acc, mat_n = _rate(mat_flags)
    clamped_raw_acc, clamped_n = _rate(clamped_raw)
    clamped_mat_acc, clamped_mat_n = _rate(clamped_mat)
    clamp_rate = (sum(1 for flag in clamp_flags if flag) / len(clamp_flags)) if clamp_flags else 0.0
    code = recommend(clamp_rate, clamped_n, clamped_raw_acc, clamped_mat_acc)
    return {
        "positions": len(rows),
        "clamp_rate": clamp_rate,
        "raw_acc": raw_acc,
        "raw_n": raw_n,
        "mat_acc": mat_acc,
        "mat_n": mat_n,
        "clamped_raw_acc": clamped_raw_acc,
        "clamped_n": clamped_n,
        "clamped_mat_acc": clamped_mat_acc,
        "clamped_mat_n": clamped_mat_n,
        "disagree_n": disagree_n,
        "disagree_raw_right": disagree_raw_right,
        "code": code,
    }


def main():
    parser = argparse.ArgumentParser(description="统计价值网络 ±300 夹紧")
    parser.add_argument(
        "path",
        nargs="?",
        default=os.path.join(_ROOT, "datasets", "moonrivermasters.ocgdb.db3"),
    )
    parser.add_argument("--stride", type=int, default=23)
    parser.add_argument("--max-positions", type=int, default=20000)
    args = parser.parse_args()
    rows = collect(args.path, max(1, args.stride), args.max_positions)
    stats = summarize(rows)
    print(
        f"positions={stats['positions']} clamp_rate={stats['clamp_rate']:.3f} "
        f"raw_acc={stats['raw_acc']:.3f}({stats['raw_n']}) "
        f"mat_acc={stats['mat_acc']:.3f}({stats['mat_n']})",
        flush=True,
    )
    print(
        f"clamped raw_acc={stats['clamped_raw_acc']:.3f}({stats['clamped_n']}) "
        f"mat_acc={stats['clamped_mat_acc']:.3f}({stats['clamped_mat_n']}) "
        f"disagree={stats['disagree_n']} raw_right={stats['disagree_raw_right']}",
        flush=True,
    )
    print(_recommend_text(stats["code"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
