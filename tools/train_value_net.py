"""用人类对局的胜负训练价值网络，写成 engine/models/value_net.bin。

标签是整局结果（红胜 +1、和 0、黑胜 -1），不是本引擎的评估分。
另有一项较弱的子力锚，把车、马、炮的分差拉近现有厘兵，避免搜索的剪枝尺度失真。
不把开局出子、压兵、深入惩罚写进标签。

用法：
  python tools/train_value_net.py datasets/moonrivermasters.ocgdb.db3
"""

from __future__ import annotations

import argparse
import array
import os
import sqlite3
import sys
from multiprocessing import Pool

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.board import Board
from engine.constants import BLACK, PIECE_VALUE, RED, START_FEN
from engine.movegen import generate_legal
from engine.value_net import (
    HIDDEN,
    N_FEAT,
    SIDE_FEAT,
    feature_index,
    save_weights,
    score_from_parts,
)
from tools.train_quiet_prior import iter_ocgdb_mainline

_PAD = N_FEAT
_WIDTH = 33
_SCALE = 800.0


def _label(result):
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    if result == "1/2-1/2":
        return 0.0
    return None


def _material(cells) -> float:
    score = 0.0
    for piece in cells:
        if not piece:
            continue
        ptype = piece & 7
        if ptype == 1:
            continue
        value = PIECE_VALUE[ptype]
        score += value if piece < 8 else -value
    return score


def _pack_views(cells, turn: int):
    red = [_PAD] * _WIDTH
    black = [_PAD] * _WIDTH
    n = 0
    for sq, piece in enumerate(cells):
        if not piece:
            continue
        red[n] = feature_index(piece, sq, False)
        black[n] = feature_index(piece, sq, True)
        n += 1
    if turn == BLACK:
        black[n] = SIDE_FEAT
    else:
        red[n] = SIDE_FEAT
    return red, black


def _span(job):
    path, lo, hi = job
    red_rows = array.array("h")
    black_rows = array.array("h")
    labels = array.array("f")
    material = array.array("f")
    games = used = skipped = 0
    con = sqlite3.connect(path)
    try:
        query = con.execute(
            "SELECT Result, FEN, Moves2 FROM Games WHERE ID BETWEEN ? AND ?",
            (lo, hi),
        )
        for result, fen, blob in query:
            games += 1
            target = _label(result)
            if target is None:
                skipped += 1
                continue
            text = fen.strip() if fen else ""
            try:
                board = Board.from_fen(text or START_FEN)
            except ValueError:
                skipped += 1
                continue
            ply = 0
            ok = False
            for frm, to in iter_ocgdb_mainline(blob):
                move = (frm, to)
                if move not in generate_legal(board):
                    break
                ok = True
                if ply % 3 == 0:
                    red, black = _pack_views(board.cells, board.turn)
                    red_rows.extend(red)
                    black_rows.extend(black)
                    labels.append(target)
                    material.append(_material(board.cells))
                board.apply(move)
                ply += 1
            if ok and ply % 3 == 0:
                red, black = _pack_views(board.cells, board.turn)
                red_rows.extend(red)
                black_rows.extend(black)
                labels.append(target)
                material.append(_material(board.cells))
            if ok:
                used += 1
            else:
                skipped += 1
    finally:
        con.close()
    if not labels:
        empty = np.zeros((0, _WIDTH), dtype=np.int16)
        red = black = empty
    else:
        red = np.frombuffer(red_rows, dtype=np.int16).reshape(-1, _WIDTH).copy()
        black = np.frombuffer(black_rows, dtype=np.int16).reshape(-1, _WIDTH).copy()
    return (
        red,
        black,
        np.frombuffer(labels, dtype=np.float32).copy(),
        np.frombuffer(material, dtype=np.float32).copy(),
        games,
        used,
        skipped,
    )


def _collect(path: str, workers: int):
    con = sqlite3.connect(path)
    try:
        lo, hi = con.execute("SELECT MIN(ID), MAX(ID) FROM Games").fetchone()
    finally:
        con.close()
    workers = max(1, workers)
    span = hi - lo + 1
    chunk = max(2000, (span + workers * 4 - 1) // (workers * 4))
    jobs = []
    start = lo
    while start <= hi:
        end = min(hi, start + chunk - 1)
        jobs.append((path, start, end))
        start = end + 1
    parts = []
    games = used = skipped = 0
    done = 0
    with Pool(workers) as pool:
        for red, black, labels, material, g, u, s in pool.imap_unordered(_span, jobs):
            parts.append((red, black, labels, material))
            games += g
            used += u
            skipped += s
            done += 1
            print(
                f"chunks {done}/{len(jobs)} games={games} used={used} "
                f"skipped={skipped} positions={sum(len(p[2]) for p in parts)}",
                flush=True,
            )
    kept = [p for p in parts if len(p[2])]
    red = np.concatenate([p[0] for p in kept], axis=0)
    black = np.concatenate([p[1] for p in kept], axis=0)
    labels = np.concatenate([p[2] for p in kept], axis=0)
    material = np.concatenate([p[3] for p in kept], axis=0)
    return red, black, labels, material, games, used, skipped


def _train(red, black, labels, material, epochs: int):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    embed = torch.nn.Embedding(N_FEAT + 1, HIDDEN, padding_idx=_PAD)
    out = torch.nn.Linear(HIDDEN, 1)
    torch.nn.init.normal_(embed.weight, std=0.02)
    with torch.no_grad():
        embed.weight[_PAD].zero_()
    torch.nn.init.zeros_(out.bias)
    torch.nn.init.normal_(out.weight, std=0.02)
    opt = torch.optim.Adam(list(embed.parameters()) + list(out.parameters()), lr=1e-3)
    red_t = torch.from_numpy(red.astype(np.int64, copy=False))
    black_t = torch.from_numpy(black.astype(np.int64, copy=False))
    labels_t = torch.from_numpy(labels)
    mat_t = torch.from_numpy(material)
    n = red_t.shape[0]
    batch = 4096
    for epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        steps = 0
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            red_acc = F.relu(embed(red_t[idx]).sum(dim=1))
            black_acc = F.relu(embed(black_t[idx]).sum(dim=1))
            raw = out(red_acc).squeeze(1) - F.linear(black_acc, out.weight).squeeze(1)
            pred = torch.tanh(raw / _SCALE)
            anchored = torch.tanh(mat_t[idx] / _SCALE)
            loss = F.mse_loss(pred, labels_t[idx]) + 0.35 * F.mse_loss(pred, anchored)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                embed.weight[_PAD].zero_()
            total += float(loss.detach())
            steps += 1
        print(f"epoch {epoch + 1}/{epochs} loss={total / max(steps, 1):.4f}", flush=True)
    weight = embed.weight.detach().cpu().numpy()
    out_w = out.weight.detach().cpu().numpy().reshape(-1)
    out_b = float(out.bias.detach().cpu().numpy()[0])
    return weight, out_w, out_b


def _calibrate(flat, out_w, out_b):
    """开局拿掉一车的分差拉到约 1000。只缩放输出层，对称性不受常数项破坏。"""
    board = Board.from_fen(START_FEN)
    start = score_from_parts(flat, out_w, out_b, board.cells, RED)
    without_red = list(board.cells)
    without_red[81] = 0
    without_black = list(board.cells)
    without_black[0] = 0
    red_delta = start - score_from_parts(flat, out_w, out_b, without_red, RED)
    black_delta = start - score_from_parts(flat, out_w, out_b, without_black, RED)
    print(f"start_cp={start} red_rook={red_delta} black_rook={black_delta}")
    if red_delta < 80:
        print("calibrate skipped: rook signal too small")
        return out_w, out_b
    scale = 1000.0 / red_delta
    return out_w * scale, out_b * scale


def main():
    parser = argparse.ArgumentParser(description="用人类对局胜负训练价值网络")
    parser.add_argument("path", help="OCGDB 的 db3 路径")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    workers = args.workers
    if workers <= 0:
        workers = max(1, (os.cpu_count() or 2) - 2)
    red, black, labels, material, games, used, skipped = _collect(args.path, workers)
    print(
        f"games={games} used={used} skipped={skipped} positions={len(labels)}",
        flush=True,
    )
    weight, out_w, out_b = _train(red, black, labels, material, args.epochs)
    embed = weight[:N_FEAT].reshape(-1)
    out_w, out_b = _calibrate(embed, out_w, out_b)
    dest = save_weights(embed, out_w, out_b, args.out)
    board = Board.from_fen(START_FEN)
    opening = score_from_parts(embed, out_w, out_b, board.cells, RED)
    print(f"start_cp={opening} -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
