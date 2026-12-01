"""用深度 6 的搜索分试训一张价值网络，不覆盖正在使用的 value_net.bin。

标签是本引擎走完的深度 6 分数（红方视角），不是整局胜负。
深度没走完、或分数已经进入杀棋/长将的局面丢掉。
对照看的是：在留出的局面上，谁更接近这份搜索分。

用法：
  python tools/train_search_value.py
  python tools/train_search_value.py --from-cache
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from multiprocessing import Pool

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.board import Board
from engine.constants import BLACK, RED, START_FEN
from engine.movegen import generate_legal
from engine.search import search
from engine.value_net import (
    HIDDEN,
    MODEL_PATH,
    N_FEAT,
    NET_POS_CAP,
    SIDE_FEAT,
    _raw_from_parts,
    anchor_net,
    material_cp,
    save_weights,
    unpack_weights,
)
from tools.train_quiet_prior import iter_ocgdb_mainline
from tools.train_value_net import _calibrate, _pack_views

_DEPTH = 6
_TIME_LIMIT = 2.0
_SCORE_CAP = 3500
_PLY_AT = (12, 30, 48)
_ID_MOD = 97
_ANCHOR = 0.15
_CACHE = os.path.join(_ROOT, "datasets", "search_value_labels.npz")
_OUT = os.path.join(_ROOT, "engine", "models", "value_net_search.bin")


def _label_span(job):
    path, lo, hi = job
    cells_out = []
    turns = []
    labels = []
    materials = []
    held = []
    tried = kept = 0
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT ID, FEN, Moves2 FROM Games WHERE ID BETWEEN ? AND ? AND (ID % ?) = 0",
            (lo, hi, _ID_MOD),
        )
        for game_id, fen, blob in rows:
            text = fen.strip() if fen else ""
            try:
                board = Board.from_fen(text or START_FEN)
            except ValueError:
                continue
            ply = 0
            want = set(_PLY_AT)
            for move in iter_ocgdb_mainline(blob):
                if move not in generate_legal(board):
                    break
                if ply in want:
                    tried += 1
                    outcome = search(
                        board,
                        time_limit=_TIME_LIMIT,
                        max_depth=_DEPTH,
                        top_n=0,
                        fill_pv=False,
                    )
                    score = outcome.score
                    if (
                        outcome.depth >= _DEPTH
                        and outcome.best_move is not None
                        and abs(score) <= _SCORE_CAP
                    ):
                        red_cp = score if board.turn == RED else -score
                        cells_out.append(list(board.cells))
                        turns.append(board.turn)
                        labels.append(red_cp)
                        materials.append(material_cp(board.cells))
                        held.append(1 if game_id % 5 == 0 else 0)
                        kept += 1
                board.apply(move)
                ply += 1
                if ply > _PLY_AT[-1]:
                    break
    finally:
        con.close()
    if cells_out:
        cells = np.asarray(cells_out, dtype=np.uint8)
    else:
        cells = np.zeros((0, 90), dtype=np.uint8)
    return (
        cells,
        np.asarray(turns, dtype=np.uint8),
        np.asarray(labels, dtype=np.int16),
        np.asarray(materials, dtype=np.int16),
        np.asarray(held, dtype=np.uint8),
        tried,
        kept,
    )


def collect_labels(path: str, workers: int):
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
    tried = kept = 0
    done = 0
    with Pool(workers) as pool:
        for part in pool.imap_unordered(_label_span, jobs):
            parts.append(part)
            tried += part[5]
            kept += part[6]
            done += 1
            print(f"chunks {done}/{len(jobs)} tried={tried} kept={kept}", flush=True)
    usable = [part for part in parts if len(part[2])]
    if not usable:
        raise SystemExit("没有走完深度的搜索分")
    return {
        "cells": np.concatenate([part[0] for part in usable], axis=0),
        "turns": np.concatenate([part[1] for part in usable]),
        "labels": np.concatenate([part[2] for part in usable]),
        "materials": np.concatenate([part[3] for part in usable]),
        "held": np.concatenate([part[4] for part in usable]),
    }


def _train(pack, epochs: int):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    red_rows = []
    black_rows = []
    targets = []
    mats = []
    for cells, turn, label, material, is_held in zip(
        pack["cells"], pack["turns"], pack["labels"], pack["materials"], pack["held"]
    ):
        if is_held:
            continue
        red, black = _pack_views(cells.tolist(), int(turn))
        red_rows.append(red)
        black_rows.append(black)
        targets.append(float(label))
        mats.append(float(material))
    if len(targets) < 64:
        raise SystemExit(f"训练样本太少: {len(targets)}")
    embed = torch.nn.Embedding(N_FEAT + 1, HIDDEN, padding_idx=N_FEAT)
    out = torch.nn.Linear(HIDDEN, 1)
    torch.nn.init.normal_(embed.weight, std=0.02)
    with torch.no_grad():
        embed.weight[N_FEAT].zero_()
    torch.nn.init.zeros_(out.bias)
    torch.nn.init.normal_(out.weight, std=0.02)
    opt = torch.optim.Adam(list(embed.parameters()) + list(out.parameters()), lr=1e-2)
    red_t = torch.tensor(red_rows, dtype=torch.long)
    black_t = torch.tensor(black_rows, dtype=torch.long)
    labels_t = torch.tensor(targets)
    mat_t = torch.tensor(mats)
    n = red_t.shape[0]
    batch = 512
    for epoch in range(epochs):
        order = torch.randperm(n)
        total = 0.0
        steps = 0
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            red_acc = F.relu(embed(red_t[idx]).sum(dim=1))
            black_acc = F.relu(embed(black_t[idx]).sum(dim=1))
            raw = out(red_acc).squeeze(1) - F.linear(black_acc, out.weight).squeeze(1)
            loss = F.mse_loss(raw, labels_t[idx]) + _ANCHOR * F.mse_loss(raw, mat_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(embed.parameters()) + list(out.parameters()), 50.0
            )
            opt.step()
            with torch.no_grad():
                embed.weight[N_FEAT].zero_()
            total += float(loss.detach())
            steps += 1
        print(f"epoch {epoch + 1}/{epochs} loss={total / max(steps, 1):.4f} n={n}", flush=True)
    weight = embed.weight.detach().cpu().numpy()
    out_w = out.weight.detach().cpu().numpy().reshape(-1)
    out_b = float(out.bias.detach().cpu().numpy()[0])
    return weight[:N_FEAT].reshape(-1), out_w, out_b


def _load_net(path):
    with open(path, "rb") as handle:
        embed, out_w, out_b = unpack_weights(handle.read())
    return np.asarray(embed, dtype=np.float32), np.asarray(out_w, dtype=np.float32), float(out_b)


def _score_rows(pack, embed, out_w, out_b, mask):
    raws = []
    anchored = []
    for cells, turn in zip(pack["cells"][mask], pack["turns"][mask]):
        cell_list = cells.tolist()
        raw = _raw_from_parts(embed, out_w, out_b, cell_list, int(turn))
        raws.append(raw)
        anchored.append(anchor_net(raw, material_cp(cell_list)))
    return np.asarray(raws, dtype=np.int32), np.asarray(anchored, dtype=np.int32)


def _report(name, pred, target):
    err = np.abs(pred.astype(np.int32) - target.astype(np.int32))
    sign_ok = []
    for got, want in zip(pred, target):
        if got == 0 or want == 0:
            continue
        sign_ok.append((got > 0) == (want > 0))
    sign = sum(sign_ok) / len(sign_ok) if sign_ok else 0.0
    print(
        f"{name} mae={err.mean():.1f} median={np.median(err):.1f} sign={sign:.3f} n={len(target)}",
        flush=True,
    )
    return float(err.mean())


def evaluate(pack, embed, out_w, out_b):
    mask = pack["held"] == 1
    if int(mask.sum()) < 32:
        raise SystemExit("留出样本太少")
    target = pack["labels"][mask].astype(np.int32)
    material = pack["materials"][mask].astype(np.int32)
    old_embed, old_w, old_b = _load_net(MODEL_PATH)
    old_raw, old_anch = _score_rows(pack, old_embed, old_w, old_b, mask)
    new_raw, new_anch = _score_rows(pack, embed, out_w, out_b, mask)
    print(f"heldout={int(mask.sum())} cap={NET_POS_CAP}", flush=True)
    _report("material", material, target)
    _report("old_raw", old_raw, target)
    old_mae = _report("old_anchored", old_anch, target)
    _report("new_raw", new_raw, target)
    new_mae = _report("new_anchored", new_anch, target)
    return old_mae, new_mae


def main():
    parser = argparse.ArgumentParser(description="用深度 6 搜索分试训价值网络")
    parser.add_argument(
        "path",
        nargs="?",
        default=os.path.join(_ROOT, "datasets", "moonrivermasters.ocgdb.db3"),
    )
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.from_cache:
        cache = np.load(_CACHE)
        pack = {key: cache[key] for key in cache.files}
    else:
        workers = args.workers
        if workers <= 0:
            workers = max(1, (os.cpu_count() or 2) - 2)
        pack = collect_labels(args.path, workers)
        np.savez(_CACHE, **pack)
        print(f"cached {len(pack['labels'])} -> {_CACHE}", flush=True)
    embed, out_w, out_b = _train(pack, args.epochs)
    out_w, out_b = _calibrate(embed, out_w, out_b)
    dest = save_weights(embed, out_w, out_b, _OUT)
    print(f"candidate -> {dest}", flush=True)
    old_mae, new_mae = evaluate(pack, embed, out_w, out_b)
    if new_mae + 30 < old_mae:
        print("候选网络在夹紧后仍明显更接近搜索分。", flush=True)
    else:
        print("候选网络夹紧后没有明显更好，不替换正在使用的网络。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
