"""从对局抽出短开局谱，并用搜索丢掉漏着。

只保留前 10 个半步。每个局面最多两条常见着（至少 300 局、且不少于该局面的 8%）。
三条经典主线和起手的炮八平五总会拿去过滤，频率不够也看一眼。
固定深度 6。候选着比搜索首选差过一马（400 厘兵）就丢掉，这条谱不再往下延。
搜索没走完目标深度时不丢，避免用浅层分误杀。

用法：
  python tools/build_opening_book.py
  python tools/build_opening_book.py --count-only
  python tools/build_opening_book.py datasets/moonrivermasters.ocgdb.db3
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.board import Board
from engine.book import (
    BLUNDER_MARGIN_CP,
    _LINES,
    _START_ALTS_RED,
    _pos_key,
    exceeds_blunder_margin,
    iccs_to_move,
)
from engine.constants import START_FEN
from engine.movegen import generate_legal
from engine.notation import move_to_iccs
from engine.search import search
from tools.train_quiet_prior import iter_ocgdb_mainline

MAX_PLY = 10
MIN_COUNT = 300
MIN_SHARE = 0.08
TOP_K = 2
SEARCH_DEPTH = 6
TIME_LIMIT = 8.0
_START_PLACEMENT = START_FEN.split()[0]
_OUT = os.path.join(_ROOT, "engine", "book_openings.json")


def _is_standard_start(fen: str) -> bool:
    text = (fen or "").strip()
    if not text:
        return True
    parts = text.split()
    if parts[0] != _START_PLACEMENT:
        return False
    return len(parts) < 2 or parts[1] == "w"


def _count_span(job):
    path, lo, hi, max_ply = job
    counts = defaultdict(Counter)
    games = used = skipped = 0
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT FEN, Moves2 FROM Games WHERE ID BETWEEN ? AND ?",
            (lo, hi),
        )
        for fen, blob in rows:
            games += 1
            if not _is_standard_start(fen):
                skipped += 1
                continue
            board = Board.from_fen(START_FEN)
            ok = False
            for ply, move in enumerate(iter_ocgdb_mainline(blob)):
                if ply >= max_ply:
                    break
                if move not in generate_legal(board):
                    break
                ok = True
                counts[_pos_key(board.to_fen())][move_to_iccs(move)] += 1
                board.apply(move)
            if ok:
                used += 1
            else:
                skipped += 1
    finally:
        con.close()
    packed = {key: dict(bucket) for key, bucket in counts.items()}
    return packed, games, used, skipped


def _merge_counts(parts):
    counts = defaultdict(Counter)
    games = used = skipped = 0
    for packed, g, u, s in parts:
        games += g
        used += u
        skipped += s
        for key, bucket in packed.items():
            counts[key].update(bucket)
    return counts, games, used, skipped


def collect_counts(path: str, workers: int):
    con = sqlite3.connect(path)
    try:
        lo, hi = con.execute("SELECT MIN(ID), MAX(ID) FROM Games").fetchone()
    finally:
        con.close()
    if lo is None:
        return defaultdict(Counter), 0, 0, 0
    workers = max(1, workers)
    span = hi - lo + 1
    if workers == 1 or span < 2000:
        packed, games, used, skipped = _count_span((path, lo, hi, MAX_PLY))
        return _merge_counts([(packed, games, used, skipped)])
    chunk = max(2000, (span + workers * 4 - 1) // (workers * 4))
    jobs = []
    start = lo
    while start <= hi:
        end = min(hi, start + chunk - 1)
        jobs.append((path, start, end, MAX_PLY))
        start = end + 1
    parts = []
    done = 0
    with Pool(workers) as pool:
        for part in pool.imap_unordered(_count_span, jobs):
            parts.append(part)
            done += 1
            print(f"chunks {done}/{len(jobs)}", flush=True)
    return _merge_counts(parts)


def _classic_moves():
    """红先经典谱在每个局面上的下一手。频率不够也要拿去过滤。"""
    index = defaultdict(list)
    for _name, seq, _weight in _LINES:
        board = Board.from_fen(START_FEN)
        for iccs in seq:
            key = _pos_key(board.to_fen())
            if iccs not in index[key]:
                index[key].append(iccs)
            board.apply(iccs_to_move(iccs))
    start_key = _pos_key(Board.from_fen(START_FEN).to_fen())
    for iccs, _weight in _START_ALTS_RED:
        if iccs not in index[start_key]:
            index[start_key].append(iccs)
    return index


def _select(bucket: Counter, classics: list) -> list:
    """返回 [(iccs, count), ...]，常见着在前，经典着补在后面。"""
    visits = sum(bucket.values())
    chosen = []
    seen = set()
    for iccs, count in bucket.most_common():
        if len(chosen) >= TOP_K:
            break
        if count < MIN_COUNT or visits <= 0 or count < visits * MIN_SHARE:
            continue
        chosen.append((iccs, count))
        seen.add(iccs)
    for iccs in classics:
        if iccs in seen:
            continue
        chosen.append((iccs, int(bucket.get(iccs, 0))))
        seen.add(iccs)
    return chosen


def _finished(outcome, depth: int) -> bool:
    if outcome.best_move is None or outcome.depth < depth:
        return False
    return outcome.stop in ("done", "mate")


def _filter_candidates(board, candidates: list) -> list:
    """丢掉比首选差过一马的着。深度没走完则整组保留。"""
    if not candidates:
        return []
    best = search(
        board,
        time_limit=TIME_LIMIT,
        max_depth=SEARCH_DEPTH,
        top_n=0,
        fill_pv=False,
    )
    if not _finished(best, SEARCH_DEPTH):
        print(
            f"  保留 {len(candidates)} 着：搜索深度 {best.depth}，未到 {SEARCH_DEPTH}",
            flush=True,
        )
        return list(candidates)
    kept = []
    for iccs, count in candidates:
        move = iccs_to_move(iccs)
        if move not in generate_legal(board):
            print(f"  丢掉非法 {iccs}", flush=True)
            continue
        if move == best.best_move:
            kept.append((iccs, count))
            continue
        board.apply(move)
        try:
            reply = search(
                board,
                time_limit=TIME_LIMIT,
                max_depth=SEARCH_DEPTH - 1,
                top_n=0,
                fill_pv=False,
            )
        finally:
            board.undo()
        if not _finished(reply, SEARCH_DEPTH - 1):
            print(f"  保留 {iccs}：应着深度 {reply.depth}，未到 {SEARCH_DEPTH - 1}", flush=True)
            kept.append((iccs, count))
            continue
        cand_cp = -reply.score
        if exceeds_blunder_margin(best.score, cand_cp):
            print(
                f"  丢掉 {iccs}：首选 {move_to_iccs(best.best_move)} "
                f"{best.score}，这手 {cand_cp}，差 {best.score - cand_cp}",
                flush=True,
            )
            continue
        kept.append((iccs, count))
    return kept


def _line_name(moves: list, serial: int) -> str:
    iccs_list = [iccs for iccs, _count in moves]
    for name, seq, _weight in _LINES:
        if iccs_list == list(seq):
            return name
        if iccs_list[:len(seq)] == list(seq):
            return f"{name}·{iccs_list[len(seq)]}"
    family = {
        "h3e3": "中炮",
        "b3e3": "炮八平五",
        "c4c5": "兵七进一",
        "g4g5": "兵三进一",
    }.get(iccs_list[0] if iccs_list else "", "其他")
    second = iccs_list[1] if len(iccs_list) > 1 else "起手"
    return f"{family}·{second}·{serial}"


def build_lines(counts, classics):
    lines = []
    seen_paths = set()

    def visit(board, prefix):
        if len(prefix) >= MAX_PLY:
            return
        key = _pos_key(board.to_fen())
        chosen = _select(counts.get(key, Counter()), classics.get(key, []))
        legal = set(generate_legal(board))
        chosen = [(iccs, count) for iccs, count in chosen if iccs_to_move(iccs) in legal]
        if not chosen:
            return
        print(f"过滤 ply={len(prefix)} 候选 {len(chosen)} {key[:48]}", flush=True)
        kept = _filter_candidates(board, chosen)
        if not kept:
            return
        for iccs, count in kept:
            nxt = prefix + [(iccs, max(int(count), 1))]
            board.apply(iccs_to_move(iccs))
            before = len(lines)
            visit(board, nxt)
            board.undo()
            if len(lines) == before:
                path = tuple(item[0] for item in nxt)
                if path not in seen_paths:
                    seen_paths.add(path)
                    lines.append(nxt)

    visit(Board.from_fen(START_FEN), [])
    named = []
    for serial, moves in enumerate(lines, start=1):
        named.append({"name": _line_name(moves, serial), "moves": moves})
    return named


def _count_tree(counts, classics) -> int:
    nodes = 0

    def visit(board, ply):
        nonlocal nodes
        if ply >= MAX_PLY:
            return
        key = _pos_key(board.to_fen())
        chosen = _select(counts.get(key, Counter()), classics.get(key, []))
        legal = set(generate_legal(board))
        chosen = [(iccs, count) for iccs, count in chosen if iccs_to_move(iccs) in legal]
        if not chosen:
            return
        nodes += 1
        for iccs, _count in chosen:
            board.apply(iccs_to_move(iccs))
            visit(board, ply + 1)
            board.undo()

    visit(Board.from_fen(START_FEN), 0)
    return nodes


def main():
    parser = argparse.ArgumentParser(description="生成带漏着过滤的短开局库")
    parser.add_argument(
        "path",
        nargs="?",
        default=os.path.join(_ROOT, "datasets", "moonrivermasters.ocgdb.db3"),
    )
    parser.add_argument("--count-only", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default=_OUT)
    args = parser.parse_args()
    workers = args.workers
    if workers <= 0:
        workers = max(1, (os.cpu_count() or 2) - 2)
    counts, games, used, skipped = collect_counts(args.path, workers)
    classics = _classic_moves()
    nodes = _count_tree(counts, classics)
    print(
        f"games={games} used={used} skipped={skipped} "
        f"positions={len(counts)} filter_nodes={nodes}",
        flush=True,
    )
    if args.count_only:
        return 0
    lines = build_lines(counts, classics)
    if not lines:
        raise SystemExit("过滤后没有谱，不写开局库文件")
    payload = {
        "margin_cp": BLUNDER_MARGIN_CP,
        "depth": SEARCH_DEPTH,
        "max_ply": MAX_PLY,
        "min_count": MIN_COUNT,
        "min_share": MIN_SHARE,
        "lines": lines,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"lines={len(lines)} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
