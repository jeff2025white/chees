"""从对局统计安静着法，写成 engine/models/quiet_prior.bin。

用法：
  python tools/train_quiet_prior.py datasets/moonrivermasters.ocgdb.db3
  python tools/train_quiet_prior.py datasets/iccs
  python tools/train_quiet_prior.py game1.txt game2.txt --max-ply 60

OCGDB 的 Moves2 是小端 uint16：from | dest << 7，格子 0..89
与本引擎相同（红方底线在下，a 路为第 0 列）。129 / 258 是变着
上、下标记，只统计主线。
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from multiprocessing import Pool

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.board import Board
from engine.book import iccs_to_move
from engine.constants import START_FEN
from engine.iccs_record import parse_cglemon_games
from engine.movegen import generate_legal
from engine.quiet_prior import PRIOR_SLOTS, save_table, scores_from_counts

# OCGDB encode2Bytes(from=dest=1) / encode2Bytes(from=dest=2)
_VAR_UP = 1 | (1 << 7)
_VAR_DOWN = 2 | (2 << 7)


def _iter_files(paths):
    for path in paths:
        if os.path.isdir(path):
            for dirpath, _dirs, names in os.walk(path):
                for name in sorted(names):
                    if name.lower().endswith((".txt", ".pgn", ".iccs")):
                        yield os.path.join(dirpath, name)
        elif path.lower().endswith((".db3", ".sqlite", ".db")):
            continue
        else:
            yield path


def _read_text(path: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            with open(path, "r", encoding=encoding) as handle:
                return handle.read()
        except UnicodeDecodeError:
            continue
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def iter_ocgdb_mainline(blob: bytes):
    """主线着法 (from, to)。变着标记改层级，变着里的着法跳过。"""
    if not blob:
        return
    level = 0
    limit = len(blob) - (len(blob) % 2)
    i = 0
    while i < limit:
        word = blob[i] | (blob[i + 1] << 8)
        i += 2
        if word == _VAR_UP:
            level += 1
            continue
        if word == _VAR_DOWN:
            level -= 1
            if level < 0:
                return
            continue
        if level:
            continue
        frm = word & 0x7F
        to = (word >> 7) & 0x7F
        if frm >= 90 or to >= 90 or frm == to:
            return
        yield frm, to


def _replay(board, moves, counts, max_ply: int):
    """计入前 max_ply 个合法半步里的安静着法。非法前缀到此为止。"""
    used = False
    quiet = 0
    ply = 0
    for move in moves:
        if ply >= max_ply:
            break
        if move not in generate_legal(board):
            break
        used = True
        ply += 1
        if not board.cells[move[1]]:
            counts[move[0] * 90 + move[1]] += 1
            quiet += 1
        board.apply(move)
    return used, quiet


def accumulate(paths, max_ply: int):
    counts = [0] * PRIOR_SLOTS
    files = games = used = quiet = skipped = 0
    for path in _iter_files(paths):
        files += 1
        for fen, moves in parse_cglemon_games(_read_text(path)):
            games += 1
            try:
                board = Board.from_fen(fen)
            except ValueError:
                skipped += 1
                continue
            parsed = []
            for iccs in moves:
                try:
                    parsed.append(iccs_to_move(iccs))
                except ValueError:
                    break
            ok, nquiet = _replay(board, parsed, counts, max_ply)
            quiet += nquiet
            if ok:
                used += 1
            else:
                skipped += 1
    return counts, files, games, used, quiet, skipped


def _ocgdb_span(job):
    path, lo, hi, max_ply = job
    counts = [0] * PRIOR_SLOTS
    games = used = quiet = skipped = 0
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT FEN, Moves2 FROM Games WHERE ID BETWEEN ? AND ?",
            (lo, hi),
        )
        for fen, blob in rows:
            games += 1
            text = fen.strip() if fen else ""
            try:
                board = Board.from_fen(text or START_FEN)
            except ValueError:
                skipped += 1
                continue
            ok, nquiet = _replay(board, iter_ocgdb_mainline(blob), counts, max_ply)
            quiet += nquiet
            if ok:
                used += 1
            else:
                skipped += 1
    finally:
        con.close()
    return counts, games, used, quiet, skipped


def accumulate_ocgdb(path: str, max_ply: int, workers: int = 1):
    con = sqlite3.connect(path)
    try:
        lo, hi = con.execute("SELECT MIN(ID), MAX(ID) FROM Games").fetchone()
    finally:
        con.close()
    if lo is None:
        return [0] * PRIOR_SLOTS, 1, 0, 0, 0, 0
    workers = max(1, workers)
    span = hi - lo + 1
    if workers == 1 or span < 2000:
        counts, games, used, quiet, skipped = _ocgdb_span((path, lo, hi, max_ply))
        return counts, 1, games, used, quiet, skipped
    chunk = max(2000, (span + workers * 4 - 1) // (workers * 4))
    jobs = []
    start = lo
    while start <= hi:
        end = min(hi, start + chunk - 1)
        jobs.append((path, start, end, max_ply))
        start = end + 1
    totals = [0] * PRIOR_SLOTS
    games = used = quiet = skipped = 0
    done = 0
    with Pool(workers) as pool:
        for counts, g, u, q, s in pool.imap_unordered(_ocgdb_span, jobs):
            for i, value in enumerate(counts):
                totals[i] += value
            games += g
            used += u
            quiet += q
            skipped += s
            done += 1
            print(
                f"chunks {done}/{len(jobs)} games={games} used={used} "
                f"skipped={skipped} quiet_moves={quiet}",
                flush=True,
            )
    return totals, 1, games, used, quiet, skipped


def accumulate_paths(paths, max_ply: int, workers: int = 1):
    totals = [0] * PRIOR_SLOTS
    files = games = used = quiet = skipped = 0
    for path in paths:
        if os.path.isdir(path):
            for dirpath, _dirs, names in os.walk(path):
                for name in sorted(names):
                    full = os.path.join(dirpath, name)
                    if name.lower().endswith((".db3", ".sqlite", ".db")):
                        part = accumulate_ocgdb(full, max_ply, workers)
                    elif name.lower().endswith((".txt", ".pgn", ".iccs")):
                        part = accumulate([full], max_ply)
                    else:
                        continue
                    _add_part(totals, part)
                    files += part[1]
                    games += part[2]
                    used += part[3]
                    quiet += part[4]
                    skipped += part[5]
            continue
        low = path.lower()
        if low.endswith((".db3", ".sqlite", ".db")):
            part = accumulate_ocgdb(path, max_ply, workers)
        else:
            part = accumulate([path], max_ply)
        _add_part(totals, part)
        files += part[1]
        games += part[2]
        used += part[3]
        quiet += part[4]
        skipped += part[5]
    return totals, files, games, used, quiet, skipped


def _add_part(totals, part):
    counts = part[0]
    for i, value in enumerate(counts):
        totals[i] += value


def main():
    parser = argparse.ArgumentParser(description="用人类对局训练安静着法先验")
    parser.add_argument("paths", nargs="+", help="OCGDB、ICCS 文件或目录")
    parser.add_argument("--max-ply", type=int, default=60, help="每局最多计入的半步")
    parser.add_argument("--workers", type=int, default=0, help="OCGDB 进程数，0 为 CPU 数减 2")
    parser.add_argument("--out", default=None, help="输出路径，默认 engine/models/quiet_prior.bin")
    args = parser.parse_args()
    workers = args.workers
    if workers <= 0:
        workers = max(1, (os.cpu_count() or 2) - 2)
    counts, files, games, used, quiet, skipped = accumulate_paths(
        args.paths, args.max_ply, workers
    )
    scores = scores_from_counts(counts)
    dest = save_table(scores, args.out)
    nonzero = sum(1 for score in scores if score)
    print(
        f"files={files} games={games} used={used} skipped={skipped} "
        f"quiet_moves={quiet} nonzero_slots={nonzero} -> {dest}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
