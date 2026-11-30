"""计时 Cython 原生搜索核的耗时 / NPS。

用法：
    python test/bench_native.py
    python test/bench_native.py --depth 5 --fen start
"""

import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.board import Board
from engine.constants import START_FEN
from engine.search import native_available, search


def main():
    parser = argparse.ArgumentParser(description="原生搜索核耗时")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--fen", default="start",
                        help="FEN 或 start")
    args = parser.parse_args()

    if not native_available():
        print("未编译 engine._xiangqi。")
        print("构建：pip install 'Cython>=3.0' && python setup.py build_ext --inplace")
        return 1

    fen = START_FEN if args.fen == "start" else args.fen
    board = Board.from_fen(fen)

    print(f"FEN: {board.to_fen()}")
    print(f"深度 {args.depth}")

    t0 = time.perf_counter()
    out = search(board, time_limit=1e9, max_depth=args.depth, top_n=0, fill_pv=False)
    elapsed = time.perf_counter() - t0
    nps = int(out.nodes / elapsed) if elapsed > 0 else 0
    print(f"  Native  {elapsed:7.3f}s  nodes={out.nodes:>10,}  "
          f"nps={nps:>10,}  move={out.best_move} score={out.score:+d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
