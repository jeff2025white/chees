# -*- coding: utf-8 -*-
"""核对某一步是送吃还是成立着法。

在仓库根目录运行：

  python .cursor/skills/xiangqi-move-audit/scripts/audit_move.py ^
    --image images/auto/foo.png --move "车9平8 (i8h8)"
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.board import Board  # noqa: E402
from engine.book import iccs_to_move  # noqa: E402
from engine.constants import BLACK, PIECE_VALUE, RED  # noqa: E402
from engine.decide import mirror_grid  # noqa: E402
from engine.evaluate import evaluate_for  # noqa: E402
from engine.movegen import (  # noqa: E402
    game_status,
    generate_captures,
    generate_legal,
    in_check,
    is_attacked,
)
from engine.notation import chinese_notation, move_to_iccs, piece_name  # noqa: E402
from engine.recognize import analyze_image  # noqa: E402
from engine.search import search  # noqa: E402

ICCS_RE = re.compile(r"([a-i](?:10|[1-9]))([a-i](?:10|[1-9]))", re.I)


def find_image(text: str) -> Path:
    raw = text.strip().strip('"')
    p = Path(raw)
    if p.is_file():
        return p
    name = Path(raw.replace("\\", "/")).name
    for folder in (ROOT / "images" / "auto", ROOT / "images"):
        hit = folder / name
        if hit.is_file():
            return hit
        if folder.is_dir():
            matches = list(folder.glob(name))
            if matches:
                return matches[0]
    raise FileNotFoundError(raw)


def view_rc(sq: int, view_black: bool):
    r, c = divmod(sq, 9)
    if not view_black:
        return r, c
    return 9 - r, 8 - c


def pname(piece: int) -> str:
    if not piece:
        return "空"
    return piece_name(piece)


def resolve_move(board, text: str):
    m = ICCS_RE.search(text.replace(" ", ""))
    if m:
        iccs = (m.group(1) + m.group(2)).lower()
        return iccs_to_move(iccs), "iccs"
    want = text.split("(")[0].strip()
    want = re.sub(r"\s+", "", want)
    hits = [mv for mv in generate_legal(board) if chinese_notation(board, mv) == want]
    if len(hits) == 1:
        return hits[0], "chinese"
    return hits, "ambiguous" if hits else "miss"


def mate_replies(board):
    """当前行棋方一步将死对方的着法。"""
    found = []
    for mv in generate_legal(board):
        name = chinese_notation(board, mv)
        iccs = move_to_iccs(mv)
        board.apply(mv)
        status, _ = game_status(board)
        board.undo()
        if status == "checkmate":
            found.append((name, iccs, mv))
    return found


def load_board(analysis):
    view_black = analysis.view_side == "black"
    grid = mirror_grid(analysis.grid_str) if view_black else analysis.grid_str
    board = Board.from_grid(grid, RED)
    board.turn = BLACK if view_black else RED
    return board, view_black


def audit_captures(board, mv, view_color: int):
    victim_before = board.cells[mv[1]]
    mover_color = board.turn
    opp = BLACK if mover_color == RED else RED
    probe = board.clone()
    probe.apply(mv)
    dest = mv[1]
    attacked = is_attacked(probe, dest, opp)
    gives_check = in_check(probe, opp)
    direct_mates = mate_replies(probe)
    caps = [m for m in generate_legal(probe, opp) if m[1] == dest]
    rows = []
    for cap in caps:
        name = chinese_notation(probe, cap)
        iccs = move_to_iccs(cap)
        after = probe.clone()
        after.apply(cap)
        mates = mate_replies(after)
        backs = []
        for back in generate_captures(after, mover_color):
            if back[1] != dest:
                continue
            backs.append((chinese_notation(after, back), move_to_iccs(back),
                          PIECE_VALUE[after.cells[back[0]] & 7]))
        gain = evaluate_for(after, opp) - evaluate_for(board, opp)
        if mates:
            kind = "poisoned-mate"
        elif backs:
            kind = "exchange"
        else:
            kind = "safe-hang"
        rows.append({
            "name": name,
            "iccs": iccs,
            "from": cap[0],
            "kind": kind,
            "mates": mates,
            "backs": backs,
            "gain": gain,
            "our_static": evaluate_for(after, view_color),
        })
    if not attacked:
        tag = "not-attacked"
    elif not rows:
        tag = "attacked-illegal"
    elif any(r["kind"] == "safe-hang" for r in rows):
        tag = "safe-hang"
    elif any(r["kind"] == "poisoned-mate" for r in rows):
        tag = "poisoned-mate"
    else:
        tag = "exchange"
    return {
        "captured": victim_before,
        "attacked": attacked,
        "rows": rows,
        "tag": tag,
        "our_after": evaluate_for(probe, view_color),
        "gives_check": gives_check,
        "direct_mates": direct_mates,
    }


def fmt_pv(board, pv):
    names = []
    b = board.clone()
    for mv in pv:
        mv = tuple(mv)
        if mv not in generate_legal(b):
            names.append(move_to_iccs(mv) + "?")
            break
        names.append(chinese_notation(b, mv))
        b.apply(mv)
    return " ".join(names)


def run_engine(board, depth: int, time_limit: float):
    out = search(board.clone(), time_limit=time_limit, max_depth=depth,
                 top_n=0, fill_pv=True)
    move = out.best_move
    if move is not None:
        move = tuple(move)
    return {
        "name": chinese_notation(board, move) if move else "无",
        "iccs": move_to_iccs(move) if move else "",
        "score": out.score,
        "depth": out.depth,
        "nodes": out.nodes,
        "ms": out.elapsed_ms,
        "threads": out.threads,
        "pv": fmt_pv(board, out.pv),
    }


def opponent_replies(board, mv, depth: int, time_limit: float, limit: int = 5):
    """走完这步后，对方最好的几手（分数是对方视角）。"""
    after = board.clone()
    after.apply(mv)
    d = 1 if depth <= 2 else min(3, depth - 1)
    out = search(after, time_limit=time_limit, max_depth=d,
                 top_n=max(limit, 4), fill_pv=False)
    lines = []
    for move, score, _exact in out.ranked[:limit]:
        move = tuple(move)
        lines.append((chinese_notation(after, move), move_to_iccs(move), score))
    extra = []
    shown = {iccs for _name, iccs, _score in lines}
    for move, score, _exact in out.ranked:
        move = tuple(move)
        iccs = move_to_iccs(move)
        if iccs in shown:
            continue
        extra.append((chinese_notation(after, move), iccs, score))
    return lines, extra


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="核对一步棋是不是送吃")
    ap.add_argument("--image", default="", help="截图路径或文件名")
    ap.add_argument("--fen", default="", help="图片已不在时，用内部 FEN 代替")
    ap.add_argument("--view", default="", help="图下方是谁：black 或 red，配合 --fen")
    ap.add_argument("--move", required=True, help="中文记谱或 ICCS，可带括号")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--time", type=float, default=8.0)
    ap.add_argument("--logged-score", type=float, default=None)
    ap.add_argument("--logged-depth", type=int, default=None)
    ap.add_argument("--logged-nodes", type=int, default=None)
    ap.add_argument("--logged-ms", type=float, default=None)
    args = ap.parse_args()

    if args.fen:
        board = Board.from_fen(args.fen)
        view = (args.view or ("black" if board.turn == BLACK else "red")).lower()
        if view not in ("black", "red"):
            raise SystemExit("--view 只能是 black 或 red")
        view_black = view == "black"
        if args.view:
            board.turn = BLACK if view_black else RED
        print(f"FEN输入 view={view}")
        grid = board.to_grid()
        if view_black:
            grid = mirror_grid(grid)
        print("图网格 行0=上 列0=左")
        if view_black:
            print("黑路 987654321")
            print("红路 123456789")
        else:
            print("红路 987654321")
            print("黑路 123456789")
        print("   012345678")
        for i, line in enumerate(grid.splitlines()):
            print(f"{i}  {line}")
    else:
        if not args.image:
            raise SystemExit("需要 --image 或 --fen")
        path = find_image(args.image)
        analysis = analyze_image(str(path))
        board, view_black = load_board(analysis)
        print(f"图片 {path}")
        print(f"识别 view={analysis.view_side} 合法={'是' if analysis.valid else '否'} "
              f"红{analysis.red_count} 黑{analysis.black_count} 命中{analysis.hit}")
        if analysis.violations:
            print(f"违规 {analysis.violations}")
        print("图网格 行0=上 列0=左")
        if view_black:
            print("黑路 987654321")
            print("红路 123456789")
        else:
            print("红路 987654321")
            print("黑路 123456789")
        print("   012345678")
        for i, line in enumerate(analysis.grid_str.splitlines()):
            print(f"{i}  {line}")
    view_color = BLACK if view_black else RED
    print(f"FEN {board.to_fen()}")

    found, how = resolve_move(board, args.move)
    if how in ("ambiguous", "miss"):
        print(f"AUDIT tag=illegal 原因=找不到着法 {args.move!r} 匹配{len(found)}")
        for mv in found[:8]:
            print(f"  候选 {chinese_notation(board, mv)} {move_to_iccs(mv)}")
        return 2
    if found not in generate_legal(board):
        print(f"着法 {args.move} -> {move_to_iccs(found)} 不在合法着法里")
        print("AUDIT tag=illegal")
        return 0

    mv = found
    fr, fc = view_rc(mv[0], view_black)
    tr, tc = view_rc(mv[1], view_black)
    print(f"着法 {chinese_notation(board, mv)} {move_to_iccs(mv)} "
          f"来源={how} 吃子={pname(board.cells[mv[1]])}")
    print(f"图上 起点(行{fr},列{fc}) 终点(行{tr},列{tc})")
    before = evaluate_for(board, view_color)
    info = audit_captures(board, mv, view_color)
    print(f"静态 我方 {before} -> {info['our_after']}")
    print(f"落点被攻击={'是' if info['attacked'] else '否'} "
          f"对方合法吃子={len(info['rows'])} "
          f"走后将军={'是' if info['gives_check'] else '否'}")
    for row in info["rows"]:
        ar, ac = view_rc(row["from"], view_black)
        print(f"吃子 {row['name']} {row['iccs']} 图上起点(行{ar},列{ac}) "
              f"标记={row['kind']} 对方得分变化={row['gain']} 我方静态={row['our_static']}")
        for name, iccs, _mv in row["mates"]:
            print(f"  将死 {name} {iccs}")
        for name, iccs, val in row["backs"]:
            print(f"  吃回 {name} {iccs} 子力={val}")
    if info["direct_mates"]:
        shown = " ".join(f"{name} {iccs}" for name, iccs, _mv in info["direct_mates"][:4])
        print(f"对方一步将死 {shown}")

    depth = max(2, args.depth)
    try:
        nv = run_engine(board, depth, args.time)
        print(f"复算 {nv['name']} {nv['iccs']} {nv['score']} "
              f"深度{nv['depth']} 节点{nv['nodes']} {nv['ms']}ms 核{nv.get('threads')}")
        print(f"主变 {nv['pv']}")
    except Exception as exc:
        nv = None
        print(f"复算失败 {type(exc).__name__}: {exc}")

    cap_iccs = {row["iccs"] for row in info["rows"]}
    try:
        replies, rest = opponent_replies(board, mv, depth, args.time)
        for name, iccs, score in replies:
            mark = " 吃子" if iccs in cap_iccs else ""
            print(f"对方应着 {name} {iccs} {score}{mark}")
        for name, iccs, score in rest:
            if iccs in cap_iccs:
                print(f"对方应着 {name} {iccs} {score} 吃子")
    except Exception as exc:
        print(f"对方应着 失败 {type(exc).__name__}: {exc}")

    if args.logged_nodes is not None or args.logged_score is not None:
        print(f"日志 分数={args.logged_score} 深度={args.logged_depth} "
              f"节点={args.logged_nodes} 毫秒={args.logged_ms}")
        fresh_nodes = []
        if nv:
            fresh_nodes.append(nv["nodes"])
        if (args.logged_nodes is not None and fresh_nodes
                and args.logged_depth and args.logged_depth >= 6
                and args.logged_nodes < min(fresh_nodes) // 2):
            print("日志搜索偏浅")

    print(f"AUDIT tag={info['tag']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
