# -*- coding: utf-8 -*-
"""解释一步棋的理由，并核对落盘记录里的棋局是否自洽。

在仓库根目录运行：

  python .cursor/skills/xiangqi-move-reason/scripts/explain_move.py --seq 97
  python .cursor/skills/xiangqi-move-reason/scripts/explain_move.py --fen "<FEN>" --move c8i8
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
from engine.explain import analyze_move, build_reason  # noqa: E402
from engine.movegen import generate_legal  # noqa: E402
from engine.notation import chinese_notation, move_to_iccs, piece_name  # noqa: E402
from ui.move_log import MOVE_LOG_PATH, piece_distribution  # noqa: E402

ICCS_RE = re.compile(r"\(([a-i](?:10|[1-9])[a-i](?:10|[1-9]))\)", re.I)
SCORE_RE = re.compile(r"([+-]\d+\.\d+|绝杀\(\d+步\)|被绝杀\(\d+步\))")
DEPTH_DONE_RE = re.compile(r"完成(\d+)")
PV_STEP_RE = re.compile(r"\d+\.")


def _split_records(text: str) -> dict[int, str]:
    found = {}
    for block in re.split(r"\n\s*\n", text.strip()):
        match = re.match(r"#(\d+)\b", block)
        if match:
            found[int(match.group(1))] = block.strip()
    return found


def _field(block: str, name: str) -> str:
    for line in block.splitlines():
        if line.startswith(name):
            return line[len(name):].strip()
    return ""


def _grid_lines(block: str) -> list[str]:
    lines = block.splitlines()
    try:
        start = lines.index("网格") + 1
    except ValueError:
        return []
    grid = []
    for line in lines[start:]:
        if line.startswith(("着法", "深度", "耗时", "层", "推演", "fen", "校验")):
            break
        if line.strip():
            grid.append(line.strip())
    return grid


def _tokens(text: str) -> list[str]:
    if not text or text == "（无）":
        return []
    return [tok for tok in text.split() if tok and tok != "（无）"]


def _load_seq(seq: int, path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"找不到落盘日志: {path}")
    records = _split_records(path.read_text(encoding="utf-8"))
    if seq not in records:
        raise SystemExit(f"日志里没有 #{seq}")
    return records[seq]


def _board_from_grid(grid: list[str], view: str) -> Board:
    text = "\n".join(grid)
    if view == "black":
        text = mirror_grid(text)
    turn = BLACK if view == "black" else RED
    return Board.from_grid(text, turn)


def _placement(board: Board) -> tuple:
    return tuple(board.cells)


def _check_record(block: str) -> tuple[list[str], list[str], dict]:
    """返回 (缺失, 对不上, 抽出的字段)。缺失或对不上时不要解释着法。"""
    missing = []
    clash = []
    view = "black" if "我方=黑" in block else "red"
    grid = _grid_lines(block)
    our = _tokens(_field(block, "我方"))
    opp = _tokens(_field(block, "对方"))
    fen = _field(block, "fen")
    move_line = _field(block, "着法")
    if not _field(block, "局面"):
        missing.append("局面")
    if "我方" not in block:
        missing.append("我方")
    if "对方" not in block:
        missing.append("对方")
    if len(grid) != 10:
        missing.append(f"网格{len(grid)}行")
    if not move_line:
        missing.append("着法")
    if not _field(block, "深度"):
        missing.append("深度")
    if not _field(block, "耗时"):
        missing.append("耗时")
    if not fen:
        missing.append("fen")

    info = {
        "view": view,
        "grid": grid,
        "fen": fen,
        "move_line": move_line,
        "depth_line": _field(block, "深度"),
        "pv_line": _field(block, "推演"),
        "score": "",
    }
    score = SCORE_RE.search(move_line)
    if score:
        info["score"] = score.group(1)
    iccs = ICCS_RE.search(move_line)
    info["iccs"] = iccs.group(1).lower() if iccs else ""

    if missing:
        return missing, clash, info

    got_our, got_opp = piece_distribution(grid, view)
    if _tokens(got_our) != our:
        clash.append(f"我方落点与网格不一致: 记录「{' '.join(our)}」网格「{got_our}」")
    if _tokens(got_opp) != opp:
        clash.append(f"对方落点与网格不一致: 记录「{' '.join(opp)}」网格「{got_opp}」")

    side_txt = "黑" if view == "black" else "红"
    other = "红" if view == "black" else "黑"
    face = _field(block, "局面")
    our_n = re.search(rf"{side_txt}(\d+)", face)
    opp_n = re.search(rf"{other}(\d+)", face)
    if our_n and int(our_n.group(1)) != len(our):
        clash.append(f"局面写{side_txt}{our_n.group(1)}，我方列出{len(our)}子")
    if opp_n and int(opp_n.group(1)) != len(opp):
        clash.append(f"局面写{other}{opp_n.group(1)}，对方列出{len(opp)}子")

    try:
        from_grid = _board_from_grid(grid, view)
        from_fen = Board.from_fen(fen)
    except ValueError as exc:
        clash.append(f"棋盘无法解析: {exc}")
        return missing, clash, info
    if _placement(from_grid) != _placement(from_fen):
        clash.append("fen 与网格不是同一盘")
    fen_turn = "黑" if from_fen.turn == BLACK else "红"
    if fen_turn != side_txt:
        clash.append(f"fen 行棋方是{fen_turn}，记录我方是{side_txt}")
    return missing, clash, info


def _pv_note(depth_line: str, pv_line: str) -> str:
    done = DEPTH_DONE_RE.search(depth_line or "")
    steps = PV_STEP_RE.findall(pv_line or "")
    if not done or not steps:
        return ""
    depth = int(done.group(1))
    if len(steps) >= depth:
        return ""
    return f"推演记下{len(steps)}步，搜索完成{depth}层，后面没写入"


def _explain(fen: str, iccs: str, score: str, pv_note: str) -> int:
    board = Board.from_fen(fen)
    try:
        move = iccs_to_move(iccs)
    except (ValueError, IndexError):
        print(f"REASON 着法无法解析: {iccs}")
        return 1
    legal = generate_legal(board)
    if move not in legal:
        print("REASON 这步在该局面不合法，不解释理由")
        print(f"move {iccs}")
        return 0
    name = chinese_notation(board, move)
    facts = analyze_move(board, move)
    text, _tags = build_reason(facts)
    captured = facts["captured"]
    print(f"move {name} ({move_to_iccs(move)})")
    if text:
        print(f"REASON {text}")
    else:
        print("REASON 没有吃子、将军或绝杀。引擎不编布局套话。")
    if captured:
        value = PIECE_VALUE[captured & 7] / 100
        who = "有保护" if facts["captured_defended"] else "无保护"
        print(f"capture {piece_name(captured)} {who} 子力+{value:.2f}")
    else:
        print("capture 无")
    if facts["attacked_after"]:
        guard = "有己方保护" if facts["defended_after"] else "落点无保护"
        print(f"landing {guard}")
    else:
        print("landing 对方吃不到")
    if score:
        print(f"score_log {score}")
    if pv_note:
        print(f"pv {pv_note}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="解释一步棋的理由")
    parser.add_argument("--seq", type=int, help="logs/moves.log 里的序号")
    parser.add_argument("--log", default=str(MOVE_LOG_PATH))
    parser.add_argument("--fen", default="")
    parser.add_argument("--move", default="", help="ICCS，如 c8i8")
    args = parser.parse_args()

    pv_note = ""
    score = ""
    if args.seq is not None:
        block = _load_seq(args.seq, Path(args.log))
        missing, clash, info = _check_record(block)
        if missing or clash:
            print("DATA incomplete")
            for item in missing:
                print(f"missing {item}")
            for item in clash:
                print(f"clash {item}")
            return 0
        print("DATA complete")
        print(f"seq {args.seq}")
        fen = info["fen"]
        iccs = args.move.strip().lower() or info["iccs"]
        if not iccs:
            print("REASON 记录里没有 ICCS 着法")
            return 0
        score = info["score"]
        pv_note = _pv_note(info["depth_line"], info["pv_line"])
    elif args.fen and args.move:
        print("DATA fen-only")
        fen = args.fen
        iccs = args.move.strip().lower()
    else:
        parser.error("需要 --seq，或同时给出 --fen 和 --move")
        return 2
    return _explain(fen, iccs, score, pv_note)


if __name__ == "__main__":
    sys.exit(main())
