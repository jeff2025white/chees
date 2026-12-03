"""着法落盘日志：给算法复盘用。界面滚动日志只留同一序号的一行摘要。

文件：logs/moves.log。平常追加，序号从文件里已有的最大 #N 接着编。
检测到标准开局（棋子布局与 START_FEN 相同，不计行棋方）时，界面和落盘都标
【开局】，并清空落盘，这一条从 #1 重新计。
"""

import os
import re
import threading
import time

from engine.constants import START_FEN

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVE_LOG_PATH = os.path.join(_ROOT, "logs", "moves.log")
_START_PLACEMENT = START_FEN.split()[0]

_FILES = "abcdefghi"
_PIECE_CN = {
    "K": "帅", "A": "仕", "B": "相", "E": "相", "N": "马", "H": "马",
    "R": "车", "C": "炮", "P": "兵",
    "k": "将", "a": "士", "b": "象", "e": "象", "n": "马", "h": "马",
    "r": "车", "c": "炮", "p": "卒",
}
_RANK = {name: i for i, name in enumerate("帅将车马炮仕士相象兵卒")}
_STOP_CN = {
    "done": "搜完",
    "mate": "杀棋",
    "time": "到时间",
    "book": "开局库",
}
_SEQ_RE = re.compile(r"^#(\d+)\b", re.M)


def _grid_rows(grid):
    rows = []
    for row in grid or []:
        chars = [c for c in row if c not in " \t|"]
        cells = [("" if c == "." else c) for c in chars[:9]]
        if len(cells) < 9:
            cells.extend([""] * (9 - len(cells)))
        rows.append(cells)
    while len(rows) < 10:
        rows.append([""] * 9)
    return rows[:10]


def _img_iccs(row: int, col: int, view: str) -> str:
    if view == "black":
        return f"{_FILES[8 - col]}{row + 1}"
    return f"{_FILES[col]}{10 - row}"


def _is_our(ch: str, view: str) -> bool:
    if not ch:
        return False
    return ch.isupper() == (view != "black")


def piece_distribution(grid, view: str):
    """双方棋子及落点。返回 (我方文本, 对方文本)，坐标与最佳着 ICCS 一致。"""
    our = []
    opp = []
    for r, row in enumerate(_grid_rows(grid)):
        for c, ch in enumerate(row):
            if not ch:
                continue
            name = _PIECE_CN.get(ch, ch)
            iccs = _img_iccs(r, c, view)
            item = (_RANK.get(name, 99), iccs, f"{name}{iccs}")
            (our if _is_our(ch, view) else opp).append(item)

    def _join(items):
        if not items:
            return "（无）"
        items.sort()
        return " ".join(text for _rank, _sq, text in items)

    return _join(our), _join(opp)


def grid_text(grid) -> str:
    return "\n".join(
        "".join(ch or "." for ch in row) for row in _grid_rows(grid)
    )


def _depth_line(info: dict) -> str:
    req = info.get("depth_request")
    if req is None:
        req = "?"
    bonus = int(info.get("depth_bonus") or 0)
    target = info.get("depth_target")
    if target is None:
        target = info.get("depth", 0)
    done = int(info.get("depth") or 0)
    stop = _STOP_CN.get(info.get("stop") or "", "搜完")
    return f"棋力{req}  残局+{bonus}  目标{int(target)}  完成{done}  停={stop}"


def _layer_line(info: dict) -> str:
    bits = []
    for item in info.get("depth_ms") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            bits.append(f"{int(item[0])}:{int(item[1])}ms")
    return " ".join(bits)


def is_logged_opening(decision) -> bool:
    """标准开局：落子与开局局面一致。红黑谁在下、轮到谁走都不影响。"""
    fen = ((decision or {}).get("input") or {}).get("fen") or ""
    return bool(fen) and fen.split()[0] == _START_PLACEMENT


def format_move_record(seq: int, analysis, decision, when: str = "") -> str:
    """一条完整着法记录。seq 与界面 `#seq` 相同。"""
    info = (decision or {}).get("search") or {}
    inp = (decision or {}).get("input") or {}
    best = (decision or {}).get("best_move") or {}
    view = (
        getattr(analysis, "view_side", None)
        or inp.get("view_side")
        or "red"
    )
    red_n = getattr(analysis, "red_count", "?")
    black_n = getattr(analysis, "black_count", "?")
    hit = getattr(analysis, "hit", "?")
    bottom = "红方在下" if getattr(analysis, "red_bottom", view != "black") else "黑方在下"
    our_name = "红" if view != "black" else "黑"
    our_pieces, opp_pieces = piece_distribution(getattr(analysis, "grid", None), view)
    when = when or time.strftime("%Y-%m-%d %H:%M:%S")
    opening = is_logged_opening(decision)
    mark = "  【开局】" if opening else ""
    if best:
        move = (
            f"{best.get('chinese', '?')} ({best.get('iccs', '?')})"
            f"  {best.get('score_text', '?')}"
        )
    else:
        move = (decision or {}).get("message") or "无着法"
    pv = ((decision or {}).get("pv") or {}).get("chinese") or []
    pv_txt = " ".join(f"{i}.{name}" for i, name in enumerate(pv, 1))
    layers = _layer_line(info)
    ms = int(info.get("time_ms") or 0)
    nodes = int(info.get("nodes") or 0)
    cores = int(info.get("threads") or 1)
    budget = info.get("time_limit")
    budget_txt = f"  预算{float(budget):.1f}s" if budget is not None else ""
    fen = inp.get("fen") or ""
    lines = [
        f"#{seq}  {when}{mark}",
        f"局面  {bottom}  我方={our_name}  红{red_n}/黑{black_n}  命中{hit}{mark}",
        f"我方  {our_pieces}",
        f"对方  {opp_pieces}",
        "网格",
        grid_text(getattr(analysis, "grid", None)),
        f"着法  {move}",
        f"深度  {_depth_line(info)}",
        f"耗时  引擎{ms}ms{budget_txt}  节点{nodes}  末层{cores}核",
    ]
    if layers:
        lines.append(f"层    {layers}")
    if pv_txt:
        lines.append(f"推演  {pv_txt}")
    if fen:
        lines.append(f"fen   {fen}")
    if not getattr(analysis, "valid", True):
        lines.append("校验  未通过")
    return "\n".join(lines) + "\n\n"


def ui_summary(seq: int, decision) -> str:
    """界面上一行。序号与落盘记录相同。"""
    best = (decision or {}).get("best_move") or {}
    info = (decision or {}).get("search") or {}
    depth = int(info.get("depth") or 0)
    ms = int(info.get("time_ms") or 0)
    mark = "【开局】  " if is_logged_opening(decision) else ""
    if not best:
        return f"#{seq}  {mark}无着法  完成{depth}  {ms}ms"
    return (
        f"#{seq}  {mark}{best.get('chinese', '?')} ({best.get('iccs', '?')})"
        f"  {best.get('score_text', '?')}  完成{depth}  {ms}ms"
    )


def last_seq(path: str) -> int:
    """读文件末尾已有的最大序号。文件不存在时为 0。"""
    if not path or not os.path.isfile(path):
        return 0
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        tail = fh.read().decode("utf-8", errors="replace")
    nums = [int(n) for n in _SEQ_RE.findall(tail)]
    return max(nums) if nums else 0


class MoveLog:
    """追加写入。每次成功算出一条着法，序号加一。标准开局会先清空文件。"""

    def __init__(self, path: str = MOVE_LOG_PATH):
        self.path = path
        self.seq = last_seq(path)
        self._lock = threading.Lock()

    def append(self, analysis, decision) -> int:
        with self._lock:
            opening = is_logged_opening(decision)
            if opening:
                self.seq = 0
            self.seq += 1
            seq = self.seq
            text = format_move_record(seq, analysis, decision)
            folder = os.path.dirname(self.path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            mode = "w" if opening else "a"
            with open(self.path, mode, encoding="utf-8") as fh:
                fh.write(text)
            return seq
