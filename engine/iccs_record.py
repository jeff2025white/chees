"""CGLemon ICCS 对局文本。

它们的行号是 0–9（红方底线为 0）。引擎 ICCS 是 1–10，这里先加一再解析。
"""

from __future__ import annotations

import re

from .book import iccs_to_move

_MOVE_RE = re.compile(r"^([a-i])(\d)-([a-i])(\d)$", re.IGNORECASE)
_TAG_RE = re.compile(r'^\[([A-Za-z]+)\s+"(.*)"\]\s*$')


def cglemon_token_to_iccs(token: str) -> str:
    """'C3-C4' → 'c4c5'。行号各自加 1。"""
    match = _MOVE_RE.match(token.strip())
    if match is None:
        raise ValueError(f"不是 CGLemon ICCS 着法: {token!r}")
    file_from, rank_from, file_to, rank_to = match.groups()
    return (
        f"{file_from.lower()}{int(rank_from) + 1}"
        f"{file_to.lower()}{int(rank_to) + 1}"
    )


def cglemon_token_to_move(token: str):
    return iccs_to_move(cglemon_token_to_iccs(token))


def parse_cglemon_games(text: str) -> list:
    """返回 [(fen, [iccs, ...]), ...]。没有 FEN 的对局跳过。"""
    games = []
    fen = None
    moves = []
    seen_move = False

    def flush():
        nonlocal fen, moves, seen_move
        if fen and moves:
            games.append((fen, moves))
        fen = None
        moves = []
        seen_move = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        tag = _TAG_RE.match(line)
        if tag:
            name, value = tag.group(1), tag.group(2)
            if name == "Game" and (seen_move or fen):
                flush()
            if name == "FEN":
                if seen_move:
                    flush()
                fen = value.strip()
            continue
        if line in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        for token in line.split():
            if token[:1].isdigit() and token.endswith("."):
                continue
            try:
                moves.append(cglemon_token_to_iccs(token))
                seen_move = True
            except ValueError:
                continue
    flush()
    return games
