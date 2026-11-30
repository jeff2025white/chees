"""继续诊断：软偏好弃吃 + SEE 假根。"""
from engine.board import Board
from engine.constants import (
    ADVISOR,
    BLACK,
    CANNON,
    CHARIOT,
    ELEPHANT,
    EMPTY,
    HORSE,
    KING,
    PAWN,
    RED,
    make,
)
from engine.evaluate import evaluate, see_value
from engine.movegen import generate_legal, is_attacked
from engine.notation import chinese_notation, move_to_iccs
from engine.search import search


def build_cannon_rook_board():
    cells = [EMPTY] * 90
    cells[85] = make(RED, KING)
    cells[4] = make(BLACK, KING)
    for i, sq in enumerate([81, 82, 83, 84, 86, 87, 88, 89, 70, 72, 74, 76, 78]):
        kind = (
            [CHARIOT, HORSE, ADVISOR, ELEPHANT, ADVISOR, ELEPHANT, HORSE, CHARIOT][i]
            if i < 8
            else PAWN
        )
        cells[sq] = make(RED, kind)
    for i, sq in enumerate([0, 1, 2, 3, 5, 6, 7, 8, 19, 21, 23, 25, 27]):
        kind = (
            [CHARIOT, HORSE, ADVISOR, ELEPHANT, ADVISOR, ELEPHANT, HORSE, CHARIOT][i]
            if i < 8
            else PAWN
        )
        cells[sq] = make(BLACK, kind)
    cells[0 * 9 + 7] = make(BLACK, CHARIOT)
    cells[7 * 9 + 7] = make(RED, CANNON)
    cells[4 * 9 + 7] = make(RED, PAWN)
    for r in [1, 2, 3, 5, 6, 8]:
        cells[r * 9 + 7] = EMPTY
    return Board(cells=cells, turn=RED)


def main():
    b = build_cannon_rook_board()
    h10 = 0 * 9 + 7
    print(b.to_grid())
    print("h10 attacked by black?", is_attacked(b, h10, BLACK))
    cap = None
    for m in generate_legal(b):
        if m[0] == 7 * 9 + 7 and m[1] == h10:
            cap = m
    print("cannon take", move_to_iccs(cap), "see", see_value(b, cap))
    b2 = b.clone()
    b2.apply(cap)
    print("after: cannon sq attacked by black?", is_attacked(b2, h10, BLACK))
    print("static delta", evaluate(b2) - evaluate(b))

    for label, fn, top_n in [
        ("native0", search, 0),
        ("native2", search, 2),
    ]:
        out = fn(b.clone(), time_limit=3.0, max_depth=7, top_n=top_n, fill_pv=False)
        print(f"\n== {label} best {chinese_notation(b, out.best_move)} {out.score}")
        for mv, sc, ex in out.ranked[:8]:
            kind = "CAP" if b.cells[mv[1]] else "qui"
            print(
                f"  {move_to_iccs(mv):6} {chinese_notation(b, mv):8} "
                f"{sc:6} {kind} {'exact' if ex else 'bound'}"
            )

    # 真·无根车：去掉所有能回吃 h10 的黑子攻击
    print("\n=== 强制无根：黑无子可打 h10 ===")
    cells = list(b.cells)
    # 去掉黑车 a10 / i10 等可能的射线（保留将）
    for sq in range(90):
        p = cells[sq]
        if p and (p >> 3) == BLACK and (p & 7) != KING and sq != h10:
            if (p & 7) in (CHARIOT, CANNON, HORSE):
                cells[sq] = EMPTY
    # 补子力保持开局
    fill = 0
    for sq in [19, 21, 23, 25, 27, 28, 29]:
        if cells[sq] == EMPTY:
            cells[sq] = make(BLACK, PAWN)
            fill += 1
    b3 = Board(cells=cells, turn=RED)
    print(b3.to_grid())
    print("opening", b3.is_opening(), "h10 black-att", is_attacked(b3, h10, BLACK))
    cap = None
    for m in generate_legal(b3):
        if m[0] == 7 * 9 + 7 and m[1] == h10:
            cap = m
    print("see", see_value(b3, cap) if cap else None)
    for label, top_n in [("play", 0), ("analysis", 2)]:
        out = search(b3.clone(), time_limit=3.0, max_depth=7, top_n=top_n, fill_pv=False)
        print(label, chinese_notation(b3, out.best_move), out.score,
              "cap" if b3.cells[out.best_move[1]] else "quiet")
        for mv, sc, ex in out.ranked[:5]:
            print(" ", move_to_iccs(mv), sc, "C" if b3.cells[mv[1]] else "q")


if __name__ == "__main__":
    main()
