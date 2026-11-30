"""诊断：白吃车 / 己方车无根时搜索是否放过。"""
from engine.board import Board
from engine.book import iccs_to_move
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


def show(label, board, out):
    bm = out.best_move
    cap = board.cells[bm[1]] if bm else 0
    print(
        f"{label}: {chinese_notation(board, bm)} {move_to_iccs(bm)} "
        f"score={out.score} depth={out.depth} capture={bool(cap)}"
    )


def case_opening_file_rook():
    print("=== 开局直列白吃对方底线车 ===")
    b = Board.from_fen(
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
    )
    cells = list(b.cells)
    cells[3 * 9 + 8] = EMPTY
    cells[6 * 9 + 8] = EMPTY
    b = Board(cells=cells, turn=RED)
    cap = iccs_to_move("i1i10")
    print(
        "opening", b.is_opening(), "see", see_value(b, cap),
        "static_delta", evaluate(b.clone().apply(cap) or b) if False else None,
    )
    b2 = b.clone()
    b2.apply(cap)
    print("static after take", evaluate(b2) - evaluate(b))
    show("play", b, search(b.clone(), time_limit=3, max_depth=7, top_n=0))
    show("analysis", b, search(b.clone(), time_limit=3, max_depth=7, top_n=2))


def case_soft_preference_near_margin():
    """构造：白吃无根马（非车）时分析路径软偏好是否弃吃。"""
    print("=== 软偏好：白吃无根马 vs 布局（对照）===")
    # 红马吃无根黑卒/马；用已有开局思路
    b = Board.from_fen("4k4/9/9/4n4/9/9/9/9/4N4/4K4 w - - 0 1")
    cap = iccs_to_move("e2e7")
    print("see", see_value(b, cap) if cap in generate_legal(b) else "illegal",
          "legal", cap in generate_legal(b))
    show("play", b, search(b.clone(), time_limit=2, max_depth=6, top_n=0))
    show("analysis", b, search(b.clone(), time_limit=2, max_depth=6, top_n=2))


def case_pinned_false_defender():
    """被将帅牵制的'根'仍被 is_attacked / SEE 算作有根。"""
    print("=== 假根：被钉住的子仍算防守 ===")
    # 黑将 e10，黑马 e8（被红车钉在中线），黑车 e7；
    # 红车 e2 可吃马；马看似被车保护，但车若吃马会露出将帅。
    # 更贴切：红炮吃无根车，黑方有被钉马“保护”该车。
    # 局面：黑将e10，黑车e8，黑马g8保护车？改用：
    # 红帅e1 红车e2；黑将e10 黑马e9 黑车e7。
    # 马被车钉住，不能离线；红若有炮打车…
    b = Board.from_fen("4k4/4n4/4r4/9/9/9/9/9/4R4/4K4 w - - 0 1")
    print(b.to_grid())
    e2 = iccs_to_move("e2e2")[0]
    e2 = [i for i, p in enumerate(b.cells) if p == make(RED, CHARIOT)][0]
    moves = [m for m in generate_legal(b) if m[0] == e2]
    print("rook moves", [move_to_iccs(m) for m in moves])
    # 红无法直接吃车（马挡）。吃马：
    take_n = iccs_to_move("e2e9")
    if take_n in generate_legal(b):
        print("take horse see", see_value(b, take_n),
              "attacked?", is_attacked(b, take_n[1], BLACK))
    # 构造：红兵吃无根车，黑被钉马算防守
    # 黑将e10 黑马e8 黑车d8；红帅e1 红车e3 钉马；红兵d7可吃车
    b = Board.from_fen("4k4/3rn4/9/9/9/9/9/4R4/3P5/4K4 w - - 0 1")
    print("---")
    print(b.to_grid())
    # find pawn takes rook
    for m in generate_legal(b):
        vic = b.cells[m[1]]
        if vic and (vic & 7) == CHARIOT:
            print(
                "pawn/piece takes rook", move_to_iccs(m),
                chinese_notation(b, m),
                "see", see_value(b, m),
                "pre_attacked", is_attacked(b, m[1], BLACK),
            )
    show("play", b, search(b.clone(), time_limit=2.5, max_depth=7, top_n=0))
    show("analysis", b, search(b.clone(), time_limit=2.5, max_depth=7, top_n=2))


def case_ignore_own_hanging_for_devel():
    """开局己方车无根：若走无关出子，静态不扣，靠搜索发现。"""
    print("=== 开局己方车深入无根 ===")
    b = Board.from_fen(
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
    )
    cells = list(b.cells)
    cells[3 * 9 + 8] = EMPTY
    cells[6 * 9 + 8] = EMPTY
    cells[9 * 9 + 8] = EMPTY
    cells[2 * 9 + 8] = make(RED, CHARIOT)  # 红车 i8，被黑车盯
    b = Board(cells=cells, turn=RED)
    print("attacked", is_attacked(b, 2 * 9 + 8, BLACK), "opening", b.is_opening())
    # 故意比较：走帅 vs 动车
    king = iccs_to_move("e1d1")
    rook_take = iccs_to_move("i8i10")
    for name, mv in [("king_idle", king), ("rook_take", rook_take)]:
        if mv not in generate_legal(b):
            print(name, "illegal")
            continue
        scratch = b.clone()
        scratch.apply(mv)
        # 对方视角搜索
        out = search(scratch, time_limit=1.5, max_depth=5, top_n=0)
        print(name, "after-move opp best", chinese_notation(scratch, out.best_move),
              "score_for_side_to_move", out.score)
    show("play", b, search(b.clone(), time_limit=3, max_depth=7, top_n=0))
    show("analysis", b, search(b.clone(), time_limit=3, max_depth=7, top_n=2))


def case_cannon_deep_free_rook():
    print("=== 开局炮打对方底线无根车（深入降权）===")
    cells = [EMPTY] * 90
    cells[85] = make(RED, KING)
    cells[4] = make(BLACK, KING)
    # 堆子力过 26
    for i, sq in enumerate([81, 82, 83, 84, 86, 87, 88, 89, 70, 72, 74, 76, 78]):
        cells[sq] = make(RED, PAWN if i >= 8 else [CHARIOT, HORSE, ADVISOR, ELEPHANT, ADVISOR, ELEPHANT, HORSE, CHARIOT][i])
    for i, sq in enumerate([0, 1, 2, 3, 5, 6, 7, 8, 19, 21, 23, 25, 27]):
        cells[sq] = make(BLACK, PAWN if i >= 8 else [CHARIOT, HORSE, ADVISOR, ELEPHANT, ADVISOR, ELEPHANT, HORSE, CHARIOT][i])
    # 覆盖：黑 h10 车无根；红炮 h3，炮架 h6
    cells[0 * 9 + 7] = make(BLACK, CHARIOT)
    cells[7 * 9 + 7] = make(RED, CANNON)
    cells[4 * 9 + 7] = make(RED, PAWN)
    # 清掉可能挡路
    cells[1 * 9 + 7] = EMPTY
    cells[2 * 9 + 7] = EMPTY
    cells[3 * 9 + 7] = EMPTY
    cells[5 * 9 + 7] = EMPTY
    cells[6 * 9 + 7] = EMPTY
    cells[8 * 9 + 7] = EMPTY
    b = Board(cells=cells, turn=RED)
    print("opening", b.is_opening(), "pc", b.piece_count)
    print(b.to_grid())
    caps = []
    for m in generate_legal(b):
        if b.cells[m[1]] and (b.cells[m[1]] & 7) == CHARIOT:
            caps.append(m)
            print("take rook", move_to_iccs(m), chinese_notation(b, m),
                  "see", see_value(b, m))
    show("play", b, search(b.clone(), time_limit=3, max_depth=7, top_n=0))
    show("analysis", b, search(b.clone(), time_limit=3, max_depth=7, top_n=2))


if __name__ == "__main__":
    case_opening_file_rook()
    case_soft_preference_near_margin()
    case_pinned_false_defender()
    case_ignore_own_hanging_for_devel()
    case_cannon_deep_free_rook()
