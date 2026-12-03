"""局面评估。

价值网络装入时，evaluate() 返回网络的红方视角厘兵，不再扫盘。
未装入时走手写评估：子力 + 位置分，开局另加出子和深入项。
搜索中黑方行棋会把分数取负。
"""

from .constants import (
    ADVISOR,
    BLACK,
    CANNON,
    CHARIOT,
    COLS,
    ELEPHANT,
    EMPTY,
    HORSE,
    KING,
    PAWN,
    PIECE_VALUE,
    RED,
    ROWS,
    SQUARES,
    make,
)

# 形状分在网络 ±300 之外。五项合计再夹住，避免叠过一马。
SHAPE_CAP = 400
_HOLLOW_FIRST = 220
_HOLLOW_EXTRA = 80
_BACK_FIRST = 160
_BACK_EXTRA = 60
_CENTER_FIRST = 120
_CENTER_EXTRA = 40
_HEART_HORSE = 180
_NICHE_HIT = 200
_NICHE_EYE = 120
# 卧槽：马位、马腿、两个控制点（将位与宫口）。
_NICHE = (
    (1 * 9 + 2, 1 * 9 + 3, (0 * 9 + 4, 2 * 9 + 4), RED),
    (1 * 9 + 6, 1 * 9 + 5, (0 * 9 + 4, 2 * 9 + 4), RED),
    (8 * 9 + 2, 8 * 9 + 3, (9 * 9 + 4, 7 * 9 + 4), BLACK),
    (8 * 9 + 6, 8 * 9 + 5, (9 * 9 + 4, 7 * 9 + 4), BLACK),
)

# ---------------------------------------------------------------------------
# 位置表：行 0 = 黑方底线，行 9 = 红方底线（红方视角直接查表，黑方上下翻转）
# 数值为额外加分，量级控制在 ±60 以内，保证子力价值主导。
# ---------------------------------------------------------------------------

# 峰值在对方九宫前沿；越过九宫再往底线递减，抑制一味拱到底的废兵。
PAWN_PST = [
    [15, 20, 25, 35, 40, 35, 25, 20, 15],
    [25, 30, 40, 50, 55, 50, 40, 30, 25],
    [35, 45, 55, 70, 75, 70, 55, 45, 35],
    [30, 40, 50, 65, 65, 65, 50, 40, 30],
    [25, 30, 40, 50, 55, 50, 40, 30, 25],
    [5, 10, 15, 25, 25, 25, 15, 10, 5],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
]

HORSE_PST = [
    [4, 8, 12, 12, 12, 12, 12, 8, 4],
    [8, 12, 16, 20, 20, 20, 16, 12, 8],
    [12, 16, 22, 26, 28, 26, 22, 16, 12],
    [12, 18, 24, 28, 30, 28, 24, 18, 12],
    [12, 18, 24, 28, 30, 28, 24, 18, 12],
    [10, 16, 20, 24, 26, 24, 20, 16, 10],
    [8, 12, 16, 20, 20, 20, 16, 12, 8],
    [6, 10, 12, 16, 16, 16, 12, 10, 6],
    [4, 8, 10, 12, 12, 12, 10, 8, 4],
    [2, 4, 6, 8, 8, 8, 6, 4, 2],
]

CANNON_PST = [
    [6, 8, 8, 10, 10, 10, 8, 8, 6],
    [6, 8, 10, 12, 12, 12, 10, 8, 6],
    [6, 8, 10, 14, 14, 14, 10, 8, 6],
    [8, 10, 12, 16, 18, 16, 12, 10, 8],
    [8, 10, 12, 16, 18, 16, 12, 10, 8],
    [8, 10, 12, 16, 18, 16, 12, 10, 8],
    [6, 8, 10, 14, 16, 14, 10, 8, 6],
    [4, 6, 8, 12, 14, 12, 8, 6, 4],
    [4, 6, 8, 10, 12, 10, 8, 6, 4],
    [2, 4, 6, 8, 10, 8, 6, 4, 2],
]

CHARIOT_PST = [
    [10, 12, 14, 16, 16, 16, 14, 12, 10],
    [12, 14, 18, 20, 22, 20, 18, 14, 12],
    [10, 12, 16, 18, 20, 18, 16, 12, 10],
    [8, 10, 14, 16, 18, 16, 14, 10, 8],
    [8, 10, 12, 14, 16, 14, 12, 10, 8],
    [6, 8, 10, 12, 14, 12, 10, 8, 6],
    [4, 6, 8, 10, 12, 10, 8, 6, 4],
    [2, 4, 6, 8, 10, 8, 6, 4, 2],
    [0, 2, 4, 6, 8, 6, 4, 2, 0],
    [0, 0, 2, 4, 6, 4, 2, 0, 0],
]

ADVISOR_PST = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, -6, 0, -6, 0, 0, 0],
    [0, 0, 0, 0, 6, 0, 0, 0, 0],
]

ELEPHANT_PST = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 4, 0, 0, 0, 4, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 6, 0, 0, 0, 6, 0, 0],
]

KING_PST = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, -8, -8, -8, 0, 0, 0],
    [0, 0, 0, -4, -4, -4, 0, 0, 0],
    [0, 0, 0, 0, 10, 0, 0, 0, 0],
]

PST = {
    PAWN: PAWN_PST,
    HORSE: HORSE_PST,
    CANNON: CANNON_PST,
    CHARIOT: CHARIOT_PST,
    ADVISOR: ADVISOR_PST,
    ELEPHANT: ELEPHANT_PST,
    KING: KING_PST,
}

# 预展开为 90 项一维表，减少评估时的双重下标开销
PST_FLAT = {
    ptype: [table[r][c] for r in range(ROWS) for c in range(COLS)]
    for ptype, table in PST.items()
}
# 黑方镜像格：上下翻转
MIRROR = [(ROWS - 1 - r) * COLS + c for r in range(ROWS) for c in range(COLS)]

# 深入惩罚预表：红方视角，按 (piece, sq) 查；非进攻子为 0
_DEEP = [0] * 16 * SQUARES


def _init_deep_table():
    value = PIECE_VALUE
    for ptype in (CANNON, HORSE, CHARIOT):
        pen = max(30, int(value[ptype] * 0.2))
        red = ptype
        black = (BLACK << 3) | ptype
        for sq in range(SQUARES):
            r = sq // COLS
            if r <= 2:
                _DEEP[red * SQUARES + sq] = -pen
            if r >= 7:
                _DEEP[black * SQUARES + sq] = pen


_init_deep_table()


def piece_base_term(piece: int, sq: int) -> int:
    """子力 + PST（红方视角）。空子返回 0。深入惩罚不在此计入。"""
    if not piece:
        return 0
    ptype = piece & 7
    if piece < 8:
        return PIECE_VALUE[ptype] + PST_FLAT[ptype][sq]
    return -(PIECE_VALUE[ptype] + PST_FLAT[ptype][MIRROR[sq]])


def compute_base_score(cells) -> int:
    """全量重算子力+PST（供 Board 初始化 / 校验）。"""
    score = 0
    for sq, piece in enumerate(cells):
        if piece:
            score += piece_base_term(piece, sq)
    return score


def is_opening_cells(cells, piece_count: int) -> bool:
    """开局：棋子多且双方将帅仍在原位。O(1)。"""
    return piece_count > 26 and cells[85] == 1 and cells[4] == 9


def _is_opening(board) -> bool:
    """兼容旧调用；优先用 Board 缓存。"""
    pc = getattr(board, "piece_count", None)
    if pc is not None:
        return is_opening_cells(board.cells, pc)
    cells = board.cells
    if cells[85] != 1 or cells[4] != 9:
        return False
    return sum(1 for p in cells if p != 0) > 26


def _file_control_from_cols(file_red, file_black, file_blockers) -> int:
    """按列缓存的车炮/挡子计数算控线分。"""
    score = 0
    for c in range(COLS):
        blockers = file_blockers[c]
        open_bonus = 14 if blockers == 0 else (8 if blockers <= 2 else 0)
        center = 6 if c == 4 else (3 if c in (3, 5) else 0)
        for ptype in file_red[c]:
            score += open_bonus + center + (4 if ptype == CHARIOT else 2)
        for ptype in file_black[c]:
            score -= open_bonus + center + (4 if ptype == CHARIOT else 2)
    return score


# (计入的子力, 位置分百分比)。未过河兵位置分本就为 0，吃它只剩子力。
# 残局与中局同一档：整局只有约 5 分钟，吃兵不按满值 100 计。
_PAWN_OPENING = (30, 50)
_PAWN_LATER = (45, 70)


def _pawn_phase(opening: bool):
    """返回 (保留子力, 位置分百分比)。开局更低，中局和残局同一档。"""
    return _PAWN_OPENING if opening else _PAWN_LATER


def evaluate_handcrafted(board) -> int:
    """手写静态分（红方视角，厘兵）。价值网络未装入时使用。

    优先使用 Board.base_score（子力+PST 增量），单次扫盘补算出子/将帅/控线；
    仅开局叠加深入惩罚。开局、中局、残局都把兵卒从满值里扣回一截。
    """
    cells = board.cells
    base = getattr(board, "base_score", None)
    if base is None:
        score = compute_base_score(cells)
    else:
        score = base

    opening = _is_opening(board)
    pawn_phase = _pawn_phase(opening)
    red_a = red_e = black_a = black_e = 0
    devel = 0

    # 控线：按列收集车炮与挡子
    file_red = [[] for _ in range(COLS)]
    file_black = [[] for _ in range(COLS)]
    file_blockers = [0] * COLS

    # 开局马原位惩罚（常数格）
    if opening:
        if cells[82] == HORSE:
            devel -= 16
        if cells[88] == HORSE:
            devel -= 16
        if cells[1] == ((BLACK << 3) | HORSE):
            devel += 16
        if cells[7] == ((BLACK << 3) | HORSE):
            devel += 16

    for sq in range(SQUARES):
        p = cells[sq]
        if p == EMPTY:
            continue
        ptype = p & 7
        r, c = divmod(sq, COLS)

        if opening:
            # 开局才扣深入；残局不惩罚大子攻入底线
            score += _DEEP[p * SQUARES + sq]

        if pawn_phase is not None and ptype == PAWN:
            keep, scale = pawn_phase
            pst = PST_FLAT[PAWN][sq if p < 8 else MIRROR[sq]]
            # base_score 已含满值 100+位置分，这里扣到开局/中局的保留额
            delta = (keep + pst * scale // 100) - (PIECE_VALUE[PAWN] + pst)
            score += delta if p < 8 else -delta

        if ptype in (CHARIOT, CANNON):
            if p < 8:
                file_red[c].append(ptype)
            else:
                file_black[c].append(ptype)
        else:
            file_blockers[c] += 1

        if p < 8:
            if ptype == ADVISOR and r >= 7:
                red_a += 1
            elif ptype == ELEPHANT and r >= 5:
                red_e += 1
            if opening:
                # 开局出子规律：快出车 > 出马/中炮 > 挺兵；抑制贪打兵
                if ptype == HORSE and sq not in (82, 88):
                    devel += 22
                elif ptype == CANNON:
                    # 炮入对方兵线：抑制开局贪打兵；中炮加分仅计己方半场
                    if r <= 3:
                        devel -= 80
                    elif c == 4:
                        devel += 26
                    elif c in (2, 6):
                        devel += 10
                elif ptype == PAWN and r == 5 and c in (0, 2, 4, 6, 8):
                    devel += 14  # 挺兵开线，利出车
                elif ptype == CHARIOT:
                    # 车一平二仍在底线，须奖「离开原位」；抬离底线再加分
                    if sq not in (81, 89):
                        devel += 18
                        if r < 9:
                            devel += 12
                        if r <= 7:
                            devel += 6
        else:
            if ptype == ADVISOR and r <= 2:
                black_a += 1
            elif ptype == ELEPHANT and r <= 4:
                black_e += 1
            if opening:
                if ptype == HORSE and sq not in (1, 7):
                    devel -= 22
                elif ptype == CANNON:
                    if r >= 6:
                        devel += 80
                    elif c == 4:
                        devel -= 26
                    elif c in (2, 6):
                        devel -= 10
                elif ptype == PAWN and r == 4 and c in (0, 2, 4, 6, 8):
                    devel -= 14
                elif ptype == CHARIOT:
                    if sq not in (0, 8):
                        devel -= 18
                        if r > 0:
                            devel -= 12
                        if r >= 2:
                            devel -= 6

    score += devel
    score += red_a * 12 + red_e * 10
    score -= black_a * 12 + black_e * 10
    if red_a == 0:
        score -= 18
    if red_e == 0:
        score -= 14
    if black_a == 0:
        score += 18
    if black_e == 0:
        score += 14
    score += _file_control_from_cols(file_red, file_black, file_blockers)
    return score


def _line_empty(cells, src: int, dst: int) -> bool:
    """src 与 dst 在同一直线且中间没有子。两点重合不算。"""
    if src == dst:
        return False
    r1, c1 = divmod(src, COLS)
    r2, c2 = divmod(dst, COLS)
    if r1 != r2 and c1 != c2:
        return False
    if r1 == r2:
        step = 1 if c2 > c1 else -1
        col = c1 + step
        while col != c2:
            if cells[r1 * COLS + col]:
                return False
            col += step
        return True
    step = 1 if r2 > r1 else -1
    row = r1 + step
    while row != r2:
        if cells[row * COLS + c1]:
            return False
        row += step
    return True


def _count_bonus(count: int, first: int, extra: int) -> int:
    if count <= 0:
        return 0
    return first + extra * (count - 1)


def shape_delta(board) -> int:
    """空头炮、底线炮、中线炮、窝心马、卧槽马。红方视角，合计夹在 ±SHAPE_CAP。

    空头炮：炮与对方将帅同线且中间无子。第一门 220，其后每门 80。
    底线炮：我方炮在对方底线。第一门 160，其后每门 60。
    中线炮：我方炮在中路。第一门 120，其后每门 40。
    窝心马：马在己方九宫中心，马方 −180。
    卧槽马：马在对方卧槽且马腿通。打到将帅当前格 200，否则 120。
    """
    cells = board.cells
    red_king = black_king = -1
    for sq, piece in enumerate(cells):
        if piece and (piece & 7) == KING:
            if piece < 8:
                red_king = sq
            else:
                black_king = sq
    red_hollow = black_hollow = 0
    red_back = black_back = 0
    red_center = black_center = 0
    for sq, piece in enumerate(cells):
        if not piece or (piece & 7) != CANNON:
            continue
        row, col = divmod(sq, COLS)
        if piece < 8:
            if black_king >= 0 and _line_empty(cells, sq, black_king):
                red_hollow += 1
            if row == 0:
                red_back += 1
            if col == 4:
                red_center += 1
        else:
            if red_king >= 0 and _line_empty(cells, sq, red_king):
                black_hollow += 1
            if row == ROWS - 1:
                black_back += 1
            if col == 4:
                black_center += 1
    score = _count_bonus(red_hollow, _HOLLOW_FIRST, _HOLLOW_EXTRA)
    score -= _count_bonus(black_hollow, _HOLLOW_FIRST, _HOLLOW_EXTRA)
    score += _count_bonus(red_back, _BACK_FIRST, _BACK_EXTRA)
    score -= _count_bonus(black_back, _BACK_FIRST, _BACK_EXTRA)
    score += _count_bonus(red_center, _CENTER_FIRST, _CENTER_EXTRA)
    score -= _count_bonus(black_center, _CENTER_FIRST, _CENTER_EXTRA)
    if cells[8 * COLS + 4] == HORSE:
        score -= _HEART_HORSE
    if cells[1 * COLS + 4] == make(BLACK, HORSE):
        score += _HEART_HORSE
    for horse_sq, leg_sq, targets, color in _NICHE:
        piece = cells[horse_sq]
        if piece != make(color, HORSE) or cells[leg_sq]:
            continue
        king = black_king if color == RED else red_king
        if king < 0:
            continue
        hit = _NICHE_HIT if king in targets else _NICHE_EYE
        score += hit if color == RED else -hit
    if score > SHAPE_CAP:
        return SHAPE_CAP
    if score < -SHAPE_CAP:
        return -SHAPE_CAP
    return score


def threat_delta(board) -> int:
    """行棋方一步吃子里，兑完仍赚的最大子力。红方视角，黑走则为负。

    吃子后落点若能被对方吃回，收益改成被吃子减攻击子。将帅不计入。
    只记这一手能兑现的最大一笔，不把盘上所有受攻子加在一起。
    """
    from .movegen import generate_captures, is_attacked

    color = board.turn
    best = 0
    for frm, to in generate_captures(board, color):
        victim = board.cells[to]
        if not victim or (victim & 7) == KING:
            continue
        attacker = board.cells[frm]
        gain = PIECE_VALUE[victim & 7]
        board.apply((frm, to))
        try:
            if is_attacked(board, to, board.turn, king_face=False):
                gain -= PIECE_VALUE[attacker & 7]
        finally:
            board.undo()
        if gain > best:
            best = gain
    if best <= 0:
        return 0
    return best if color == RED else -best


def evaluate(board) -> int:
    """红方视角的静态分。价值网络可用时用网络，否则用手写评估。

    不含一步吃子。吃子和第一层将军由静搜展开，避免立足分提前截断。
    有网络时，形状分并进 ±NET_POS_CAP：网络已经顶满，形状不能再把
    丢车换炮抬回接近 0。没有网络时，形状分仍加在手写评估外面。
    """
    from .value_net import active, anchor_net, material_cp, raw_net_cp

    shape = shape_delta(board)
    if active():
        # 位置分 = 网络分 − 子力 + 形状，合计夹在 ±NET_POS_CAP。
        return anchor_net(
            raw_net_cp(board.cells, board.turn) + shape,
            material_cp(board.cells),
        )
    return evaluate_handcrafted(board) + shape


def evaluate_for(board, color: int) -> int:
    """返回指定方视角的评分。"""
    score = evaluate(board)
    return score if color == RED else -score


def see_value(board, move) -> int:
    """一层静态交换：吃子收益；若落点可被对方吃回则扣满攻击子价值。

    一层交换估值，供测试和诊断。搜索排序不再调用它。
    """
    from .movegen import is_attacked

    frm, to = move
    cells = board.cells
    victim = cells[to]
    if not victim:
        return 0
    attacker = cells[frm]
    gain = PIECE_VALUE[victim & 7]
    board.apply(move)
    try:
        # apply 后轮到对方；若对方能吃回落点子，按整子兑掉计
        defended = is_attacked(board, to, board.turn, king_face=False)
    finally:
        board.undo()
    if defended:
        return gain - PIECE_VALUE[attacker & 7]
    return gain
