# Static evaluation (red perspective) + SEE helper.


cdef int material_cp(CBoard* b) noexcept nogil:
    """红方视角子力，不含将帅。与 engine/value_net.py 的 material_cp 相同。"""
    cdef int sq, p, ptype, score
    score = 0
    for sq in range(SQUARES):
        p = b.cells[sq]
        if p == EMPTY:
            continue
        ptype = p & 7
        if ptype == KING:
            continue
        if p < 8:
            score += PIECE_VAL[ptype]
        else:
            score -= PIECE_VAL[ptype]
    return score


cdef int anchor_net(int net, int material) noexcept nogil:
    """与 value_net.anchor_net 相同。NET_POS_CAP = 300。"""
    cdef int gap = net - material
    if gap > 300:
        gap = 300
    elif gap < -300:
        gap = -300
    return material + gap


cdef int threat_delta(CBoard* b) noexcept nogil:
    """与 engine/evaluate.py 的 threat_delta 相同。"""
    cdef int frms[MAX_MOVES], tos[MAX_MOVES]
    cdef int n, i, frm, to, victim, attacker, gain, best
    best = 0
    n = generate_captures(b, b.turn, False, False, frms, tos)
    for i in range(n):
        frm = frms[i]
        to = tos[i]
        victim = b.cells[to]
        if victim == EMPTY or (victim & 7) == KING:
            continue
        attacker = b.cells[frm]
        gain = PIECE_VAL[victim & 7]
        board_apply(b, frm, to)
        if is_attacked(b, to, b.turn, False):
            gain -= PIECE_VAL[attacker & 7]
        board_undo(b)
        if gain > best:
            best = gain
    if best <= 0:
        return 0
    if b.turn == BLACK:
        return -best
    return best


cdef int _shape_clamp(int score) noexcept nogil:
    if score > 400:
        return 400
    if score < -400:
        return -400
    return score


cdef int _count_bonus(int count, int first, int extra) noexcept nogil:
    if count <= 0:
        return 0
    return first + extra * (count - 1)


cdef bint _line_empty(CBoard* b, int src, int dst) noexcept nogil:
    """src 与 dst 同线且中间无子。"""
    cdef int r1, c1, r2, c2, step, cursor
    if src == dst:
        return False
    r1 = src // COLS
    c1 = src % COLS
    r2 = dst // COLS
    c2 = dst % COLS
    if r1 != r2 and c1 != c2:
        return False
    if r1 == r2:
        step = 1 if c2 > c1 else -1
        cursor = c1 + step
        while cursor != c2:
            if b.cells[r1 * COLS + cursor]:
                return False
            cursor += step
        return True
    step = 1 if r2 > r1 else -1
    cursor = r1 + step
    while cursor != r2:
        if b.cells[cursor * COLS + c1]:
            return False
        cursor += step
    return True


cdef int _niche_bonus(CBoard* b, int horse_sq, int leg_sq, int t0, int t1,
                      int king_sq, int horse) noexcept nogil:
    if king_sq < 0 or b.cells[horse_sq] != horse or b.cells[leg_sq] != EMPTY:
        return 0
    if king_sq == t0 or king_sq == t1:
        return 200
    return 120


cdef int shape_delta(CBoard* b) noexcept nogil:
    """与 engine/evaluate.py 的 shape_delta 相同。"""
    cdef int score, sq, piece, r, c, red_hollow, black_hollow
    cdef int red_back, black_back, red_center, black_center
    cdef int red_king, black_king, red_horse, black_horse
    red_king = b.kings[0]
    black_king = b.kings[1]
    red_hollow = 0
    black_hollow = 0
    red_back = 0
    black_back = 0
    red_center = 0
    black_center = 0
    for sq in range(SQUARES):
        piece = b.cells[sq]
        if (piece & 7) != CANNON or piece == 0:
            continue
        r = sq // COLS
        c = sq % COLS
        if piece < 8:
            if black_king >= 0 and _line_empty(b, sq, black_king):
                red_hollow += 1
            if r == 0:
                red_back += 1
            if c == 4:
                red_center += 1
        else:
            if red_king >= 0 and _line_empty(b, sq, red_king):
                black_hollow += 1
            if r == 9:
                black_back += 1
            if c == 4:
                black_center += 1
    score = _count_bonus(red_hollow, 220, 80) - _count_bonus(black_hollow, 220, 80)
    score += _count_bonus(red_back, 160, 60) - _count_bonus(black_back, 160, 60)
    score += _count_bonus(red_center, 120, 40) - _count_bonus(black_center, 120, 40)
    if b.cells[76] == HORSE:
        score -= 180
    if b.cells[13] == ((BLACK << 3) | HORSE):
        score += 180
    red_horse = HORSE
    black_horse = (BLACK << 3) | HORSE
    score += _niche_bonus(b, 11, 12, 4, 22, black_king, red_horse)
    score += _niche_bonus(b, 15, 14, 4, 22, black_king, red_horse)
    score -= _niche_bonus(b, 74, 75, 85, 67, red_king, black_horse)
    score -= _niche_bonus(b, 78, 77, 85, 67, red_king, black_horse)
    return _shape_clamp(score)


cdef int evaluate_board(CBoard* b) noexcept nogil:
    cdef int* cells = b.cells
    cdef int score = b.base_score
    # 立足分不含一步吃子。吃子交给静搜，避免 stand >= beta 时不再验证。
    if VALUE_READY:
        # 形状并进 ±300。网络已经顶满时，不能再靠中线炮等把丢子抬回去。
        return anchor_net(value_score(b.value_red, b.value_black) + shape_delta(b), material_cp(b))
    cdef bint opening = board_is_opening(b)
    cdef int red_a = 0, red_e = 0, black_a = 0, black_e = 0, devel = 0
    cdef int file_red_ch[9], file_red_ca[9], file_black_ch[9], file_black_ca[9]
    cdef int file_blockers[9]
    cdef int sq, p, ptype, r, c, open_bonus, center, i, pst, delta
    cdef int pawn_keep, pawn_scale

    for c in range(COLS):
        file_red_ch[c] = 0
        file_red_ca[c] = 0
        file_black_ch[c] = 0
        file_black_ca[c] = 0
        file_blockers[c] = 0

    # 吃兵全程压低。开局更低；中局和残局同一档，不恢复满值 100。
    if opening:
        pawn_keep = 30
        pawn_scale = 50
    else:
        pawn_keep = 45
        pawn_scale = 70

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
        r = sq // COLS
        c = sq % COLS

        if ptype == CHARIOT or ptype == CANNON:
            if p < 8:
                if ptype == CHARIOT:
                    file_red_ch[c] += 1
                else:
                    file_red_ca[c] += 1
            else:
                if ptype == CHARIOT:
                    file_black_ch[c] += 1
                else:
                    file_black_ca[c] += 1
        else:
            file_blockers[c] += 1

        if opening:
            score += DEEP_ARR[p * SQUARES + sq]

        if pawn_keep >= 0 and ptype == PAWN:
            if p < 8:
                pst = PST_FLAT_ARR[PAWN][sq]
            else:
                pst = PST_FLAT_ARR[PAWN][MIRROR_ARR[sq]]
            delta = (pawn_keep + pst * pawn_scale / 100) - (PIECE_VAL[PAWN] + pst)
            if p < 8:
                score += delta
            else:
                score -= delta

        if p < 8:
            if ptype == ADVISOR and r >= 7:
                red_a += 1
            elif ptype == ELEPHANT and r >= 5:
                red_e += 1
            if opening:
                if ptype == HORSE and sq != 82 and sq != 88:
                    devel += 22
                elif ptype == CANNON:
                    if r <= 3:
                        devel -= 80
                    elif c == 4:
                        devel += 26
                    elif c == 2 or c == 6:
                        devel += 10
                elif ptype == PAWN and r == 5 and (c == 0 or c == 2 or c == 4 or c == 6 or c == 8):
                    devel += 14
                elif ptype == CHARIOT:
                    if sq != 81 and sq != 89:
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
                if ptype == HORSE and sq != 1 and sq != 7:
                    devel -= 22
                elif ptype == CANNON:
                    if r >= 6:
                        devel += 80
                    elif c == 4:
                        devel -= 26
                    elif c == 2 or c == 6:
                        devel -= 10
                elif ptype == PAWN and r == 4 and (c == 0 or c == 2 or c == 4 or c == 6 or c == 8):
                    devel -= 14
                elif ptype == CHARIOT:
                    if sq != 0 and sq != 8:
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

    for c in range(COLS):
        open_bonus = 14 if file_blockers[c] == 0 else (8 if file_blockers[c] <= 2 else 0)
        center = 6 if c == 4 else (3 if c == 3 or c == 5 else 0)
        for i in range(file_red_ch[c]):
            score += open_bonus + center + 4
        for i in range(file_red_ca[c]):
            score += open_bonus + center + 2
        for i in range(file_black_ch[c]):
            score -= open_bonus + center + 4
        for i in range(file_black_ca[c]):
            score -= open_bonus + center + 2
    return score + shape_delta(b)


cdef inline int see_value(CBoard* b, int frm, int to) noexcept nogil:
    cdef int victim = b.cells[to]
    cdef int attacker
    cdef int gain
    cdef bint defended
    if not victim:
        return 0
    attacker = b.cells[frm]
    gain = PIECE_VAL[victim & 7]
    board_apply(b, frm, to)
    # apply 后 turn 为对方；落点可被吃回则扣满攻击子
    defended = is_attacked(b, to, b.turn, False)
    board_undo(b)
    if defended:
        return gain - PIECE_VAL[attacker & 7]
    return gain
