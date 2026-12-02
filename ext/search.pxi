# Alpha-beta search with TT, null move, LMR, aspiration, quiescence.
# 单线程。置换表不加锁。

cdef enum:
    MATE_SCORE = 100000
    INF_SCORE = 10000000
    MAX_PLY = 64
    ASPIRATION = 60
    PERP_CHECK = 30000
    PERP_SLACK = 512
    TT_SIZE = 1 << 20
    TT_MASK = (1 << 20) - 1
    TT_EXACT = 0
    TT_LOWER = 1
    TT_UPPER = 2


cdef unsigned long long TT_KEY[1048576]
cdef int TT_DEPTH[1048576]
cdef int TT_SCORE[1048576]
cdef int TT_FLAG[1048576]
cdef int TT_FROM[1048576]
cdef int TT_TO[1048576]
cdef int TT_AGE[1048576]


cdef int SEARCH_GEN = 0
cdef int TT_EPOCH = 0
cdef int NULL_MIN_PIECES = 13
cdef int QUIET_PRIOR[8100]


cdef struct Searcher:
    CBoard board
    double start
    double time_limit
    double deadline
    int max_depth
    int root_side
    long long nodes
    bint aborted
    int cancel_gen
    int killers_frm[64][2]
    int killers_to[64][2]
    int history[8100]
    int root_tt_frm
    int root_tt_to
    # 只在根的全窗口搜索里记下对方应着。不参与剪枝和打分。
    bint capture_pv
    int capture_root_frm
    int capture_root_to
    int reply_root_frm
    int reply_root_to
    int reply_frm
    int reply_to
    int cont_frm
    int cont_to
    int pv_reply_root_frm
    int pv_reply_root_to
    int pv_reply_frm
    int pv_reply_to
    int pv_cont_frm
    int pv_cont_to


cdef inline double now_sec():
    import time
    return time.perf_counter()


cdef void searcher_reset(Searcher* s, CBoard* b, int max_depth) noexcept nogil:
    cdef int i
    board_clone(&s.board, b)
    s.max_depth = max_depth
    s.root_side = b.turn
    s.nodes = 0
    s.aborted = False
    s.root_tt_frm = -1
    s.root_tt_to = -1
    s.capture_pv = False
    s.capture_root_frm = -1
    s.capture_root_to = -1
    s.reply_root_frm = -1
    s.reply_root_to = -1
    s.reply_frm = -1
    s.reply_to = -1
    s.cont_frm = -1
    s.cont_to = -1
    s.pv_reply_root_frm = -1
    s.pv_reply_root_to = -1
    s.pv_reply_frm = -1
    s.pv_reply_to = -1
    s.pv_cont_frm = -1
    s.pv_cont_to = -1
    for i in range(MAX_PLY):
        s.killers_frm[i][0] = -1
        s.killers_to[i][0] = -1
        s.killers_frm[i][1] = -1
        s.killers_to[i][1] = -1
    for i in range(8100):
        s.history[i] = 0


cdef void searcher_init(Searcher* s, CBoard* b, double time_limit, int max_depth):
    searcher_reset(s, b, max_depth)
    s.start = now_sec()
    s.time_limit = time_limit
    s.deadline = s.start + time_limit
    s.cancel_gen = SEARCH_GEN


cdef inline void time_check(Searcher* s) noexcept nogil:
    # 每 512 节点短暂拿回 GIL，监听线程才能打断这一轮
    if (s.nodes & 511) == 0:
        with gil:
            if SEARCH_GEN != s.cancel_gen or now_sec() > s.deadline:
                s.aborted = True


cdef inline void tt_clear():
    cdef int i
    for i in range(TT_SIZE):
        TT_DEPTH[i] = -1
        TT_AGE[i] = 0


cdef void tt_new_search():
    """新的一次根搜索。上一局面的置换表分数不再沿用。

    长将分依赖这条着法栈。把「将军值得高分」带到下一张截图，
    搜索会在将帅来回的局面上继续将军。
    """
    global TT_EPOCH
    TT_EPOCH += 1
    if TT_EPOCH >= 0x7FFFFF:
        tt_clear()
        TT_EPOCH = 1


cdef inline bint tt_probe(unsigned long long key, int* depth, int* score, int* flag,
                          int* frm, int* to) noexcept nogil:
    cdef int i = <int>(key & TT_MASK)
    if TT_AGE[i] == TT_EPOCH and TT_KEY[i] == key and TT_DEPTH[i] >= 0:
        depth[0] = TT_DEPTH[i]
        score[0] = TT_SCORE[i]
        flag[0] = TT_FLAG[i]
        frm[0] = TT_FROM[i]
        to[0] = TT_TO[i]
        return True
    return False


cdef inline int perp_magnitude(int ply) noexcept nogil:
    if ply < 0:
        ply = 0
    if ply > PERP_SLACK:
        ply = PERP_SLACK
    return PERP_CHECK - ply


cdef inline bint is_perp_score(int score) noexcept nogil:
    cdef int mag = score if score >= 0 else -score
    return mag >= PERP_CHECK - PERP_SLACK and mag <= PERP_CHECK


cdef inline int tt_adjust_store(int score, int ply) noexcept nogil:
    """杀棋分按 ply 换算后再写入置换表，换路径取出时步数才对。"""
    if score > MATE_SCORE - 1000:
        return score + ply
    if score < -(MATE_SCORE - 1000):
        return score - ply
    return score


cdef inline int tt_adjust_probe(int score, int ply) noexcept nogil:
    if score > MATE_SCORE - 1000:
        return score - ply
    if score < -(MATE_SCORE - 1000):
        return score + ply
    return score


cdef int cycle_score(CBoard* b, int ply) noexcept nogil:
    """最近一圈只有一方步步将军时，从行棋方视角给出大负分；否则 0。"""
    cdef unsigned long long h = board_hash(b)
    cdef int n = b.hash_len - 1
    cdef int k = -1
    cdef int i, span
    cdef bint us_all, them_all, gave
    cdef int mag
    if b.undo_len != n:
        return 0
    for i in range(n - 1, -1, -1):
        if b.hash_stack[i] == h:
            k = i
            break
    if k < 0:
        return 0
    span = n - k
    if span < 2 or (span & 1) != 0:
        return 0
    us_all = True
    them_all = True
    for i in range(span):
        if b.undo_stack[k + i].is_null:
            return 0
        gave = b.undo_stack[k + i].gave_check != 0
        if (i & 1) == 0:
            if not gave:
                us_all = False
        elif not gave:
            them_all = False
    if us_all == them_all:
        return 0
    mag = perp_magnitude(ply)
    if us_all:
        return -mag
    return mag


cdef int exchange_penalty_of(CBoard* b, int frm, int to, int root_side,
                             bint checked) noexcept nogil:
    """我方主动兑车、马、炮且一层交换约打平时的罚分。

    子数 ≥24 为 60，≤12 为 0，中间按子数下降。与 engine/search.py 同一公式。
    """
    cdef int victim, kind, see, count
    if b.turn != root_side or checked:
        return 0
    victim = b.cells[to]
    if not victim:
        return 0
    kind = victim & 7
    if kind != HORSE and kind != CHARIOT and kind != CANNON:
        return 0
    see = see_value(b, frm, to)
    if see < -30 or see > 80:
        return 0
    count = b.piece_count
    if count <= 12:
        return 0
    if count >= 24:
        return 60
    return 60 * (count - 12) / 12


cdef int drop_perpetual_checks(CBoard* b, int* frms, int* tos, int n,
                               int ply) noexcept nogil:
    """拿掉走完会形成单方长将的着法。返回保留下来的着法数。"""
    cdef int i, kept, sc
    cdef bint gives
    kept = 0
    for i in range(n):
        board_apply(b, frms[i], tos[i])
        if not board_is_repetition(b):
            board_undo(b)
            frms[kept] = frms[i]
            tos[kept] = tos[i]
            kept += 1
            continue
        gives = in_check(b, b.turn)
        board_stamp_check(b, gives)
        sc = cycle_score(b, ply + 1) if gives else 0
        board_undo(b)
        if gives and sc > 0 and is_perp_score(sc):
            continue
        frms[kept] = frms[i]
        tos[kept] = tos[i]
        kept += 1
    return kept


cdef inline void tt_store(unsigned long long key, int depth, int score, int flag,
                          int frm, int to) noexcept nogil:
    cdef int i = <int>(key & TT_MASK)
    if TT_AGE[i] == TT_EPOCH and TT_KEY[i] == key and TT_DEPTH[i] > depth:
        return
    TT_KEY[i] = key
    TT_DEPTH[i] = depth
    TT_SCORE[i] = score
    TT_FLAG[i] = flag
    TT_FROM[i] = frm
    TT_TO[i] = to
    TT_AGE[i] = TT_EPOCH


cdef void order_moves(Searcher* s, int* frms, int* tos, int n, int ply,
                      int tt_frm, int tt_to) noexcept nogil:
    cdef int scores[MAX_MOVES]
    cdef int i, j, victim, attacker_ptype, sc, best_i, tmp

    for i in range(n):
        victim = s.board.cells[tos[i]]
        if frms[i] == tt_frm and tos[i] == tt_to and tt_frm >= 0:
            sc = 10000000
        elif victim:
            attacker_ptype = s.board.cells[frms[i]] & 7
            sc = (100000
                  + PIECE_VAL[victim & 7] * 10
                  - PIECE_VAL[attacker_ptype])
        elif ply < MAX_PLY and frms[i] == s.killers_frm[ply][0] and tos[i] == s.killers_to[ply][0]:
            sc = 90000
        elif ply < MAX_PLY and frms[i] == s.killers_frm[ply][1] and tos[i] == s.killers_to[ply][1]:
            sc = 89000
        else:
            sc = s.history[frms[i] * 90 + tos[i]] + QUIET_PRIOR[frms[i] * 90 + tos[i]]
        scores[i] = sc

    # selection sort descending
    for i in range(n):
        best_i = i
        for j in range(i + 1, n):
            if scores[j] > scores[best_i]:
                best_i = j
        if best_i != i:
            tmp = scores[i]; scores[i] = scores[best_i]; scores[best_i] = tmp
            tmp = frms[i]; frms[i] = frms[best_i]; frms[best_i] = tmp
            tmp = tos[i]; tos[i] = tos[best_i]; tos[best_i] = tmp


cdef int quiesce(Searcher* s, int alpha, int beta, int ply, int qdepth) noexcept nogil:
    cdef int stand, checked, qcap, n, i, w, victim, score
    cdef bint is_cap, gives
    cdef int frms[MAX_MOVES], tos[MAX_MOVES]
    s.nodes += 1
    time_check(s)
    if s.aborted:
        return 0

    stand = evaluate_board(&s.board)
    if s.board.turn == BLACK:
        stand = -stand

    checked = in_check(&s.board, s.board.turn)
    board_stamp_check(&s.board, checked)
    if ply > 0 and board_is_repetition(&s.board):
        return cycle_score(&s.board, ply)
    if checked:
        qcap = s.max_depth + 4
    else:
        qcap = s.max_depth + 2
    if qdepth >= qcap:
        return stand
    if not checked:
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        if qdepth == 0:
            # 第一层除吃子外再搜将军，后面的静搜仍只搜吃子
            n = generate_legal(&s.board, s.board.turn, True, False, frms, tos)
            w = 0
            for i in range(n):
                is_cap = s.board.cells[tos[i]] != EMPTY
                if not is_cap:
                    board_apply(&s.board, frms[i], tos[i])
                    gives = in_check(&s.board, s.board.turn)
                    board_undo(&s.board)
                    if not gives:
                        continue
                frms[w] = frms[i]
                tos[w] = tos[i]
                w += 1
            n = w
        else:
            n = generate_captures(&s.board, s.board.turn, True, False, frms, tos)
    else:
        n = generate_legal(&s.board, s.board.turn, True, True, frms, tos)
        if n == 0:
            return -MATE_SCORE + ply

    if n > 0:
        n = drop_perpetual_checks(&s.board, frms, tos, n, ply)
    if checked and n == 0:
        return -perp_magnitude(ply)

    order_moves(s, frms, tos, n, ply, -1, -1)
    for i in range(n):
        if not checked:
            victim = s.board.cells[tos[i]]
            if victim and stand + PIECE_VAL[victim & 7] + 200 < alpha:
                continue
        board_apply(&s.board, frms[i], tos[i])
        score = -quiesce(s, -beta, -alpha, ply + 1, qdepth + 1)
        board_undo(&s.board)
        if s.aborted:
            return 0
        if score >= beta:
            return score
        if score > alpha:
            alpha = score
    return alpha


cdef void note_pv_reply(Searcher* s, int frm, int to, bint full_window) noexcept nogil:
    """根的全窗口搜索里，对方这一着刚成为最佳时记下它和我方续着。

    此时子节点刚把续着写入置换表，还没被后续着法盖掉。只记着法，不改分数。
    """
    cdef int d, sc, flag, cf, ct
    s.reply_root_frm = s.capture_root_frm
    s.reply_root_to = s.capture_root_to
    s.reply_frm = frm
    s.reply_to = to
    s.cont_frm = -1
    s.cont_to = -1
    if not full_window:
        return
    if not tt_probe(board_hash(&s.board), &d, &sc, &flag, &cf, &ct):
        return
    if cf < 0:
        return
    s.cont_frm = cf
    s.cont_to = ct


cdef int negamax(Searcher* s, int depth, int alpha, int beta, int ply, bint allow_null) noexcept nogil:
    cdef int key_depth, key_score, key_flag, tt_frm, tt_to
    cdef unsigned long long key
    cdef bint checked
    cdef int R, alpha_orig, n, i, is_capture, reduction, score, best, best_frm, best_to, flag
    cdef int stand, quiet_n, lmp_limit, stored, pen
    cdef bint futile, is_tt, gives_check, pv_node, full_window
    cdef int frms[MAX_MOVES], tos[MAX_MOVES]

    s.nodes += 1
    time_check(s)
    if s.aborted:
        return 0

    if ply > 0 and board_is_repetition(&s.board):
        board_stamp_check(&s.board, in_check(&s.board, s.board.turn))
        return cycle_score(&s.board, ply)

    if depth <= 0:
        return quiesce(s, alpha, beta, ply, 0)

    key = board_hash(&s.board)
    tt_frm = -1
    tt_to = -1
    if tt_probe(key, &key_depth, &key_score, &key_flag, &tt_frm, &tt_to):
        key_score = tt_adjust_probe(key_score, ply)
        if key_depth >= depth:
            if key_flag == TT_EXACT:
                return key_score
            if key_flag == TT_LOWER and key_score > alpha:
                alpha = key_score
            elif key_flag == TT_UPPER and key_score < beta:
                beta = key_score
            if alpha >= beta:
                return key_score

    checked = in_check(&s.board, s.board.turn)
    board_stamp_check(&s.board, checked)

    # 根以下才剪。吃子、将军、置换表着法不剪。
    futile = False
    if ply > 0 and not checked and depth <= 2 and beta < MATE_SCORE - 1000:
        stand = evaluate_board(&s.board)
        if s.board.turn == BLACK:
            stand = -stand
        if depth == 1:
            stand += 300
        else:
            stand += 550
        if stand <= alpha:
            futile = True

    if (allow_null and depth >= 3 and ply > 0 and not checked
            and s.board.piece_count >= NULL_MIN_PIECES
            and beta < INF_SCORE // 2 and alpha > -INF_SCORE // 2):
        R = 3 if depth >= 6 else 2
        board_apply_null(&s.board)
        score = -negamax(s, depth - 1 - R, -beta, -beta + 1, ply + 1, False)
        board_undo(&s.board)
        if s.aborted:
            return 0
        if score >= beta and not is_perp_score(score):
            return score

    alpha_orig = alpha
    n = generate_legal(&s.board, s.board.turn, True, checked, frms, tos)
    if n == 0:
        return -MATE_SCORE + ply
    n = drop_perpetual_checks(&s.board, frms, tos, n, ply)
    if n == 0:
        return -perp_magnitude(ply)

    order_moves(s, frms, tos, n, ply, tt_frm, tt_to)
    best = -INF_SCORE
    best_frm = -1
    best_to = -1
    quiet_n = 0
    # 进入时窗口宽于 1 分就是主变节点。LMP / 减层只发生在窄窗口上。
    pv_node = beta > alpha + 1
    if depth == 1:
        lmp_limit = 8
    elif depth == 2:
        lmp_limit = 12
    elif depth == 3:
        lmp_limit = 18
    else:
        lmp_limit = 0
    for i in range(n):
        is_capture = 1 if s.board.cells[tos[i]] else 0
        is_tt = tt_frm >= 0 and frms[i] == tt_frm and tos[i] == tt_to
        if ply > 0 and not pv_node and not checked and not is_capture and not is_tt:
            quiet_n += 1
            if futile or (depth <= 3 and quiet_n > lmp_limit):
                board_apply(&s.board, frms[i], tos[i])
                gives_check = in_check(&s.board, s.board.turn)
                board_undo(&s.board)
                if not gives_check:
                    continue
        reduction = 0
        if (not pv_node and depth >= 3 and i >= 4 and not is_capture and not checked
                and not is_tt):
            # 深度未到 6 最多减 1 层；更深时排在后面的安静着才减 2 层
            reduction = 2 if depth >= 6 and i >= 8 else 1
            if reduction > depth - 1:
                reduction = depth - 1

        pen = exchange_penalty_of(&s.board, frms[i], tos[i], s.root_side, checked)
        board_apply(&s.board, frms[i], tos[i])
        if i == 0:
            full_window = True
            score = -negamax(s, depth - 1 - reduction, -beta, -alpha, ply + 1, True)
        else:
            # 第一着之后先用窄窗口；减层或窄窗口没分出胜负再按原深度重搜
            full_window = False
            score = -negamax(s, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, True)
            if score > alpha and not s.aborted and (reduction or score < beta):
                full_window = True
                score = -negamax(s, depth - 1, -beta, -alpha, ply + 1, True)
        # 走子尚未撤销：这一着若是对方最佳应着，续着还在表里
        if s.capture_pv and ply == 1 and not s.aborted and score > best:
            note_pv_reply(s, frms[i], tos[i], full_window)
        board_undo(&s.board)
        if s.aborted:
            return 0
        if (pen and not is_perp_score(score)
                and score < MATE_SCORE - 1000 and score > -(MATE_SCORE - 1000)):
            score -= pen

        if score > best:
            best = score
            best_frm = frms[i]
            best_to = tos[i]
        if score > alpha:
            alpha = score
            if alpha >= beta:
                if not is_capture and ply < MAX_PLY:
                    if not (s.killers_frm[ply][0] == frms[i] and s.killers_to[ply][0] == tos[i]):
                        s.killers_frm[ply][1] = s.killers_frm[ply][0]
                        s.killers_to[ply][1] = s.killers_to[ply][0]
                        s.killers_frm[ply][0] = frms[i]
                        s.killers_to[ply][0] = tos[i]
                    s.history[frms[i] * 90 + tos[i]] += depth * depth
                break

    if best <= alpha_orig:
        flag = TT_UPPER
    elif best >= beta:
        flag = TT_LOWER
    else:
        flag = TT_EXACT
    if not is_perp_score(best):
        stored = tt_adjust_store(best, ply)
        tt_store(key, depth, stored, flag, best_frm, best_to)
    return best


cdef int root_search(Searcher* s, int depth, int alpha, int beta,
                     int* out_frm, int* out_to, int* out_score,
                     int* rfrms, int* rtos, int* rscores, int* rexact, int* rn) noexcept nogil:
    cdef int frms[MAX_MOVES], tos[MAX_MOVES]
    cdef int n, i, prev_alpha, score, pen, kept_frm, kept_to
    cdef int best_score = -INF_SCORE
    cdef int best_frm = -1, best_to = -1
    cdef bint captured, root_checked

    n = generate_legal(&s.board, s.board.turn, False, False, frms, tos)
    if n == 0:
        out_frm[0] = -1
        out_to[0] = -1
        out_score[0] = -MATE_SCORE
        rn[0] = 0
        return 0
    kept_frm = frms[0]
    kept_to = tos[0]
    root_checked = in_check(&s.board, s.board.turn)
    n = drop_perpetual_checks(&s.board, frms, tos, n, 0)
    if n == 0:
        out_frm[0] = kept_frm
        out_to[0] = kept_to
        out_score[0] = -perp_magnitude(0)
        rfrms[0] = kept_frm
        rtos[0] = kept_to
        rscores[0] = out_score[0]
        rexact[0] = 1
        rn[0] = 1
        return 1

    order_moves(s, frms, tos, n, 0, s.root_tt_frm, s.root_tt_to)
    rn[0] = 0
    for i in range(n):
        prev_alpha = alpha
        pen = exchange_penalty_of(&s.board, frms[i], tos[i], s.root_side, root_checked)
        board_apply(&s.board, frms[i], tos[i])
        if i == 0:
            captured = True
            s.capture_root_frm = frms[i]
            s.capture_root_to = tos[i]
            s.capture_pv = True
            score = -negamax(s, depth - 1, -beta, -alpha, 1, True)
            s.capture_pv = False
        else:
            captured = False
            score = -negamax(s, depth - 1, -alpha - 1, -alpha, 1, True)
            if score > alpha and score < beta and not s.aborted:
                captured = True
                s.capture_root_frm = frms[i]
                s.capture_root_to = tos[i]
                s.capture_pv = True
                score = -negamax(s, depth - 1, -beta, -alpha, 1, True)
                s.capture_pv = False
        board_undo(&s.board)
        if s.aborted:
            break
        if (pen and not is_perp_score(score)
                and score < MATE_SCORE - 1000 and score > -(MATE_SCORE - 1000)):
            score -= pen
        rfrms[rn[0]] = frms[i]
        rtos[rn[0]] = tos[i]
        rscores[rn[0]] = score
        rexact[rn[0]] = 1 if score > prev_alpha else 0
        rn[0] += 1
        if score > best_score:
            best_score = score
            best_frm = frms[i]
            best_to = tos[i]
            s.root_tt_frm = best_frm
            s.root_tt_to = best_to
            # 窄窗口或未展开的着法没有应着记录，丢掉上一着的记录
            if not captured or s.reply_root_frm != frms[i] or s.reply_root_to != tos[i]:
                s.reply_root_frm = frms[i]
                s.reply_root_to = tos[i]
                s.reply_frm = -1
                s.reply_to = -1
                s.cont_frm = -1
                s.cont_to = -1
        if score > alpha:
            alpha = score
            if alpha >= beta:
                break

    out_frm[0] = best_frm
    out_to[0] = best_to
    out_score[0] = best_score
    return 1


cdef inline bint pv_causes_repetition(CBoard* b, int move_frm, int move_to) noexcept nogil:
    """允许单次进退；禁止走成已出现过的局面（连续循环）。"""
    cdef bint rep
    board_apply(b, move_frm, move_to)
    rep = board_is_repetition(b)
    board_undo(b)
    return rep


cdef inline bint pv_move_ok(CBoard* b, int move_frm, int move_to) noexcept nogil:
    if move_frm < 0:
        return False
    return not pv_causes_repetition(b, move_frm, move_to)


cdef inline bint pv_is_forbidden(int move_frm, int move_to,
                                 int* bad_frms, int* bad_tos, int bad_n) noexcept nogil:
    cdef int i
    for i in range(bad_n):
        if bad_frms[i] == move_frm and bad_tos[i] == move_to:
            return True
    return False


cdef int extract_pv(Searcher* s, int first_frm, int first_to, int max_len, bint fill,
                    int* pv_frms, int* pv_tos):
    cdef CBoard scratch
    cdef int ply, n, i, found, move_frm, move_to, remain, pv_len
    cdef int frms[MAX_MOVES], tos[MAX_MOVES]
    cdef int bm_frm, bm_to, bm_score, rn
    cdef int rfrms[MAX_MOVES], rtos[MAX_MOVES], rscores[MAX_MOVES], rexact[MAX_MOVES]
    cdef int e_depth, e_score, e_flag, e_frm, e_to
    cdef CBoard saved
    cdef int bad_frms[MAX_MOVES], bad_tos[MAX_MOVES], bad_n, attempt
    cdef int chosen_frm, chosen_to

    board_clone(&scratch, &s.board)
    move_frm = first_frm
    move_to = first_to
    pv_len = 0
    if fill:
        if s.deadline < now_sec() + 0.8:
            s.deadline = now_sec() + 0.8

    for ply in range(max_len):
        n = generate_legal(&scratch, scratch.turn, False, False, frms, tos)
        if n == 0:
            break
        bad_n = 0
        chosen_frm = -1
        chosen_to = -1
        for attempt in range(n + 1):
            found = 0
            if move_frm >= 0 and not pv_is_forbidden(move_frm, move_to, bad_frms, bad_tos, bad_n):
                for i in range(n):
                    if frms[i] == move_frm and tos[i] == move_to:
                        found = 1
                        break
            if not found:
                if not fill:
                    break
                saved = s.board
                s.board = scratch
                remain = max_len - ply
                if remain < 1:
                    remain = 1
                if remain > 3:
                    remain = 3
                root_search(s, remain, -INF_SCORE, INF_SCORE,
                            &bm_frm, &bm_to, &bm_score,
                            rfrms, rtos, rscores, rexact, &rn)
                s.board = saved
                if s.aborted:
                    s.aborted = False
                move_frm = bm_frm
                move_to = bm_to
                found = 0
                if (move_frm >= 0
                        and not pv_is_forbidden(move_frm, move_to, bad_frms, bad_tos, bad_n)
                        and pv_move_ok(&scratch, move_frm, move_to)):
                    n = generate_legal(&scratch, scratch.turn, False, False, frms, tos)
                    for i in range(n):
                        if frms[i] == move_frm and tos[i] == move_to:
                            found = 1
                            break
                if not found:
                    # 续搜着会重复局面：按着法排序改选
                    n = generate_legal(&scratch, scratch.turn, False, False, frms, tos)
                    saved = s.board
                    s.board = scratch
                    order_moves(s, frms, tos, n, 0, -1, -1)
                    s.board = saved
                    move_frm = -1
                    move_to = -1
                    for i in range(n):
                        if pv_is_forbidden(frms[i], tos[i], bad_frms, bad_tos, bad_n):
                            continue
                        if pv_move_ok(&scratch, frms[i], tos[i]):
                            move_frm = frms[i]
                            move_to = tos[i]
                            found = 1
                            break
                if not found:
                    break
            if not pv_move_ok(&scratch, move_frm, move_to):
                if bad_n < MAX_MOVES:
                    bad_frms[bad_n] = move_frm
                    bad_tos[bad_n] = move_to
                    bad_n += 1
                move_frm = -1
                move_to = -1
                if not fill:
                    break
                continue
            chosen_frm = move_frm
            chosen_to = move_to
            break
        if chosen_frm < 0:
            break
        pv_frms[pv_len] = chosen_frm
        pv_tos[pv_len] = chosen_to
        pv_len += 1
        board_apply(&scratch, chosen_frm, chosen_to)
        # 第 2、3 手优先用搜索当时记下的应着，避免事后被置换表盖掉
        if pv_len == 1 and s.pv_reply_frm >= 0:
            move_frm = s.pv_reply_frm
            move_to = s.pv_reply_to
        elif pv_len == 2 and s.pv_cont_frm >= 0:
            move_frm = s.pv_cont_frm
            move_to = s.pv_cont_to
        elif tt_probe(board_hash(&scratch), &e_depth, &e_score, &e_flag, &e_frm, &e_to):
            move_frm = e_frm
            move_to = e_to
        else:
            move_frm = -1
            move_to = -1
    return pv_len
