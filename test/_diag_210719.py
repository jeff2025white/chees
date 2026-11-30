"""检查 capture_20261123_210719 是否存在弃车九的决策。"""
from engine import decide_position
from engine.board import Board
from engine.book import iccs_to_move
from engine.constants import BLACK, CHARIOT, COLS, RED
from engine.decide import mirror_grid
from engine.movegen import generate_legal, is_attacked
from engine.notation import chinese_notation, move_to_iccs, piece_name, sq_to_iccs
from engine.recognize import analyze_image

NUM = ["", "一", "二", "三", "四", "五", "六", "七", "八", "九"]


def main():
    path = r"G:\chessCn\images\capture_20261123_210719.png"
    a = analyze_image(path)
    print("view", a.view_side, "red_bottom", a.red_bottom, "hit", a.hit)
    print(a.grid_str)

    d = decide_position(
        grid=a.grid_str,
        side=a.view_side,
        view_side=a.view_side,
        time_limit=10.0,
        max_depth=8,
        top_n=0,
        fill_pv=True,
    )
    best = d["best_move"]
    print(
        "best", best["chinese"], best["iccs"], best["score_text"],
        "captured", best.get("captured"),
    )
    print("reason", best.get("reason"))
    print("tags", best.get("tags"))
    print("search", d["search"])
    print("pv_cn", d["pv"]["chinese"])
    print("pv_sides", d["pv"]["sides"])

    grid = mirror_grid(a.grid_str) if a.view_side == "black" else a.grid_str
    board = Board.from_grid(grid, RED)
    board.turn = RED if a.view_side == "red" else BLACK
    print("fen", board.to_fen())

    red_rooks = []
    for sq, p in enumerate(board.cells):
        if p and (p & 7) == CHARIOT and (p >> 3) == RED:
            r, c = divmod(sq, COLS)
            file_num = 9 - c
            red_rooks.append((sq, file_num, r, c))
            print(
                f"red rook {sq_to_iccs(sq)} row={r} col={c} "
                f"file={file_num} 车{NUM[file_num]}"
            )

    rook9 = [sq for sq, f, _, _ in red_rooks if f == 9]
    print("车九 squares", [sq_to_iccs(s) for s in rook9])

    b_black = board.clone()
    b_black.turn = BLACK
    for sq, f, _, _ in red_rooks:
        takes = [m for m in generate_legal(b_black) if m[1] == sq]
        print(
            f"before: 车{NUM[f]} {sq_to_iccs(sq)} attacked={is_attacked(board, sq, BLACK)} "
            f"black_can_take={[move_to_iccs(m)+':'+chinese_notation(b_black, m) for m in takes]}"
        )

    bm = iccs_to_move(best["iccs"])
    print(
        "best from-to", move_to_iccs(bm),
        "moves_rook9", bm[0] in rook9,
        "piece", piece_name(board.cells[bm[0]]),
    )

    after = board.clone()
    after.apply(bm)
    after_black = after.clone()
    after_black.turn = BLACK

    # 走后红车位置
    for sq, p in enumerate(after.cells):
        if p and (p & 7) == CHARIOT and (p >> 3) == RED:
            r, c = divmod(sq, COLS)
            f = 9 - c
            takes = [m for m in generate_legal(after_black) if m[1] == sq]
            print(
                f"after: 车{NUM[f]} {sq_to_iccs(sq)} attacked={is_attacked(after, sq, BLACK)} "
                f"black_can_take={[move_to_iccs(m)+':'+chinese_notation(after_black, m) for m in takes]}"
            )

    # 若原车九仍在且可被白吃，则属弃车九
    for sq in rook9:
        if bm[0] == sq:
            print("结论: 最佳着走动了车九，不是原地弃置")
            news = bm[1]
            takes = [m for m in generate_legal(after_black) if m[1] == news]
            if takes and not is_attacked(after, news, RED):
                print("  但落点无根，可能被白吃:", [chinese_notation(after_black, m) for m in takes])
            elif takes:
                print("  落点被攻但有根/需看SEE:", [chinese_notation(after_black, m) for m in takes])
            return
        if after.cells[sq] and (after.cells[sq] & 7) == CHARIOT:
            takes = [m for m in generate_legal(after_black) if m[1] == sq]
            if takes:
                # 无根则弃
                defended = is_attacked(after, sq, RED)
                print(
                    f"结论: 车九仍在 {sq_to_iccs(sq)}，走后可被吃 "
                    f"defended={defended} takes={[chinese_notation(after_black, m) for m in takes]}"
                )
                if not defended:
                    print(">>> 存在弃车九（无根被捉且未处理）")
                else:
                    print(">>> 车九被攻但有根，未必算弃")
            else:
                print("结论: 车九仍在且走后黑不能吃，未弃车九")
            return
    print("结论: 车九已不在原位（被吃或识别异常）")


if __name__ == "__main__":
    main()
