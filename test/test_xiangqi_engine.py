"""中国象棋决策引擎的规则与接口测试。

运行：python -m unittest test.test_xiangqi_engine -v
（从仓库根目录执行）
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import decide_position
from engine.board import Board
from engine.book import (
    book_entries,
    book_lines,
    exceeds_blunder_margin,
    iccs_to_move,
    lookup_book,
)
from engine.constants import BLACK, CHARIOT, HORSE, PIECE_VALUE, RED, START_FEN
from engine.decide import endgame_search_budget, parse_side, strength_budget
from engine.evaluate import evaluate_handcrafted, see_value
from engine.movegen import game_status, generate_legal, generate_legal_moves, in_check, perft
from engine.notation import chinese_notation, move_to_iccs
from engine.search import MATE, PERP_CHECK, cycle_score, move_repeats, search
from engine.verdict import build_verdict, score_for_our_side

MATE_IN_ONE_FEN = "3ak4/8R/5a3/3N5/9/9/9/9/9/3K5 w - - 0 1"
STALEMATE_FEN = "4k4/3N5/2N6/3N5/9/9/9/9/9/3K5 b - - 0 1"


def sq(row, col):
    return row * 9 + col


class TestBoardAndRules(unittest.TestCase):
    def test_fen_roundtrip(self):
        board = Board.from_fen(START_FEN)
        self.assertEqual(board.to_fen(), START_FEN)

    def test_perft_start_position(self):
        board = Board.from_fen(START_FEN)
        self.assertEqual(perft(board, 1), 44)
        self.assertEqual(perft(board, 2), 1920)
        self.assertEqual(perft(board, 3), 79666)

    def test_horse_leg_blocked(self):
        board = Board.from_fen("4k4/9/9/9/4P4/4N4/9/9/9/4K4 w - - 0 1")
        targets = {m[1] for m in generate_legal_moves(board) if m[0] == sq(5, 4)}
        self.assertNotIn(sq(3, 3), targets)
        self.assertNotIn(sq(3, 5), targets)
        self.assertIn(sq(7, 3), targets)

    def test_elephant_eye_and_river(self):
        board = Board.from_fen("4k4/9/9/9/9/2B6/9/9/9/3K5 w - - 0 1")
        targets = {m[1] for m in generate_legal_moves(board) if m[0] == sq(5, 2)}
        # 过河的两个点都不允许
        self.assertNotIn(sq(3, 0), targets)
        self.assertNotIn(sq(3, 4), targets)
        self.assertIn(sq(7, 0), targets)

        board2 = Board.from_fen("4k4/9/9/9/9/9/9/9/3P5/2BK5 w - - 0 1")
        targets2 = {m[1] for m in generate_legal_moves(board2) if m[0] == sq(9, 2)}
        self.assertNotIn(sq(7, 4), targets2)  # 象眼 (8,3) 被塞
        self.assertIn(sq(7, 0), targets2)

    def test_cannon_screen(self):
        board = Board.from_fen("4k4/9/9/9/4r4/9/4p4/9/4C4/4K4 w - - 0 1")
        moves = {m[1] for m in generate_legal_moves(board) if m[0] == sq(8, 4)}
        self.assertIn(sq(4, 4), moves)      # 隔着卒吃车
        self.assertNotIn(sq(6, 4), moves)   # 不能直接吃炮架
        self.assertNotIn(sq(5, 4), moves)   # 不能越过炮架走子

    def test_flying_general_pins_rook(self):
        board = Board.from_fen("4k4/9/9/9/9/4R4/9/9/9/4K4 w - - 0 1")
        moves = [m for m in generate_legal_moves(board) if m[0] == sq(5, 4)]
        # 车被“将帅照面”钉住，只能沿中线走
        self.assertTrue(moves)
        for frm, to in moves:
            self.assertEqual(to % 9, 4)
        self.assertIn((sq(5, 4), sq(4, 4)), moves)

    def test_cannon_screen_created_by_own_move(self):
        # 黑将 e10 与红炮 e7 之间本无子；黑车若走到 e9，正好成为红炮的炮架，
        # 等于“走出”一个将军，因此这步棋不合法（perft(4) 曾因此多算 250 个节点）。
        board = Board.from_fen(
            "1nbakabnr/r8/1c5c1/p1p1C1p1p/9/9/P1P1P1P1P/7C1/9/RNBAKABNR b - - 0 1")
        targets = {m[1] for m in generate_legal_moves(board) if m[0] == sq(1, 0)}
        self.assertNotIn(sq(1, 4), targets)
        self.assertIn(sq(1, 3), targets)

    def test_stalemate_detected(self):
        board = Board.from_fen(STALEMATE_FEN)
        status, moves = game_status(board)
        self.assertEqual(status, "stalemate")
        self.assertEqual(moves, [])

    def test_checkmate_detected(self):
        board = Board.from_fen(MATE_IN_ONE_FEN)
        # 红先，黑方此时未被将死
        self.assertEqual(game_status(board)[0], "playing")
        board.apply((sq(1, 8), sq(0, 8)))
        self.assertEqual(game_status(board)[0], "checkmate")


class TestNotation(unittest.TestCase):
    def test_red_cannon_notation(self):
        board = Board.from_fen(START_FEN)
        self.assertEqual(chinese_notation(board, (sq(7, 7), sq(7, 4))), "炮二平五")
        self.assertEqual(chinese_notation(board, (sq(7, 1), sq(7, 4))), "炮八平五")

    def test_black_horse_notation(self):
        board = Board.from_fen(START_FEN)
        board.turn = BLACK
        # 黑方 8 路马进 7 路：列 7 -> 列 6，行 0 -> 行 2
        self.assertEqual(chinese_notation(board, (sq(0, 7), sq(2, 6))), "马8进7")

    def test_pawn_sideways_after_river(self):
        board = Board.from_fen("4k4/9/9/9/3P5/9/9/9/9/3K5 w - - 0 1")
        # 红兵已过河，横走用“平”；列 3 是红六路，列 4 是红五路
        self.assertEqual(chinese_notation(board, (sq(4, 3), sq(4, 4))), "兵六平五")


class TestDecisionAPI(unittest.TestCase):
    def test_opening_book_start(self):
        result = decide_position(fen=START_FEN, time_limit=0.1, max_depth=1)
        best = result["best_move"]
        self.assertTrue(result["search"]["book"])
        self.assertEqual(best["iccs"], "h3e3")
        self.assertEqual(best["chinese"], "炮二平五")
        self.assertIn("book", best["tags"])

    def test_grid_bottom_side_moves_first(self):
        board = Board.from_fen(START_FEN)
        # 黑方在下：第一步固定为我方（黑）先走 + 开局库（镜像中炮）
        flipped = "\n".join("".join(reversed(line))
                            for line in reversed(board.to_grid().splitlines()))
        result = decide_position(grid=flipped, side=None, view_side="black",
                                 time_limit=0.1, max_depth=1)
        self.assertEqual(result["input"]["side_to_move"], "black")
        self.assertEqual(result["input"]["our_side"], "black")
        self.assertEqual(result["input"]["view_side"], "black")
        self.assertTrue(result["search"]["book"])
        self.assertEqual(result["best_move"]["iccs"], "h8e8")
        self.assertEqual(result["best_move"]["color"], "black")
        # PV 第一步必须是我方
        self.assertEqual(result["pv"]["sides"][0], "black")

    def test_mate_in_one(self):
        result = decide_position(fen=MATE_IN_ONE_FEN, time_limit=1.5)
        best = result["best_move"]
        self.assertIsNotNone(best)
        self.assertTrue(best["is_mate"])
        self.assertEqual(best["mate_in"], 1)
        self.assertEqual(best["iccs"], "i9i10")
        self.assertEqual(best["chinese"], "车一进一")
        self.assertEqual(best["from"], {"col": 8, "row": 1})
        self.assertEqual(best["to"], {"col": 8, "row": 0})
        self.assertIn("绝杀", best["reason"])

    def test_view_side_mirror(self):
        result = decide_position(fen=MATE_IN_ONE_FEN, time_limit=1.5, view_side="black")
        best = result["best_move"]
        # 黑方在下时坐标整体镜像：col -> 8-col, row -> 9-row
        self.assertEqual(best["from"], {"col": 0, "row": 8})
        self.assertEqual(best["to"], {"col": 0, "row": 9})
        # ICCS 仍以红方为基准
        self.assertEqual(best["iccs"], "i9i10")

    def test_output_is_json_serializable(self):
        result = decide_position(fen=START_FEN, time_limit=1.0, max_depth=2)
        text = json.dumps(result, ensure_ascii=False)
        self.assertIn("coordinate_contract", text)
        self.assertEqual(result["input"]["legal_move_count"], 44)
        self.assertIn("alternatives", result)
        self.assertGreaterEqual(len(result["alternatives"]), 1)

    def test_checkmate_position_has_no_move(self):
        result = decide_position(fen=MATE_IN_ONE_FEN, time_limit=1.0)
        board = Board.from_fen(MATE_IN_ONE_FEN)
        board.apply((sq(1, 8), sq(0, 8)))
        result2 = decide_position(fen=board.to_fen(), time_limit=1.0)
        self.assertEqual(result2["status"], "checkmate")
        self.assertIsNone(result2["best_move"])

    def test_parse_side(self):
        self.assertEqual(parse_side("red"), RED)
        self.assertEqual(parse_side("黑"), BLACK)
        self.assertEqual(parse_side("b"), BLACK)
        with self.assertRaises(ValueError):
            parse_side("green")

    def test_endgame_budget_keeps_slider_depth(self):
        """搜索深度与棋力档一致，残局只放宽时间，不把更长的预算压短。"""
        d, t = endgame_search_budget(12, max_depth=8, time_limit=10.0)
        self.assertEqual(d, 8)
        self.assertEqual(t, 80.0)  # 10 * 2^3
        d2, t2 = endgame_search_budget(12, max_depth=12, time_limit=10.0)
        self.assertEqual(d2, 12)
        self.assertEqual(t2, 80.0)
        d3, t3 = endgame_search_budget(18, max_depth=8, time_limit=10.0)
        self.assertEqual(d3, 8)
        self.assertEqual(t3, 20.0)  # 10 * 2^1
        d4, t4 = endgame_search_budget(24, max_depth=8, time_limit=10.0)
        self.assertEqual(d4, 8)
        self.assertEqual(t4, 10.0)
        # 棋力 9 已经是 90s，残局 ×8 不再压到更低，也不再放大超过自身
        d5, t5 = endgame_search_budget(12, max_depth=9, time_limit=90.0)
        self.assertEqual(d5, 9)
        self.assertEqual(t5, 90.0)
        d6, t6 = endgame_search_budget(18, max_depth=10, time_limit=120.0)
        self.assertEqual(d6, 10)
        self.assertEqual(t6, 120.0)

    def test_strength_budget_raises_depth_and_time(self):
        """同一档位对弈和监听共用；往右拉，深度和时间都增加。"""
        prev = 0.0
        for level in range(2, 13):
            depth, seconds = strength_budget(level)
            self.assertEqual(depth, level)
            self.assertGreater(seconds, prev)
            prev = seconds
        self.assertEqual(strength_budget(1), (2, 1.0))
        self.assertEqual(strength_budget(99), (12, 180.0))
        self.assertEqual(strength_budget(9), (9, 90.0))

    def test_grid_input_and_view_mirror(self):
        board = Board.from_fen(MATE_IN_ONE_FEN)
        base = decide_position(fen=MATE_IN_ONE_FEN, time_limit=1.0)
        # 红方在下：界面网格就是内部网格
        same = decide_position(grid=board.to_grid(), side="red", view_side="red",
                               time_limit=1.0)
        self.assertEqual(same["input"]["fen"], base["input"]["fen"])
        self.assertEqual(same["best_move"]["iccs"], base["best_move"]["iccs"])
        # 黑方在下：界面网格 = 内部网格旋转 180°，引擎应还原成同一局面
        flipped = "\n".join("".join(reversed(line))
                            for line in reversed(board.to_grid().splitlines()))
        mirrored = decide_position(grid=flipped, side="red", view_side="black",
                                   time_limit=1.0)
        self.assertEqual(mirrored["input"]["fen"], base["input"]["fen"])
        self.assertEqual(mirrored["best_move"]["from"], {"col": 0, "row": 8})
        self.assertEqual(mirrored["best_move"]["iccs"], base["best_move"]["iccs"])


class TestOpeningBook(unittest.TestCase):
    def test_blunder_margin_is_one_horse(self):
        """差过 400 厘兵才丢；正好差一马仍保留。"""
        self.assertFalse(exceeds_blunder_margin(400, 0))
        self.assertTrue(exceeds_blunder_margin(401, 0))
        self.assertFalse(exceeds_blunder_margin(80, 80))
        self.assertTrue(exceeds_blunder_margin(1000, 500))

    def test_stored_lines_stay_in_book(self):
        """每条装入的谱，沿途每一步都在库里，且着法合法。"""
        lines = book_lines()
        self.assertTrue(lines)
        for name, seq, _weight in lines:
            board = Board.from_fen(START_FEN)
            for ply, iccs in enumerate(seq):
                entries = book_entries(board)
                self.assertTrue(entries, f"{name} ply={ply} 应在开局库")
                entry_iccs = {e[2] for e in entries}
                self.assertIn(iccs, entry_iccs, f"{name} ply={ply}")
                self.assertIn(iccs_to_move(iccs), generate_legal(board))
                board.apply(iccs_to_move(iccs))

    def test_lookup_is_what_decide_plays(self):
        """库命中时决定的第 1 手就是 lookup，并沿这条谱走若干步。"""
        board = Board.from_fen(START_FEN)
        played = 0
        for _ply in range(8):
            hit = lookup_book(board)
            if hit is None:
                break
            result = decide_position(fen=board.to_fen(), time_limit=0.05,
                                     max_depth=1, fill_pv=False)
            self.assertTrue(result["search"]["book"])
            self.assertEqual(result["best_move"]["iccs"], hit[2])
            board.apply(hit[0])
            played += 1
        self.assertGreater(played, 0)

    def test_black_start_mirrors_red_book_move(self):
        """黑先起手是红先库着的上下镜像。"""
        red = lookup_book(Board.from_fen(START_FEN))
        black_board = Board.from_fen(START_FEN)
        black_board.turn = BLACK
        black = lookup_book(black_board)
        self.assertIsNotNone(red)
        self.assertIsNotNone(black)
        frm, to = red[0]
        self.assertEqual(black[0], ((9 - frm // 9) * 9 + frm % 9, (9 - to // 9) * 9 + to % 9))

    def test_deviation_leaves_book(self):
        """故意偏一手后应脱谱。"""
        board = Board.from_fen(START_FEN)
        board.apply(iccs_to_move("h3e3"))  # 炮二平五
        board.apply(iccs_to_move("a10a9"))  # 偏着：车1进1（非主变）
        self.assertIsNone(lookup_book(board))
        result = decide_position(fen=board.to_fen(), time_limit=0.2,
                                 max_depth=2, fill_pv=False)
        self.assertFalse(result["search"]["book"])

    def test_start_alternatives_include_left_cannon(self):
        board = Board.from_fen(START_FEN)
        result = decide_position(fen=board.to_fen(), time_limit=0.05,
                                 max_depth=1, top_n=3, fill_pv=False)
        self.assertTrue(result["search"]["book"])
        self.assertEqual(result["best_move"]["iccs"], "h3e3")
        alt_iccs = {a["iccs"] for a in result["alternatives"]}
        self.assertIn("b3e3", alt_iccs)


class TestVerdict(unittest.TestCase):
    def test_score_flips_to_our_side(self):
        # 红行棋 +50 → 黑为我方时应为 -50
        self.assertEqual(score_for_our_side(50, RED, RED), 50)
        self.assertEqual(score_for_our_side(50, RED, BLACK), -50)

    def test_band_and_summary_our_perspective(self):
        board = Board.from_fen(START_FEN)
        best = {"chinese": "炮二平五", "reason": "", "tags": ["quiet"]}
        v = build_verdict(board, best, score_cp=80, side_to_move=RED,
                          our_side=RED, from_book=False)
        self.assertEqual(v["band"], "略优")
        self.assertIn("我方 +0.80", v["summary"])
        self.assertIn("开局", v["summary"])
        self.assertTrue(v["advice"].startswith("先炮二平五") or "炮二平五" in v["advice"])

    def test_black_bottom_our_advantage_wording(self):
        board = Board.from_fen(START_FEN)
        board.turn = BLACK
        best = {"chinese": "炮8平5", "reason": "", "tags": ["book"]}
        # 行棋方黑，分数 +60（黑优）→ 我方黑仍为略优
        v = build_verdict(board, best, score_cp=60, side_to_move=BLACK,
                          our_side=BLACK, from_book=True)
        self.assertIn("我方 +0.60", v["summary"])
        self.assertIn("开局库", v["advice"])

    def test_mate_summary_not_vague_advantage(self):
        board = Board.from_fen(MATE_IN_ONE_FEN)
        best = {"chinese": "车一进一", "reason": "直接绝杀", "tags": ["mate"],
                "is_mate": True}
        v = build_verdict(board, best, score_cp=MATE - 1, side_to_move=RED,
                          our_side=RED, from_book=False)
        self.assertEqual(v["band"], "绝杀")
        self.assertIn("绝杀", v["summary"])
        self.assertNotIn("优势", v["summary"])

    def test_decide_includes_verdict(self):
        result = decide_position(fen=START_FEN, time_limit=0.1, max_depth=1)
        self.assertIn("verdict", result)
        self.assertIn("lines", result["verdict"])
        self.assertTrue(result["verdict"]["lines"][0].startswith("评价 "))
        self.assertTrue(result["search"]["book"])
        self.assertIn("开局库", result["verdict"]["advice"])


class TestOpeningAntiPawnGrab(unittest.TestCase):
    def test_early_cannon_raid_eval_not_rewarded(self):
        """开局炮打中兵后的静态分不应明显高于出车发展。"""
        from engine.book import iccs_to_move
        base = Board.from_fen(START_FEN)
        for iccs in ("h3e3", "h10g8", "h1g3", "b10c8"):
            base.apply(iccs_to_move(iccs))
        self.assertTrue(base.is_opening())

        develop = base.clone()
        develop.apply(iccs_to_move("i1h1"))  # 车一平二
        raid = base.clone()
        raid.apply(iccs_to_move("e3e7"))  # 炮五进四打中卒

        # 贪打兵不应凭子力压过出车
        self.assertLessEqual(evaluate_handcrafted(raid) - evaluate_handcrafted(develop), 20)

    def test_opening_pawn_capture_below_full_value(self):
        """开局吃未过河卒，静态收益应低于满子力 100。"""
        board = Board.from_fen(START_FEN)
        board.cells[6 * 9] = 0  # 让出边兵，边车可直吃对方边卒
        board.piece_count -= 1
        from engine.evaluate import compute_base_score
        board.base_score = compute_base_score(board.cells)
        self.assertTrue(board.is_opening())
        before = evaluate_handcrafted(board)
        taken = board.clone()
        taken.apply((9 * 9, 3 * 9))
        self.assertLess(evaluate_handcrafted(taken) - before, 80)

    def test_endgame_pawn_capture_also_reduced(self):
        """残局吃未过河兵也不按满值 100 计。"""
        cells = [0] * 90
        cells[4] = (BLACK << 3) | 1
        cells[85] = 1
        cells[3 * 9] = (BLACK << 3) | 7
        cells[9 * 9] = 5
        board = Board(cells, RED)
        self.assertFalse(board.is_opening())
        before = evaluate_handcrafted(board)
        taken = board.clone()
        taken.apply((9 * 9, 3 * 9))
        self.assertLess(evaluate_handcrafted(taken) - before, 80)

    def test_rook_lateral_develop_beats_sitting(self):
        """车一平二虽仍在底线，也应比窝在原位更好。"""
        from engine.book import iccs_to_move
        base = Board.from_fen(START_FEN)
        for iccs in ("h3e3", "h10g8", "h1g3", "b10c8"):
            base.apply(iccs_to_move(iccs))
        sit = evaluate_handcrafted(base)
        moved = base.clone()
        moved.apply(iccs_to_move("i1h1"))
        self.assertGreater(evaluate_handcrafted(moved), sit + 10)

    def test_search_prefers_develop_over_cannon_pawn_grab(self):
        """开局搜索（绕过书）不应首选炮打中卒。"""
        from engine.book import iccs_to_move
        board = Board.from_fen(START_FEN)
        for iccs in ("h3e3", "h10g8", "h1g3", "b10c8"):
            board.apply(iccs_to_move(iccs))
        outcome = search(board, time_limit=1.5, max_depth=5, top_n=0, fill_pv=False)
        self.assertIsNotNone(outcome.best_move)
        self.assertNotEqual(move_to_iccs(outcome.best_move), "e3e7")


class TestSeeAndDeep(unittest.TestCase):
    def test_see_rook_takes_defended_horse_is_negative(self):
        """车吃被马护的马：SEE 应为 马价值−车价值。"""
        # e8 马由 g7 马保护；车在 e2 可吃
        fen = "4k4/9/4n4/6n2/9/9/9/9/4R4/4K4 w - - 0 1"
        board = Board.from_fen(fen)
        move = None
        for mv in generate_legal(board):
            if ((board.cells[mv[0]] & 7) == CHARIOT
                    and board.cells[mv[1]]
                    and (board.cells[mv[1]] & 7) == HORSE):
                move = mv
                break
        self.assertIsNotNone(move)
        self.assertEqual(
            see_value(board, move),
            PIECE_VALUE[HORSE] - PIECE_VALUE[CHARIOT],
        )

    def test_see_rook_takes_undefended_horse_is_gain(self):
        """车吃无根马：SEE 应为整只马价值。"""
        fen = "4k4/9/4n4/9/9/9/9/9/4R4/4K4 w - - 0 1"
        board = Board.from_fen(fen)
        move = None
        for mv in generate_legal(board):
            if ((board.cells[mv[0]] & 7) == CHARIOT
                    and board.cells[mv[1]]
                    and (board.cells[mv[1]] & 7) == HORSE):
                move = mv
                break
        self.assertIsNotNone(move)
        self.assertEqual(see_value(board, move), PIECE_VALUE[HORSE])

    def test_endgame_deep_rook_not_heavily_penalized(self):
        """残局双车深入不应比底线双车低约 2×180。"""
        safe = Board.from_fen("4k4/9/5n3/9/9/9/9/9/9/R3K3R w - - 0 1")
        deep = Board.from_fen("4k4/R7R/5n3/9/9/9/9/9/9/4K4 w - - 0 1")
        self.assertFalse(safe.is_opening())
        self.assertFalse(deep.is_opening())
        # 深入仅 PST 差，不应再各扣 180
        self.assertGreater(evaluate_handcrafted(deep), evaluate_handcrafted(safe) - 200)

    def test_avoid_rook_for_defended_horse_when_ahead(self):
        """大优时不应首选车换被保护的马。"""
        fen = "3aka3/9/4n4/6n2/9/9/9/9/4R4/3AKA3 w - - 0 1"
        board = Board.from_fen(fen)
        result = decide_position(fen=board.to_fen(), time_limit=2.0,
                                 max_depth=6, top_n=0, fill_pv=False)
        best = result["best_move"]
        self.assertIsNotNone(best)
        self.assertNotEqual(best.get("captured"), "马")


class TestPvAntiOscillation(unittest.TestCase):
    def test_single_retreat_allowed_cycle_blocked(self):
        """单次原路退回允许；走回已出现局面才禁止。"""
        board = Board.from_fen("3k5/9/9/9/9/9/1R7/9/9/4K4 w - - 0 1")
        rook_from = sq(6, 1)
        rook_to = sq(5, 1)
        first = (rook_from, rook_to)
        self.assertIn(first, generate_legal(board))
        board.apply(first)
        king_move = (sq(0, 3), sq(1, 3))
        self.assertIn(king_move, generate_legal(board))
        board.apply(king_move)
        back = (rook_to, rook_from)
        # 车退回：尚未重复局面，应允许
        self.assertFalse(move_repeats(board, back))
        board.apply(back)
        king_back = (sq(1, 3), sq(0, 3))
        # 将也退回：回到出发局面，应禁止继续循环
        self.assertTrue(move_repeats(board, king_back))

    def test_pv_reply_answers_best_move(self):
        """主变第 2 手是对方对最优着的应着，第 3 手接着这手走。"""
        fen = "r1bakab1r/9/1cn3n2/p3p1p1p/2p6/9/P1P1P1PcP/1CN1C1N2/8R/R1BAKAB2 b - - 0 1"
        board = Board.from_fen(fen)
        found = search(board, time_limit=3.0, max_depth=4, top_n=0, fill_pv=True)
        self.assertIsNotNone(found.best_move)
        self.assertGreaterEqual(len(found.pv), 2)
        self.assertEqual(tuple(found.pv[0]), tuple(found.best_move))
        reply_board = board.clone()
        reply_board.apply(tuple(found.pv[0]))
        self.assertIn(tuple(found.pv[1]), generate_legal(reply_board))
        fresh = search(reply_board, time_limit=3.0, max_depth=found.depth - 1,
                       top_n=0, fill_pv=False)
        self.assertEqual(tuple(found.pv[1]), tuple(fresh.best_move))
        if len(found.pv) >= 3:
            reply_board.apply(tuple(found.pv[1]))
            self.assertIn(tuple(found.pv[2]), generate_legal(reply_board))

    def test_extract_pv_stops_before_repeat(self):
        """主变可以进退，但不得把已经出现过的局面再写进去。"""
        board = Board.from_fen("3k5/9/9/9/9/9/1R7/9/9/4K4 w - - 0 1")
        found = search(board, time_limit=1.0, max_depth=4, top_n=0, fill_pv=True)
        self.assertIsNotNone(found.best_move)
        self.assertGreaterEqual(len(found.pv), 1)
        replay = board.clone()
        for mv in found.pv:
            replay.apply(tuple(mv))
            self.assertFalse(replay.is_repetition(), f"PV 含重复局面: {found.pv}")


def _push(board, move):
    board.apply(move)
    board.stamp_check(in_check(board, board.turn))


# 车在底线一侧来回将军，对方将只有一格可挪。红方再将军就会走回原局面。
PERP_FEN = "4ka3/9/9/9/9/9/3R5/9/9/5K3 w - - 0 1"
# 截图 images/auto/auto_20261128_221339.png：黑车在三路，退一将军后帅只有一步。
ROOK3_FEN = "2bakab2/8n/9/p3CP2p/2N6/8P/P1P1P4/4K4/2r6/2BA1A1c1 b - - 0 1"


class TestPerpetualCheck(unittest.TestCase):
    def test_cycle_score_penalizes_only_the_checker(self):
        """车将军、将挪、车退回再将军、将退回：长将方大负。有一步不将军则仍是和棋。"""
        board = Board.from_fen(PERP_FEN)
        check = (sq(6, 3), sq(6, 4))
        king_aside = (sq(0, 4), sq(0, 3))
        check_back = (sq(6, 4), sq(6, 3))
        king_back = (sq(0, 3), sq(0, 4))
        self.assertIn(check, generate_legal(board))
        _push(board, check)
        self.assertIn(king_aside, generate_legal(board))
        _push(board, king_aside)
        self.assertIn(check_back, generate_legal(board))
        _push(board, check_back)
        self.assertIn(king_back, generate_legal(board))
        _push(board, king_back)
        self.assertTrue(board.is_repetition())
        score = cycle_score(board, 4)
        self.assertLess(score, -(PERP_CHECK - 1000))
        self.assertGreater(score, -(PERP_CHECK + 1))

        # 一将一闲：我方第二步不算将军，循环改为和棋。
        board.gave_check[2] = False
        self.assertEqual(cycle_score(board, 4), 0)
        # 双方都在步步将军，不变作和。
        for i in range(4):
            board.gave_check[i] = True
        self.assertEqual(cycle_score(board, 4), 0)
        # 圈里夹着空着，不当长将。
        board.null_move[1] = True
        self.assertEqual(cycle_score(board, 4), 0)

    def test_search_does_not_recheck_the_shuttle(self):
        """将已经挪开后，车退回再将军会把局面走回，搜索应改选别的着。"""
        board = Board.from_fen(PERP_FEN)
        _push(board, (sq(6, 3), sq(6, 4)))
        _push(board, (sq(0, 4), sq(0, 3)))
        recheck = (sq(6, 4), sq(6, 3))
        found = search(board, time_limit=2.0, max_depth=4, top_n=0, fill_pv=False)
        self.assertNotEqual(found.best_move, recheck)
        self.assertGreater(found.score, -PERP_CHECK // 2)
        replay = board.clone()
        for mv in found.pv:
            self.assertNotEqual(tuple(mv), recheck)
            replay.apply(tuple(mv))
            self.assertFalse(replay.is_repetition(), f"推演走回长将循环: {found.pv}")

    def test_file3_rook_does_not_recheck_after_prior_search(self):
        """上一手已经将军后，新的搜索不能再把车3送回去继续将军。

        置换表若留下「这步将军值很多分」，下一张图会沿着将帅来回一直将军。
        """
        start = Board.from_fen(ROOK3_FEN)
        search(start, time_limit=8.0, max_depth=9, top_n=0, fill_pv=False)
        board = start.clone()
        check = _named(board, "车3退1")
        board.apply(check)
        king = _named(board, "帅五退一")
        board.apply(king)
        found = search(board, time_limit=8.0, max_depth=9, top_n=0, fill_pv=False)
        name = chinese_notation(board, found.best_move)
        self.assertNotEqual(name, "车3进1", name)


def _named(board, name):
    for mv in generate_legal(board):
        if chinese_notation(board, mv) == name:
            return mv
    raise AssertionError(name)


def _grid(rows, turn=RED):
    return Board.from_grid("\n".join(rows), turn)


class TestShapeDelta(unittest.TestCase):
    def test_hollow_cannon_and_heart_horse(self):
        from engine.evaluate import shape_delta

        # 炮不在对方底线、也不在中路，只计空头炮。
        hollow = _grid([
            ".........",
            ".........",
            "C...k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(hollow), 220)

        both = _grid([
            ".........",
            ".........",
            "C...k...C",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(both), 300)

        heart = _grid([
            "....k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "....N....",
            "...K.....",
        ])
        self.assertEqual(shape_delta(heart), -180)

        black = _grid([
            "....k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K...c.",
            ".........",
        ])
        self.assertEqual(shape_delta(black), -220)

    def test_back_rank_and_central_cannon(self):
        from engine._xiangqi import eval_line
        from engine.evaluate import evaluate, shape_delta

        back = _grid([
            ".C.......",
            "....k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(back), 160)
        self.assertEqual(eval_line(back.cells, RED, []), evaluate(back))

        two_back = _grid([
            ".C.....C.",
            "....k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(two_back), 220)

        center = _grid([
            "...k.....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "....C....",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(center), 120)
        self.assertEqual(eval_line(center.cells, RED, []), evaluate(center))

        two_center = _grid([
            "...k.....",
            ".........",
            ".........",
            "....C....",
            ".........",
            ".........",
            "....C....",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(two_center), 160)

        sunk_center = _grid([
            "....C....",
            "...k.....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(sunk_center), 280)

        hollow_back = _grid([
            "C...k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(hollow_back), 380)

        hollow_center = _grid([
            "....k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "....C....",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(hollow_center), 340)

        black_back = _grid([
            "....k....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
            ".c.......",
        ])
        self.assertEqual(shape_delta(black_back), -160)

    def test_niche_horse_depends_on_leg_and_king(self):
        from engine._xiangqi import eval_line
        from engine.evaluate import evaluate, shape_delta

        hit = _grid([
            "....k....",
            "..N......",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(hit), 200)
        self.assertEqual(eval_line(hit.cells, RED, []), evaluate(hit))

        blocked = _grid([
            "....k....",
            "..Np.....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(blocked), 0)

        aside = _grid([
            "...k.....",
            "..N......",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(aside), 120)

    def test_shape_sum_is_capped(self):
        from engine.evaluate import SHAPE_CAP, shape_delta

        stacked = _grid([
            "C...k....",
            "..N......",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
            "....C....",
            ".........",
            "...K.....",
        ])
        self.assertEqual(shape_delta(stacked), SHAPE_CAP)


class TestExchangePenalty(unittest.TestCase):
    def test_equal_rook_trade_is_penalized_and_a_free_rook_is_not(self):
        from engine._xiangqi import exchange_penalty_native
        from engine.notation import move_to_iccs
        from engine.search import exchange_penalty

        rows = ["........."] * 10
        rows[0] = "r...k...."
        rows[2] = ".n......."
        rows[3] = "R........"
        rows[9] = "...K....."
        # 凑满 24 子，罚分取满 60。马腿 (1,1) 空着，能吃回红车。
        rows[4] = "ppppppp.."
        rows[6] = "PPPPPPPP."
        rows[7] = "PPPP....."
        board = _grid(rows)
        self.assertGreaterEqual(board.piece_count, 24)
        trade = (3 * 9 + 0, 0)
        self.assertIn(trade, generate_legal(board))
        self.assertEqual(exchange_penalty(board, trade), 60)
        self.assertEqual(
            exchange_penalty_native(board.cells, RED, trade[0], trade[1], RED),
            60,
        )
        self.assertEqual(see_value(board, trade), 0)

        free = _grid([
            "....k....",
            ".........",
            ".........",
            ".........",
            "....r....",
            ".........",
            "....R....",
            ".........",
            ".........",
            "......K..",
        ])
        grab = (6 * 9 + 4, 4 * 9 + 4)
        self.assertEqual(exchange_penalty(free, grab), 0)
        found = search(free, time_limit=1.5, max_depth=2, top_n=0, fill_pv=False)
        self.assertEqual(move_to_iccs(found.best_move), move_to_iccs(grab))

        found = search(board, time_limit=2.0, max_depth=3, top_n=0, fill_pv=False)
        self.assertNotEqual(tuple(found.best_move), trade)


if __name__ == "__main__":
    unittest.main(verbosity=2)
