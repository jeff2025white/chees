"""价值网络：文件格式、与手写评估的切换、原生增量累加器。"""

import array
import unittest

from engine.board import Board
from engine.book import iccs_to_move
from engine.constants import BLACK, CHARIOT, HORSE, PIECE_VALUE, RED, START_FEN
from engine.evaluate import evaluate, evaluate_handcrafted, threat_delta
from engine.value_net import (
    HIDDEN,
    NET_POS_CAP,
    N_FEAT,
    SIDE_FEAT,
    anchor_net,
    feature_index,
    install,
    load_file,
    material_cp,
    pack_weights,
    raw_net_cp,
    score_from_parts,
    score_position,
    unpack_weights,
)


def _toy_weights(scale=0.05):
    embed = array.array("f", [0.0] * (N_FEAT * HIDDEN))
    out_w = array.array("f", [0.0] * HIDDEN)
    for feat in range(N_FEAT):
        for h in range(4):
            embed[feat * HIDDEN + h] = ((feat * 3 + h * 5) % 7 - 3) * scale
    for h in range(HIDDEN):
        out_w[h] = ((h % 5) - 2) * 0.4
    return embed, out_w, 1.5


class TestValueNet(unittest.TestCase):
    def tearDown(self):
        load_file()

    def test_feature_index_covers_both_colors(self):
        self.assertEqual(feature_index(1, 0), 0)
        self.assertEqual(feature_index(7, 89), 6 * 90 + 89)
        self.assertEqual(feature_index(9, 4), 7 * 90 + 4)
        self.assertEqual(feature_index(15, 10), 13 * 90 + 10)
        self.assertEqual(SIDE_FEAT, 14 * 90)
        # 红方底线角上的车，黑方看成对方的车，翻到自己的底线角
        self.assertEqual(feature_index(5, 81, viewer_black=True), 11 * 90)

    def test_roundtrip_bytes(self):
        embed, out_w, bias = _toy_weights()
        embed2, out2, bias2 = unpack_weights(pack_weights(embed, out_w, bias))
        self.assertEqual(list(embed2), list(embed))
        self.assertEqual(list(out2), list(out_w))
        self.assertAlmostEqual(bias2, bias)

    def test_inactive_uses_handcrafted(self):
        install(None)
        board = Board.from_fen(START_FEN)
        from engine.evaluate import shape_delta
        self.assertEqual(evaluate(board), evaluate_handcrafted(board) + shape_delta(board))

    def test_symmetric_start_is_zero_without_tempo(self):
        embed, out_w, _bias = _toy_weights()
        base = SIDE_FEAT * HIDDEN
        for h in range(HIDDEN):
            embed[base + h] = 0.0
        install(embed, out_w, 0.0)
        board = Board.from_fen(START_FEN)
        self.assertEqual(evaluate(board), 0)

    def test_python_score_matches_parts(self):
        embed, out_w, bias = _toy_weights()
        install(embed, out_w, bias)
        board = Board.from_fen(START_FEN)
        from engine.evaluate import shape_delta
        self.assertEqual(
            evaluate(board),
            score_from_parts(embed, out_w, bias, board.cells, RED) + shape_delta(board),
        )
        board.apply(iccs_to_move("h3e3"))
        self.assertEqual(
            score_position(board.cells, board.turn),
            score_from_parts(embed, out_w, bias, board.cells, BLACK),
        )

    def test_native_accumulator_matches_refresh(self):
        from engine._xiangqi import eval_line

        embed, out_w, bias = _toy_weights()
        install(embed, out_w, bias)
        start = Board.from_fen(START_FEN)
        board = start.clone()
        moves = []
        for iccs in ("h3e3", "h10g8", "h1g3", "b10c8", "e3e7"):
            move = iccs_to_move(iccs)
            moves.append(move)
            board.apply(move)
            native = eval_line(start.cells, RED, moves)
            self.assertEqual(native, evaluate(board), iccs)
        moves.append((-1, -1))
        board.apply_null()
        native = eval_line(start.cells, RED, moves)
        self.assertEqual(native, evaluate(board))

    def test_cap_recommendation_rules(self):
        from tools.measure_value_cap import recommend

        self.assertEqual(recommend(0.01, 0, 0.0, 0.0), "close-rare")
        self.assertEqual(recommend(0.20, 50, 0.9, 0.4), "close-sample")
        self.assertEqual(recommend(0.20, 400, 0.51, 0.50), "close-no-signal")
        self.assertEqual(recommend(0.20, 400, 0.60, 0.50), "relabel")

    def test_raw_net_clamps_to_score(self):
        """夹紧前的网络分经过 anchor 之后等于搜索用的叶子分。"""
        load_file()
        board = Board.from_fen(START_FEN)
        raw = raw_net_cp(board.cells, board.turn)
        mat = material_cp(board.cells)
        self.assertEqual(score_position(board.cells, board.turn), anchor_net(raw, mat))
        self.assertLessEqual(abs(score_position(board.cells, board.turn) - mat), NET_POS_CAP)

    def test_lost_rook_for_cannon_stays_negative(self):
        """丢车换炮不能被网络评成红方优势。车九平八留下的三路车即此局面。"""
        load_file()
        fen = (
            "r1bakabr1/6c2/1cn3n2/p3p1R1p/2p3p2/9/"
            "P1P1P1P1P/C1N1C1N2/9/R1BAKAB2 w - - 0 1"
        )
        board = Board.from_fen(fen)
        for iccs in ("a1b1", "g9g7", "b1b8"):
            board.apply(iccs_to_move(iccs))
        from engine.evaluate import shape_delta
        mat = material_cp(board.cells)
        raw = raw_net_cp(board.cells, board.turn)
        shape = shape_delta(board)
        score = evaluate(board)
        self.assertLess(mat, -400)
        self.assertEqual(score, anchor_net(raw + shape, mat))
        self.assertLess(score, 0)
        self.assertGreaterEqual(score, mat - NET_POS_CAP)
        self.assertLessEqual(score, mat + NET_POS_CAP)
        from engine._xiangqi import eval_line
        native = eval_line(Board.from_fen(fen).cells, RED, [
            iccs_to_move(iccs) for iccs in ("a1b1", "g9g7", "b1b8")
        ])
        self.assertEqual(native, score)

    def test_saturated_net_does_not_keep_a_shape_bonus(self):
        """网络已经比子力高出一截时，中线炮不能再把丢车换炮抬回 0 附近。"""
        load_file()
        fen = (
            "3rkab2/1c2aRcr1/2n1b1n2/p1N1p3p/9/"
            "2P6/P3P3P/1C2C1N2/9/R1BAKAB2 w - - 0 1"
        )
        board = Board.from_fen(fen)
        for iccs in ("f9g9", "b9g9"):
            board.apply(iccs_to_move(iccs))
        from engine.evaluate import shape_delta
        mat = material_cp(board.cells)
        raw = raw_net_cp(board.cells, board.turn)
        shape = shape_delta(board)
        score = evaluate(board)
        self.assertGreater(shape, 0)
        self.assertGreater(raw - mat, NET_POS_CAP)
        self.assertEqual(score, mat + NET_POS_CAP)
        self.assertLess(score, -100)

    def test_hanging_piece_is_quiet_until_search(self):
        """静态分不含无根子。吃完还有回击的车不计整车；没人看的马仍会被吃掉。"""
        from engine.notation import move_to_iccs
        from engine.search import search

        load_file()
        fen = (
            "r1bakabr1/6c2/1cn3n2/p3p1R1p/2p3p2/9/"
            "P1P1P1P1P/C1N1C1N2/9/R1BAKAB2 w - - 0 1"
        )
        board = Board.from_fen(fen)
        board.apply(iccs_to_move("a1b1"))
        self.assertEqual(threat_delta(board), -PIECE_VALUE[CHARIOT])
        self.assertGreater(evaluate(board), -800)
        from engine._xiangqi import eval_line
        native = eval_line(Board.from_fen(fen).cells, RED, [iccs_to_move("a1b1")])
        self.assertEqual(native, evaluate(board))
        countered = search(board, time_limit=2.0, max_depth=3, top_n=0, fill_pv=False)
        self.assertLess(countered.score, 800)

        clean = Board.from_fen("3k5/r8/9/9/9/N8/9/9/9/4K4 b - - 0 1")
        self.assertEqual(threat_delta(clean), -PIECE_VALUE[HORSE])
        self.assertGreater(evaluate(clean), -1000)
        taken = search(clean, time_limit=1.0, max_depth=2, top_n=0, fill_pv=False)
        self.assertEqual(move_to_iccs(taken.best_move), "a9a5")
        self.assertGreater(taken.score, 800)


if __name__ == "__main__":
    unittest.main()
