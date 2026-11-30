"""价值网络：文件格式、与手写评估的切换、原生增量累加器。"""

import array
import unittest

from engine.board import Board
from engine.book import iccs_to_move
from engine.constants import BLACK, CHARIOT, PIECE_VALUE, RED, START_FEN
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
        self.assertEqual(evaluate(board), evaluate_handcrafted(board))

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
        self.assertEqual(
            evaluate(board) - threat_delta(board),
            score_from_parts(embed, out_w, bias, board.cells, RED),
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
        mat = material_cp(board.cells)
        score = evaluate(board)
        net = score - threat_delta(board)
        self.assertLess(mat, -400)
        self.assertEqual(net, anchor_net(net, mat))
        self.assertLess(score, 0)
        self.assertGreaterEqual(net, mat)
        self.assertLessEqual(net, mat + NET_POS_CAP)
        from engine._xiangqi import eval_line
        native = eval_line(Board.from_fen(fen).cells, RED, [
            iccs_to_move(iccs) for iccs in ("a1b1", "g9g7", "b1b8")
        ])
        self.assertEqual(native, score)

    def test_hanging_rook_on_cannon_file_costs_a_rook(self):
        """对方能吃且吃不回来的三路车，按一车计入叶子分。"""
        load_file()
        fen = (
            "r1bakabr1/6c2/1cn3n2/p3p1R1p/2p3p2/9/"
            "P1P1P1P1P/C1N1C1N2/9/R1BAKAB2 w - - 0 1"
        )
        board = Board.from_fen(fen)
        board.apply(iccs_to_move("a1b1"))
        self.assertEqual(threat_delta(board), -PIECE_VALUE[CHARIOT])
        self.assertLess(evaluate(board), -800)
        from engine._xiangqi import eval_line
        native = eval_line(Board.from_fen(fen).cells, RED, [iccs_to_move("a1b1")])
        self.assertEqual(native, evaluate(board))


if __name__ == "__main__":
    unittest.main()
