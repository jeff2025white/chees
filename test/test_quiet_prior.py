"""安静着法先验：棋谱行号、加分上限、不压过吃子。"""

import os
import tempfile
import unittest

from engine.board import Board
from engine.evaluate import see_value
from engine.book import iccs_to_move
from engine.constants import START_FEN
from engine.iccs_record import cglemon_token_to_iccs, parse_cglemon_games
from engine.movegen import generate_legal
from engine.quiet_prior import (
    MAX_BONUS,
    PRIOR_SLOTS,
    bonus_at,
    install_table,
    pack_scores,
    table,
    scores_from_counts,
    unpack_scores,
)
from engine._xiangqi import order_legal
from tools.train_quiet_prior import iter_ocgdb_mainline

SAMPLE = """
[Game "Chinese Chess"]
[FEN "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"]
[Format "ICCS"]
1. C3-C4 C9-E7
2. B2-D2 G6-G5
3. B0-C2 B9-C7
4. A0-B0 A9-B9
1-0
"""


class TestCglemonIccs(unittest.TestCase):
    def test_rank_zero_is_red_back_rank(self):
        self.assertEqual(cglemon_token_to_iccs("B0-C2"), "b1c3")
        self.assertEqual(iccs_to_move("h3-e3"), iccs_to_move("h3e3"))

    def test_sample_game_is_legal(self):
        games = parse_cglemon_games(SAMPLE)
        self.assertEqual(len(games), 1)
        fen, moves = games[0]
        board = Board.from_fen(fen)
        self.assertGreaterEqual(len(moves), 8)
        for iccs in moves:
            move = iccs_to_move(iccs)
            self.assertIn(move, generate_legal(board), iccs)
            board.apply(move)


class TestQuietPrior(unittest.TestCase):
    def setUp(self):
        self._saved = list(table())
        install_table([0] * PRIOR_SLOTS)

    def tearDown(self):
        install_table(self._saved)

    def test_log_score_caps_at_max(self):
        counts = [0] * PRIOR_SLOTS
        counts[0] = 1
        counts[1] = 100000
        scores = scores_from_counts(counts)
        self.assertEqual(scores[1], MAX_BONUS)
        self.assertGreater(scores[0], 0)
        self.assertLess(scores[0], scores[1])
        self.assertEqual(unpack_scores(pack_scores(scores)), scores)

    def test_prior_reorders_quiet_moves_only(self):
        board = Board.from_fen(START_FEN)
        before = [tuple(mv) for mv in order_legal(board.cells, board.turn)]
        quiet = next(mv for mv in before if not board.cells[mv[1]])
        scores = [0] * PRIOR_SLOTS
        scores[quiet[0] * 90 + quiet[1]] = MAX_BONUS
        install_table(scores)
        after = [tuple(mv) for mv in order_legal(board.cells, board.turn)]
        quiets = [mv for mv in after if not board.cells[mv[1]]]
        self.assertEqual(quiets[0], quiet)
        self.assertEqual(bonus_at(*quiet), MAX_BONUS)
        first_quiet = next(i for i, mv in enumerate(after) if not board.cells[mv[1]])
        self.assertTrue(all(board.cells[mv[1]] for mv in after[:first_quiet]))
        for i, mv in enumerate(after):
            if board.cells[mv[1]] and see_value(board, mv) >= 0:
                self.assertLess(i, first_quiet)

    def test_ocgdb_mainline_skips_variations(self):
        def pack(frm, to):
            word = frm | (to << 7)
            return bytes((word & 0xFF, (word >> 8) & 0xFF))

        blob = pack(56, 47) + pack(1, 1) + pack(0, 8) + pack(2, 2) + pack(19, 20)
        moves = list(iter_ocgdb_mainline(blob))
        self.assertEqual(moves, [(56, 47), (19, 20)])
        board = Board.from_fen(START_FEN)
        for move in moves:
            self.assertIn(move, generate_legal(board))
            board.apply(move)

    def test_roundtrip_file(self):
        scores = [0] * PRIOR_SLOTS
        scores[82 * 90 + 65] = 40
        raw = pack_scores(scores)
        self.assertEqual(len(raw), PRIOR_SLOTS * 2)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "quiet_prior.bin")
            with open(path, "wb") as handle:
                handle.write(raw)
            install_table(path=path)
        self.assertEqual(bonus_at(82, 65), 40)


if __name__ == "__main__":
    unittest.main()
