"""着法落盘日志：序号续写、棋子分布、界面摘要。"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.constants import START_FEN
from ui.app import manual_capture_path
from ui.move_log import (
    MoveLog,
    archive_log_path,
    format_move_record,
    is_logged_opening,
    piece_distribution,
    shot_label,
    ui_summary,
)


def _blank():
    return ["........."] * 10


class _Analysis:
    def __init__(self, grid, view="red"):
        self.grid = grid
        self.view_side = view
        self.red_bottom = view != "black"
        self.red_count = 1
        self.black_count = 1
        self.hit = 2
        self.valid = True


class TestMoveLog(unittest.TestCase):
    def test_piece_distribution_matches_iccs(self):
        grid = _blank()
        grid[0] = "....k...."   # 黑将 e10，红方在下时属对方
        grid[8] = "....R...."   # 红车 e2，属我方
        our, opp = piece_distribution(grid, "red")
        self.assertIn("车e2", our)
        self.assertIn("将e10", opp)
        self.assertNotIn("将", our)

    def test_record_and_ui_share_seq(self):
        grid = _blank()
        grid[8] = "....R...."
        analysis = _Analysis(grid)
        decision = {
            "best_move": {"chinese": "车五进一", "iccs": "e2e3", "score_text": "+0.20"},
            "search": {
                "depth": 4,
                "depth_request": 4,
                "depth_bonus": 0,
                "depth_target": 4,
                "stop": "done",
                "time_ms": 120,
                "time_limit": 4.0,
                "nodes": 1000,
                "threads": 1,
                "depth_ms": [(1, 2), (4, 80)],
            },
            "pv": {"chinese": ["车五进一"]},
            "input": {"fen": "4k4/9/9/9/9/9/9/9/4R4/9 w - - 0 1", "view_side": "red"},
        }
        text = format_move_record(3, analysis, decision, when="2026-11-29 22:00:00")
        self.assertTrue(text.startswith("#3  2026-11-29 22:00:00"))
        self.assertIn("我方  车e2", text)
        self.assertIn("着法  车五进一 (e2e3)  +0.20", text)
        self.assertIn("深度  棋力4  残局+0  目标4  完成4  停=搜完", text)
        self.assertIn("耗时  引擎120ms", text)
        self.assertIn("层    1:2ms 4:80ms", text)
        self.assertEqual(
            ui_summary(3, decision),
            "#3  车五进一 (e2e3)  +0.20  完成4  120ms",
        )
        self.assertNotIn("【开局】", text)
        self.assertNotIn("截图", text)
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        analysis.path = os.path.join(repo, "images", "capture_20261203_143850.png")
        logged = format_move_record(3, analysis, decision, when="2026-11-29 22:00:00")
        self.assertIn("截图  images/capture_20261203_143850.png", logged)

    def test_manual_capture_path_avoids_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            first = manual_capture_path(folder, "20261203_145200")
            self.assertTrue(first.endswith("capture_20261203_145200.png"))
            open(first, "wb").close()
            second = manual_capture_path(folder, "20261203_145200")
            self.assertTrue(second.endswith("capture_20261203_145200_2.png"))
            self.assertEqual(
                shot_label(first),
                "capture_20261203_145200.png",
            )

    def test_seq_continues_from_file(self):
        grid = _blank()
        analysis = _Analysis(grid)
        decision = {
            "best_move": {"chinese": "帅五进一", "iccs": "e1e2", "score_text": "+0.10"},
            "search": {"depth": 2, "time_ms": 5, "nodes": 10, "threads": 1},
            "pv": {},
            "input": {},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "moves.log")
            log = MoveLog(path)
            self.assertEqual(log.append(analysis, decision), 1)
            self.assertEqual(log.append(analysis, decision), 2)
            again = MoveLog(path)
            self.assertEqual(again.seq, 2)
            self.assertEqual(again.append(analysis, decision), 3)
            with open(path, encoding="utf-8") as fh:
                body = fh.read()
            self.assertIn("#1  ", body)
            self.assertIn("#3  ", body)

    def test_opening_starts_a_new_log_and_keeps_three(self):
        analysis = _Analysis(_blank())
        mid = {
            "best_move": {"chinese": "车五进一", "iccs": "e2e3", "score_text": "+0.20"},
            "search": {"depth": 2, "time_ms": 5, "nodes": 10, "threads": 1},
            "pv": {},
            "input": {"fen": "4k4/9/9/9/9/9/9/9/4R4/9 w - - 0 1"},
        }
        opening = {
            "best_move": {"chinese": "炮二平五", "iccs": "h2e2", "score_text": "+0.24"},
            "search": {"depth": 11, "time_ms": 800, "nodes": 100, "threads": 12},
            "pv": {},
            "input": {"fen": START_FEN.replace(" w ", " b "), "view_side": "black"},
        }
        self.assertTrue(is_logged_opening(opening))
        self.assertFalse(is_logged_opening(mid))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "moves.log")
            log = MoveLog(path)
            self.assertEqual(log.append(analysis, mid), 1)
            self.assertEqual(log.append(analysis, mid), 2)
            seq = log.append(analysis, opening)
            self.assertEqual(seq, 1)
            with open(path, encoding="utf-8") as fh:
                body = fh.read()
            self.assertEqual(body.count("#1  "), 1)
            self.assertNotIn("#2  ", body)
            self.assertIn("【开局】", body)
            self.assertIn(START_FEN.replace(" w ", " b "), body)
            previous = archive_log_path(path, 1)
            with open(previous, encoding="utf-8") as fh:
                old = fh.read()
            self.assertIn("#1  ", old)
            self.assertIn("#2  ", old)
            self.assertNotIn("【开局】", old)
            # 开局画面再记一次：仍是当前这一局，不把刚归档的旧局挤掉
            self.assertEqual(log.append(analysis, opening), 1)
            with open(previous, encoding="utf-8") as fh:
                self.assertIn("#2  ", fh.read())
            self.assertFalse(os.path.isfile(archive_log_path(path, 2)))
            # 再开两局：三份都在；第四局覆盖最旧的
            self.assertEqual(log.append(analysis, mid), 2)
            self.assertEqual(log.append(analysis, opening), 1)
            self.assertEqual(log.append(analysis, mid), 2)
            self.assertEqual(log.append(analysis, opening), 1)
            self.assertTrue(os.path.isfile(archive_log_path(path, 2)))
            with open(archive_log_path(path, 2), encoding="utf-8") as fh:
                oldest = fh.read()
            self.assertIn("【开局】", oldest)
            with open(path, encoding="utf-8") as fh:
                self.assertNotIn("车五进一", fh.read())
            text = format_move_record(1, analysis, opening, when="2026-11-29 23:00:00")
            self.assertTrue(text.startswith("#1  2026-11-29 23:00:00  【开局】"))
            self.assertIn("局面  红方在下  我方=红  红1/黑1  命中2  【开局】", text)
            self.assertEqual(
                ui_summary(1, opening),
                "#1  【开局】  炮二平五 (h2e2)  +0.24  完成11  800ms",
            )


if __name__ == "__main__":
    unittest.main()
