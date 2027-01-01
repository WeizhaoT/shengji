"""shengji_ai_v17: every point of a play-out counts, for both sides alike, and older versions still judge by whole levels."""
import math
import os
import subprocess
import sys
import unittest
from unittest import mock

import shengji_ai_v5 as v5
import shengji_ai_v15 as v15
import shengji_ai_v16 as v16
import shengji_ai_v17 as v17
import sj_bury
from test_shengji_ai_v14 import positions
from test_shengji_ai_v15 import burying


class ValueTest(unittest.TestCase):
    def test_every_point_counts(self):
        for cards in (25, 14, 13, 10, 9, 7, 6, 5, 4, 1):
            t = v17.table(0, cards, 80, 40)
            self.assertEqual(len(t), v17.MOST // 5)
            self.assertTrue(all(b - a >= 5 * v17.POINT - 1e-9 for a, b in zip(t, t[1:])), cards)

    def test_near_a_step_a_point_is_worth_more_with_many_cards_left(self):
        gain = [v17.table(0, cards, 80, 40)[75 // 5] - v17.table(0, cards, 80, 40)[60 // 5] for cards in (25, 12, 8, 4)]
        self.assertEqual(gain, sorted(gain, reverse=True))
        self.assertAlmostEqual(gain[-1], 15 * v17.POINT)  # in the last four tricks the score is exact

    def test_at_the_end_the_levels_are_the_old_ones(self):
        room = positions(1, range(77300, 77301))[0]
        value = v17.value_for(room, 4)
        for score in range(room.defender_score, 400, 5):
            for side in (True, False):
                old = v5._eval_v5_terminal(score, 80, 40, side) + (1 if side else -1) * score * (v17.POINT - 0.0025)
                self.assertAlmostEqual(value(score, 80, 40, side), old)

    def test_points_that_are_taken_stay_taken(self):
        t = v17.table(40, 25, 80, 40)  # with 40 points the dealer can win one level, no more
        self.assertGreater(t[40 // 5], -1.5)
        self.assertEqual(v17.value_for(mock.Mock(defender_score=40), 25)(60, 80, 40, False), -t[60 // 5])


@unittest.skipIf(v15.KERNEL is None, "needs a C compiler")
class V17Test(unittest.TestCase):
    def test_older_versions_judge_as_before(self):
        room = positions(1, range(77300, 77301))[12]
        with mock.patch.object(v17, "value_for", return_value=v5._eval_v5_terminal):
            want = v17.ai_sj_play(room, room.current_turn, math.inf, 40)
        self.assertEqual(v16.ai_sj_play(room, room.current_turn, math.inf, 40), want)

    @mock.patch.object(sj_bury, "LIMIT", math.inf)
    def test_the_kitty_program_gives_every_score(self):
        """With the old value in place of the new one the kitty is version 16's, so the scores that the program gives are right."""
        for seed in (77101, 77102, 77103):
            room, seat = burying(seed)
            with mock.patch.object(v17, "value_for", return_value=v5._eval_v5_terminal):
                self.assertEqual(v17.ai_sj_bury(room, seat), v16.ai_sj_bury(room, seat))
            self.assertEqual(room.submit_bury(seat, v17.ai_sj_bury(room, seat)), (True, None))

    def test_plays_are_legal_and_repeatable(self):
        for room in positions(0.2, range(77330, 77333)):
            seat = room.current_turn
            ids = v17.ai_sj_play(v17.clone_sj_view_for_ai(room, seat), seat, math.inf, 40)
            self.assertEqual(ids, v17.ai_sj_play(room, seat, math.inf, 40))  # sees only what the seat may see
            self.assertTrue(room.submit_play(seat, ids)[0])

    def test_it_plays_without_a_compiler(self):
        room = positions(0.12)[2]
        with mock.patch.object(v15, "KERNEL", None):
            self.assertTrue(room.submit_play(room.current_turn, v17.ai_sj_play(room, room.current_turn, math.inf, 20))[0])

    def test_the_game_can_use_it(self):
        code = ("import advanced_ai, shengji_ai_v17 as v, unittest.mock as m\n"
                "with m.patch.object(v, 'ai_sj_play', return_value=[7]) as f, m.patch.object(v, 'ai_sj_bury', return_value=[8]) as g:\n"
                "    print(advanced_ai.ai_sj_play(1, 2, 3), f.call_args.args, advanced_ai.ai_sj_bury(4, 5), g.call_args.args)")
        out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "SHENGJI_BOT_VERSION": "v17"}, cwd=os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.strip(), "[7] (1, 2, 3, None) [8] (4, 5)")


if __name__ == "__main__":
    unittest.main()
