"""Exercise the paired benchmark without waiting for production search budgets."""
import unittest
from unittest.mock import patch

import benchmark_shengji as arena


class PairedBenchmarkTests(unittest.TestCase):
    def test_mirror_same_policy(self):
        # Identical bots should cancel exactly, including zero-level takeovers.
        with patch.object(arena, "new", arena.old):
            results = [arena.play_hand(42, 2, team, [[], []], iterations=2)
                       for team in (0, 1)]
        self.assertEqual(results[0].levels, -results[1].levels)
        self.assertNotEqual(results[0].bank, results[1].bank)

    def test_fixed_iterations_are_repeatable(self):
        for decks in (1, 2):
            timings = [[], []]
            outcome = arena.play_hand(42, decks, 0, timings, iterations=2)
            self.assertTrue(all(timings))
            self.assertEqual(outcome, arena.play_hand(42, decks, 0, [[], []], iterations=2))

    def test_opening_redeal_is_excluded(self):
        with patch.object(arena, "new", arena.old), patch.object(arena.old, "ai_sj_call", return_value=[]):
            with self.assertRaisesRegex(arena.ExcludedHand, "redeal"):
                arena.play_hand(44, 2, 1, [[], []], iterations=1)

    def test_invalid_decision_identifies_version(self):
        # The assigned dealer for seed 0 is seat 0, which leads first.
        with patch.object(arena.old, "ai_sj_play", return_value=[]):
            with self.assertRaisesRegex(arena.ExcludedHand, "v1 seat 0 illegal play"):
                arena.play_hand(0, 2, 1, [[], []], iterations=1)


if __name__ == "__main__":
    unittest.main()
