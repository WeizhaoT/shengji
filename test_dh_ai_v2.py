import random
import time
import unittest

import advanced_ai as v1
import dh_ai_v2 as v2
from game_engine import DoubleHeartsRoom
from training import env


def positions(frames, seed, rate):
    """Rooms with a decision to make, from frames played by the simple rules."""
    auto, rng = env.make_agent("auto"), random.Random(seed)
    for n in range(frames):
        room = env.new_room("dh", seed + n, 1 + n % 2)
        env.prepare(room, [auto] * 4)
        while room.phase.value == "PLAYING":
            seat = room.current_turn
            if rng.random() < rate and len(v1._dh_distinct_legal_plays(room, seat)) > 1:
                yield room, seat
            env.submit(room, seat, auto.play(room, seat))


class TestDhAiV2(unittest.TestCase):
    @unittest.skipIf(v2.KERNEL is None, "no C compiler")
    def test_kernel_equals_python(self):
        checked = 0
        for room, seat in positions(24, 910_000, 0.15):
            plays, table = v1._dh_distinct_legal_plays(room, seat), v2.Table(room, seat)
            codes = [[v1._dh_card_code(c) for c in p] for p in plays]
            for w in v1._dh_sample_worlds(room, seat, num_worlds=3):
                world = [[v1._dh_card_code(c) for c in w[i]] for i in range(4)]
                for a, b in zip(v2._kernel_scores(codes, [world], table), [v2._playout(world, p, table) for p in codes]):
                    self.assertAlmostEqual(a, b, places=6)
                    checked += 1
        self.assertGreater(checked, 1000)

    def test_python_fallback_is_legal_and_in_time(self):
        kernel, v2.KERNEL, slowest = v2.KERNEL, None, 0.0
        try:
            for room, seat in positions(4, 920_000, 0.08):
                start = time.perf_counter()
                ids = v2.ai_dh_play(room, seat)
                slowest = max(slowest, time.perf_counter() - start)
                legal = [sorted(c.alias for c in p) for p in v1._dh_distinct_legal_plays(room, seat)]
                self.assertIn(sorted(c.alias for c in room.seats[seat].hand if c.card_id in ids), legal)
        finally:
            v2.KERNEL = kernel
        self.assertLess(slowest, 3 * v2.PYTHON_TIME_BUDGET)

    def test_exposures(self):
        auto, n, kernel = env.make_agent("auto"), 0, v2.KERNEL

        def check(room, seat, ids):
            nonlocal n
            options, scores = v2.score_exposures(room, seat, 8)
            if len(options) > 1 and kernel is not None:
                v2.KERNEL = None
                try:
                    for a, b in zip(scores, v2.score_exposures(room, seat, 8)[1]):
                        self.assertAlmostEqual(a, b, places=6)
                finally:
                    v2.KERNEL = kernel
            n += len(options) > 1
            return v2.ai_dh_expose(room, seat, 8)  # prepare() raises if this is illegal
        for seed in range(12):
            self.assertTrue(env.prepare(env.new_room("dh", 930_000 + seed, 1 + seed % 2), [auto] * 4, check))
        self.assertGreater(n, 15)

    def test_trade(self):
        changed = 0
        for seed in range(12):
            room = env.new_room("dh", 940_000 + seed, 1 + seed % 2)
            while room.phase.value == "DEALING":
                room.deal_one_card()
            if room.phase.value != "TRADING":
                continue
            picks = [v2.ai_dh_trade(room, s, 24) for s in range(4)]
            a, b = room.seats[1], room.seats[2]  # seat 0 may not depend on what the others hold
            a.hand, b.hand = b.hand, a.hand
            self.assertEqual(v2.ai_dh_trade(room, 0, 24), picks[0])
            a.hand, b.hand = b.hand, a.hand
            changed += sum(set(p) != set(v1._ai_dh_trade_v1(room, s)) for s, p in enumerate(picks))
            for s, ids in enumerate(picks):
                self.assertTrue(room.submit_trade(s, ids)[0])
        self.assertGreater(changed, 10 if v2.KERNEL is not None else -1)

    def test_fast_labels_equal_the_real_game(self):
        """Replaying the rule's plays in the game: all are legal, and the final scores are the kernel's."""
        def follow_rule(room, viewer):  # inside a search, "who may collect all hearts" is judged for the searching seat
            seat, t = room.current_turn, v2.Table(room, viewer)
            hands = [[v1._dh_card_code(c) for c in room.seats[i].hand] for i in range(4)]
            ids = {}
            for c in room.seats[seat].hand:
                ids.setdefault(v1._dh_card_code(c), []).append(c.card_id)
            env.submit(room, seat, [ids[c].pop() for c in v2._pick(
                hands, seat, t.trick, t.leader, t.first_round, t.won, t.voids, t)])

        n = 0
        for room, seat in positions(6, 950_000, 0.1):
            plays = v1._dh_distinct_legal_plays(room, seat)[:3]
            for play, scores in zip(plays, v2.finish_actual_deal(room, seat, plays)):
                branch = env.clone_room(room)
                env.submit(branch, seat, [c.card_id for c in play])
                while branch.phase.value == "PLAYING":
                    follow_rule(branch, seat)
                for a, b in zip(env.outcome(branch)[0], scores):
                    self.assertAlmostEqual(a, b, delta=0.51)  # the game rounds
                n += 1
        self.assertGreater(n, 60)


if __name__ == "__main__":
    unittest.main()
