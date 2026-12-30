"""dh_ai_v3: the C network computes what training/playout_net.py trained, the AI is the tested one, sees no hidden cards, and AIs do not disturb each other."""
import copy
import math
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

import advanced_ai
import dh_ai_net
import dh_ai_v2
import dh_ai_v3
import vector_encoder as ve
from test_dh_ai_net import positions
from training import env, playout_net

WORLDS = 60


@unittest.skipIf(dh_ai_v3.KERNEL is None, "needs a C compiler")
class DHV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions = [p for seed in (7, 8, 9) for p in positions(seed)]

    def test_c_network_is_the_trained_network(self):
        with np.load(dh_ai_net.published_file("dh", "v3")) as f:
            w = {k: f[k] for k in f.files}
        compared = 0
        for room, seat in self.positions:
            legal = dh_ai_v2.v1._dh_distinct_legal_plays(room, seat)
            if len(legal) == 1 or max(map(len, legal)) > 2:
                continue
            s = ve.encode_state(room, seat)
            x, *trick = playout_net.features(s["X"][None], s["S"][None], s["G"][None])
            actions, _ = ve.encode_actions(room, seat, [[c.alias for c in p] for p in legal])
            own = np.zeros(len(legal), int)
            want = playout_net.scores(w, x, own, playout_net.plays(actions, own, *trick))
            ids, value = dh_ai_v3.network_play(room, seat)
            name = {c.card_id: c.alias for c in room.seats[seat].hand}
            best = {tuple(sorted(c.alias for c in p)) for p, v in zip(legal, want) if v > want.max() - 1e-4}
            self.assertIn(tuple(sorted(name[i] for i in ids)), best)
            self.assertAlmostEqual(value, float(want.max()), places=3)
            compared += 1
        self.assertGreater(compared, 40)

    def test_dropping_weak_plays_keeps_the_scores_of_the_others(self):
        for room, seat in self.positions[::3]:
            plays, every = dh_ai_v3.score_plays(room, seat, 200, race=False)
            _, raced = dh_ai_v3.score_plays(room, seat, 200)
            kept = [k for k, x in enumerate(raced) if x > -math.inf]
            self.assertTrue(kept)
            if len(kept) > 1:  # with one play left the search stops early
                for k in kept:
                    self.assertAlmostEqual(raced[k], every[k])

    def test_dealing_in_steps_changes_nothing(self):
        for room, seat in self.positions[1::6]:
            want = dh_ai_v3.score_plays(room, seat, 400)[1]
            with mock.patch.object(dh_ai_v3, "FIRST", 80):
                self.assertEqual(dh_ai_v3.score_plays(room, seat, 400)[1], want)

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = self.positions * 3
        random.Random(1).shuffle(jobs)  # different tables, seats and moments, eight at a time
        alone = [dh_ai_v3.ai_dh_play(room, seat, WORLDS) for room, seat in jobs]
        before = [repr([s.hand for s in room.seats]) + repr(room.current_trick) for room, _ in jobs]
        with ThreadPoolExecutor(8) as pool:
            together = list(pool.map(lambda job: dh_ai_v3.ai_dh_play(*job, WORLDS), jobs))
        self.assertEqual(together, alone)
        self.assertEqual([repr([s.hand for s in room.seats]) + repr(room.current_trick) for room, _ in jobs], before)

    def test_other_hands_do_not_matter(self):
        changed = 0
        for room, seat in self.positions:
            other, a, b = copy.deepcopy(room), (seat + 1) % 4, (seat + 2) % 4
            ha, hb = other.seats[a].hand, other.seats[b].hand
            pair = next(((i, j) for i, x in enumerate(ha) for j, y in enumerate(hb)  # same suit: known voids stay true
                         if x.suit == y.suit and x.alias != y.alias and not x.exposed and not y.exposed), None)
            if pair is None:
                continue
            i, j = pair
            ha[i], hb[j] = hb[j], ha[i]
            changed += 1
            self.assertEqual(dh_ai_v3.ai_dh_play(other, seat, WORLDS), dh_ai_v3.ai_dh_play(room, seat, WORLDS))
        self.assertGreater(changed, 20)

    def test_the_game_can_use_it(self):
        self.assertIsNotNone(dh_ai_v3.NET)
        for room, seat in self.positions[::3]:
            want = dh_ai_v3.ai_dh_play(room, seat, WORLDS)
            with mock.patch.object(advanced_ai, "DH_BOT_VERSION", "v3"):
                self.assertEqual(advanced_ai.ai_dh_play(room, seat, WORLDS), want)

    def test_older_ai_plays_when_the_network_does_not_fit(self):
        room, seat = self.positions[3]
        with mock.patch.object(dh_ai_v3, "NET", None):
            self.assertEqual(dh_ai_v3.ai_dh_play(room, seat), dh_ai_net.ai_dh_play(room, seat))
        one = env.new_room("dh", 3, decks=1)
        env.prepare(one, [env.make_agent("fast")] * 4)
        with mock.patch.object(dh_ai_v3, "score_plays", side_effect=AssertionError("trained with two decks only")):
            self.assertTrue(dh_ai_v3.ai_dh_play(one, one.current_turn))

    def test_damaged_file_is_not_used(self):
        with mock.patch.object(dh_ai_net.hashlib, "sha256") as h, self.assertLogs("dh_ai_v3", "WARNING"):
            h.return_value.hexdigest.return_value = "0"
            self.assertIsNone(dh_ai_v3._load())


if __name__ == "__main__":
    unittest.main()
