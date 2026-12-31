"""dh_ai_v5: the C program scores plays as the network that was trained, decisions are legal and read no hidden card, version 4 steps in."""
import copy
import os
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

import advanced_ai
import best_ai
import dh_ai_v3 as v3
import dh_ai_v4 as v4
import dh_ai_v5 as v5
import dh_ai_net
import vector_encoder as ve
from dh_plays import legal_plays
from test_dh_ai_net import positions
from training import dh_facts, env, playout_net

WORLDS = 60


@unittest.skipIf(v3.KERNEL is None, "needs a C compiler")
class DHV5Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions = [p for seed in (7, 8, 9) for p in positions(seed)]

    def test_c_program_and_numpy_score_alike(self):
        with np.load(dh_ai_net.published_file("dh", "best")) as f:
            w = {k: f[k] for k in f.files}
        kinds, compared, tables = set(), 0, list(self.positions)
        for room, seat in self.positions:
            pair = next((p for p in legal_plays(room, seat) if len(p) == 2), None)
            if pair and not room.current_trick:  # somebody leads a pair
                room = copy.deepcopy(room)
                for _ in range(3):
                    env.submit(room, room.current_turn, [c.card_id for c in pair])
                    tables.append((copy.deepcopy(room), room.current_turn))
                    pair = legal_plays(room, room.current_turn)[-1]
        for room, seat in tables:
            plays = legal_plays(room, seat)
            if len(plays) < 2 or max(map(len, plays)) > 2:
                continue
            row = ve.encode_state(room, seat)
            counts, _ = ve.encode_actions(room, seat, [[c.alias for c in p] for p in plays])
            own = np.zeros(len(plays), int)
            x, *trick = playout_net.features(row["X"][None], row["S"][None], np.asarray(row["G"], np.float32)[None])
            p = playout_net.plays(np.asarray(counts), own, *trick)
            known = v3.network_scores(room, seat, v5.NETS[0])
            self.assertLessEqual({v3.faces(map(v3._code, q)) for q in plays}, set(known))
            np.testing.assert_allclose([known[v3.faces(map(v3._code, q))] for q in plays], dh_facts.scores(w, x, own, p), atol=1e-3)
            kinds |= {(int(q[2]), q[1] != playout_net.NO_CARD, bool(q[3])) for q in p}
            compared += len(plays)
        self.assertGreater(compared, 200)
        self.assertGreaterEqual(len(kinds), 6)  # leads, takes and does not take the trick, one card and two

    def test_facts_are_the_same_in_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is only needed for training")
        rng = np.random.default_rng(1)
        x = rng.integers(0, 3, (6, playout_net.N_IN)).astype(np.float32)
        own, card = np.repeat(np.arange(6), 4), rng.integers(0, 53, 24)
        p = np.stack([rng.integers(0, 52, 24), card, rng.integers(0, 3, 24), rng.integers(0, 2, 24)], 1)
        np.testing.assert_allclose(dh_facts.inputs(*map(torch.from_numpy, (x, own, p))).numpy(), dh_facts.inputs(x, own, p), atol=1e-5)

    def test_other_hands_do_not_matter(self):
        changed = 0
        for room, seat in self.positions[1::2]:
            other, a, b = copy.deepcopy(room), (seat + 1) % 4, (seat + 2) % 4
            ha, hb = other.seats[a].hand, other.seats[b].hand
            pair = next(((i, j) for i, x in enumerate(ha) for j, y in enumerate(hb)  # same suit: known voids stay true
                         if x.suit == y.suit and x.alias != y.alias and not x.exposed and not y.exposed), None)
            if pair is None:
                continue
            i, j = pair
            ha[i], hb[j] = hb[j], ha[i]
            changed += 1
            ids = v5.ai_dh_play(room, seat, WORLDS)
            self.assertEqual(v5.ai_dh_play(other, seat, WORLDS), ids)
            env.submit(copy.deepcopy(room), seat, ids)  # raises if illegal
        self.assertGreater(changed, 10)

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = self.positions[::3] * 2
        random.Random(1).shuffle(jobs)
        alone = [v5.ai_dh_play(room, seat, WORLDS) for room, seat in jobs]
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(lambda job: v5.ai_dh_play(*job, WORLDS), jobs)), alone)

    def test_best_ai_and_the_game_use_it(self):
        self.assertEqual(advanced_ai.DH_BOT_VERSION, os.getenv("DH_BOT_VERSION") or "v5")
        agent = best_ai.load("dh", worlds=WORLDS)
        room = env.new_room("dh", 5)
        with mock.patch.object(advanced_ai, "DH_BOT_VERSION", "v5"):
            for frame, seat in self.positions[::4]:
                want = v5.ai_dh_play(frame, seat, WORLDS)
                self.assertEqual((agent.play(frame, seat), advanced_ai.ai_dh_play(frame, seat, WORLDS)), (want, want))
            for name in ("ai_dh_trade", "ai_dh_expose"):
                with mock.patch.object(v5, name, return_value=[name]):
                    self.assertEqual(getattr(advanced_ai, name)(room, 0), [name])

    def test_version_4_decides_without_the_network(self):
        room, seat = self.positions[3]
        want = v4.ai_dh_play(room, seat, WORLDS)
        with mock.patch.object(v5, "NETS", None):
            self.assertEqual(v5.ai_dh_play(room, seat, WORLDS), want)

    def test_passing_and_exposing_use_the_network(self):
        with mock.patch.object(v4, "_whole_frame_scores", wraps=v4._whole_frame_scores) as judge:
            self.assertTrue(env.prepare(env.new_room("dh", 5), [env.make_agent("module:dh_ai_v5")] * 4))
        self.assertGreater(judge.call_count, 4)
        self.assertTrue(all(c.kwargs["net"] is v5.NETS[0] for c in judge.call_args_list))


if __name__ == "__main__":
    unittest.main()
