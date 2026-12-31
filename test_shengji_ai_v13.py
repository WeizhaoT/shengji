"""shengji_ai_v13: the C network computes what training/sj_playout_net.py trained, plays are legal, AIs do not disturb each other."""
import ctypes
import math
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

import dh_ai_net
import shengji_ai_v12 as v12
import shengji_ai_v13 as v13
import shengji_ai_v4 as v4
import shengji_ai_v8 as v8
import sj_kernel
import vector_encoder as ve
from shengji_engine import SPhase
from training import env, sj_playout_net as sjp


def choose(room, seat):
    """(faces, score) of the network's play with all hands in view, or None."""
    t = sj_kernel.trump(room.trump_suit, room.trump_rank)
    trick, voids, _, _ = v8._public_state(room, t)
    hands = [[t.index[c.alias] for c in s.hand] for s in room.seats]
    kitty = [t.index[c.alias] for c in room.kitty]
    left = [sum(h.count(a) for h in hands) for a in range(54)]
    out, value = (ctypes.c_short * 40)(), ctypes.c_float()
    v13.KERNEL.set_deal(room.dealer, sj_kernel._shorts(kitty), len(kitty))
    n = v13.KERNEL.net_choose(
        ctypes.byref(t.c), sj_kernel._shorts([a for h in hands for a in h]), sj_kernel._ints([len(h) for h in hands]), len(trick),
        sj_kernel._ints([s for s, _ in trick]), sj_kernel._ints([len(cs) for _, cs in trick]), sj_kernel._shorts([a for _, cs in trick for a in cs]),
        sj_kernel._ints(voids), sj_kernel._ints(left), room.defender_score, seat, out, ctypes.byref(value))
    return ([t.aliases[a] for a in out[:n]], value.value) if n else None


@unittest.skipIf(v13.KERNEL is None, "needs numpy and a C compiler")
class V13Test(unittest.TestCase):
    def test_c_network_is_the_trained_network(self):
        with np.load(dh_ai_net.published_file("sj", "playout")) as f:
            w = {k: f[k] for k in f.files}
        rule, compared, kinds = env.make_agent("fast"), 0, set()
        for seed in range(6):
            room = env.new_room("sj", 77000 + seed)
            env.prepare(room, [rule] * 4)
            while room.phase == SPhase.PLAYING:
                seat, found = room.current_turn, choose(room, room.current_turn)
                if found is None:
                    env.submit(room, seat, rule.play(room, seat))
                    continue
                names, value = found
                s = ve.encode_state(room, seat)
                block = np.zeros((1, 5), int)  # the C program numbers the side suits as version 4 does
                for name, code in ve.SUIT_CODE.items():
                    if name and name in "CDSH":
                        block[0, code] = max(v4._ES_STR_TO_INT.get(name, 0), 0)
                x = sjp.features(s["X"][None], s["S"][None], s["G"][None], block)
                actions, _ = ve.encode_actions(room, seat, [names])
                cards, pairs, how = sjp.plays(actions, np.zeros(1, int), x)
                self.assertAlmostEqual(value, float(sjp.scores(w, x["x"], np.zeros(1, int), cards, pairs, how)[0]), places=3)
                compared += 1
                kinds.add(int(how[0]))
                hand, ids = list(room.seats[seat].hand), []
                for name in names:
                    c = next(c for c in hand if c.alias == name)
                    hand.remove(c)
                    ids.append(c.card_id)
                env.submit(room, seat, ids)  # raises if the network's play is not legal
        self.assertGreater(compared, 200)
        self.assertGreater(len(kinds), 5)

    def positions(self):
        agent, found, rng = env.make_agent("fast"), [], random.Random(3)
        for seed in (31, 32):
            room = env.new_room("sj", seed)
            env.prepare(room, [agent] * 4)
            while room.phase == SPhase.PLAYING:
                if rng.random() < 0.12:
                    found.append(env.clone_room(room))
                env.submit(room, room.current_turn, agent.play(room, room.current_turn))
        return found

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = [(v13.clone_sj_view_for_ai(r, r.current_turn), r.current_turn) for r in self.positions()] * 2

        def play(job):
            return v13.ai_sj_play(*job, math.inf, 120)

        alone = [play(j) for j in jobs]
        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(list(pool.map(play, jobs)), alone)

    def test_the_kitty_of_each_deal_reaches_the_network(self):
        room = next(r for r in self.positions() if 8 < len(r.seats[r.current_turn].hand) < 20)
        real, seen = v13.KERNEL, []
        fake = mock.Mock(wraps=real)
        fake.set_deal.side_effect = lambda dealer, kitty, n: (seen.append((dealer, n)), real.set_deal(dealer, kitty, n))
        fake.playout = real.playout
        with mock.patch.object(v13, "KERNEL", fake):
            v13.ai_sj_play(room, room.current_turn, math.inf, 80)
        self.assertTrue(seen)
        self.assertEqual(set(seen), {(room.dealer, 8)})

    def test_version_12_plays_without_the_network(self):
        room = self.positions()[2]
        want = v12.ai_sj_play(room, room.current_turn, math.inf, 80)
        with mock.patch.object(v13, "KERNEL", None):
            self.assertEqual(v13.ai_sj_play(room, room.current_turn, math.inf, 80), want)


if __name__ == "__main__":
    unittest.main()
