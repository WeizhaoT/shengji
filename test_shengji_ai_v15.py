"""shengji_ai_v15: the C program scores plays as its networks' weights say, kitties are compared by its playouts, AIs do not disturb each other."""
import ctypes
import math
import os
import random
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np

import advanced_ai
import shengji_ai_v12 as v12
import shengji_ai_v14 as v14
import shengji_ai_v15 as v15
import shengji_ai_v15_classic as classic
import shengji_ai_v5 as v5
import shengji_ai_v8 as v8
import sj_bury
import sj_kernel
from test_shengji_ai_v14 import positions, state, weights
from training import env


def pointer(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def burying(seed):
    """A frame at the moment when the dealer has taken the kitty."""
    agent, room, found = env.make_agent("fast"), env.new_room("sj", seed), []
    agent.bury = lambda room, seat: found.append((env.clone_room(room), seat)) or v14.ai_sj_bury(room, seat)
    env.prepare(room, [agent] * 4)
    return found[0]


def submit(room, t, cards):
    hand, ids = list(room.seats[room.current_turn].hand), []
    for a in cards:
        c = next(c for c in hand if c.alias == t.aliases[a])
        hand.remove(c)
        ids.append(c.card_id)
    env.submit(room, room.current_turn, ids)  # raises if the play is not legal


@unittest.skipIf(v15.KERNEL is None, "needs a C compiler")
class V15Test(unittest.TestCase):
    def test_c_program_scores_what_the_weights_say(self):
        w, k, seen = weights("sj_nets_weights.h"), v15.KERNEL, {"N": set(), "A": set(), "P": set()}
        for room in positions(1, range(77000, 77008)):
            s, t, led = state(room, room.current_turn)
            played = [[t.index[c.alias] for c in cs] for _, cs in room.current_trick]
            net = "N" if not led else "A" if led[0] == 1 else "P" if led[0] == 2 and played[0][0] == played[0][1] else None
            if net is None:
                continue
            cards, size, kind, score = np.zeros((128, 40), np.int16), np.zeros(128, np.int32), np.zeros(128, np.int32), np.zeros(128, np.float32)
            x = np.zeros((128, k.pair_facts() if net == "P" else k.table_facts(net == "A")), np.float32)
            s = (*s[:5], sj_kernel._shorts([a for cs in played for a in cs] + [0]), *s[6:])
            if net == "P":
                two = np.zeros((128, 2), np.int16)
                n = k.pair_rows(*s, *(pointer(a) for a in (two, kind, x)))
                plays = two[:n].tolist()
            else:
                n = k.table_rows(*s, *(pointer(a) for a in (cards, size, kind, x)))
                plays = [cards[i, :size[i]].tolist() for i in range(n)]
            self.assertGreater(n, 0)
            self.assertEqual(k.net_scores(*s, net == "A", pointer(score)), n)
            inputs = np.concatenate([x[:n], np.eye(7 if net == "N" else 9)[kind[:n]]], 1)
            h = np.maximum(inputs @ w[net + "1"] + w[net + "1B"], 0)
            want = np.maximum(h @ w[net + "2"] + w[net + "2B"], 0) @ w[net + "3"]
            np.testing.assert_allclose(score[:n], want, atol=2e-3, rtol=1e-3)
            seen[net] |= set(kind[:n].tolist())
            for play in plays:
                submit(env.clone_room(room), t, play)
        self.assertEqual((len(seen["N"]), len(seen["A"]), len(seen["P"]) > 5), (7, 9, True))

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = [(v15.clone_sj_view_for_ai(r, r.current_turn), r.current_turn) for r in positions(0.12)] * 2
        for ai in (v15, classic):
            def play(job):
                return ai.ai_sj_play(*job, math.inf, 120)

            alone = [play(j) for j in jobs]
            with ThreadPoolExecutor(6) as pool:
                self.assertEqual(list(pool.map(play, jobs)), alone)

    def test_a_busy_computer_gets_more_time_for_enough_deals(self):
        room = positions(0.12)[0]
        for patience, enough in ((1000, True), (0, False)):
            with mock.patch.object(v15, "LEAST", 10000), mock.patch.object(v15, "PATIENCE", patience):
                v15.ai_sj_play(room, room.current_turn, 0.05)  # too short for 500 deals
            self.assertEqual(v8.SEARCH.deals >= 500, enough, v8.SEARCH.deals)

    def test_kitty_values_are_the_playouts_results(self):
        room, seat = burying(77100)
        t, rng, size = sj_kernel.trump(room.trump_suit, room.trump_rank), random.Random(1), room.config.kitty_size
        hand, rest = ([t.index[c.alias] for c in cards] for cards in (room.seats[seat].hand, [c for s in (1, 2, 3) for c in room.seats[(seat + s) % 4].hand]))
        weights, kitties, deals = v12.rule(v12.LAST)[0], [sorted(rng.sample(range(33), size)) for _ in range(3)], [rng.sample(rest, 75) for _ in range(4)]
        kept, buried = [[a for i, a in enumerate(hand) if i not in k] for k in kitties], [[hand[i] for i in k] for k in kitties]
        public, points = [sj_bury._public(t, b) for b in buried], [sum(t.pts[a] for a in b) for b in buried]
        out = (ctypes.c_double * 12)()
        v15.KERNEL.kitty_values(ctypes.byref(t.c), sj_kernel._shorts(sum(deals, [])), 4, sj_kernel._shorts(sum(kept, [])), sj_kernel._ints(points),
                                sj_kernel._ints(sum((p[0] for p in public), [])), sj_kernel._ints(sum((p[1] for p in public), [])), 3, weights, 80, 40, out)
        for k in range(3):
            for d in range(4):
                hands = [kept[k], deals[d][:25], deals[d][25:50], deals[d][50:]]
                score = sj_kernel.playout(t, hands, [], [], [0] * 4, *public[k], 0, 0, 0, points[k], weights, v15.KERNEL)
                self.assertAlmostEqual(out[4 * k + d], v5._eval_v5_terminal(score, 80, 40, False))

    @mock.patch.object(sj_bury, "LIMIT", math.inf)
    def test_the_searched_kitty_is_legal_and_sees_only_the_dealers_cards(self):
        for seed in (77101, 77102, 77103):
            room, seat = burying(seed)
            ids = v15.ai_sj_bury(room, seat)
            self.assertEqual(ids, v15.ai_sj_bury(v15.clone_sj_view_for_ai(room, seat), seat))
            self.assertEqual(room.submit_bury(seat, ids), (True, None))

    def test_a_busy_computer_ends_the_search_early(self):
        room, seat = burying(77101)
        with mock.patch.object(sj_bury, "LIMIT", 0), mock.patch.object(sj_bury, "combinations_with_replacement", return_value=[]):
            self.assertEqual(sorted(v15.ai_sj_bury(room, seat)), sorted(v14.ai_sj_bury(room, seat)))  # only the rule's kitty was looked at

    def test_the_old_rule_buries_without_a_compiler(self):
        room, seat = burying(77104)
        with mock.patch.object(v15, "KERNEL", None):
            self.assertEqual(v15.ai_sj_bury(room, seat), v14.ai_sj_bury(room, seat))

    def test_the_game_uses_it(self):
        self.assertEqual(advanced_ai.SHENGJI_BOT_VERSION, os.getenv("SHENGJI_BOT_VERSION") or "v15")
        code = ("import advanced_ai, shengji_ai_v15 as v, unittest.mock as m\n"
                "with m.patch.object(v, 'ai_sj_play', return_value=[7]) as f, m.patch.object(v, 'ai_sj_bury', return_value=[8]) as g:\n"
                "    print(advanced_ai.ai_sj_play(1, 2, 3), f.call_args.args, advanced_ai.ai_sj_bury(4, 5), g.call_args.args)")
        out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "SHENGJI_BOT_VERSION": "v15"}, cwd=os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.strip(), "[7] (1, 2, 3, None) [8] (4, 5)")

    def test_version_12_plays_without_a_compiler(self):
        room = positions(0.12)[2]
        want = v12.ai_sj_play(room, room.current_turn, math.inf, 80)
        with mock.patch.object(v15, "KERNEL", None):
            self.assertEqual(v15.ai_sj_play(room, room.current_turn, math.inf, 80), want)


if __name__ == "__main__":
    unittest.main()
