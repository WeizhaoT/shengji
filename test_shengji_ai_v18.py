"""shengji_ai_v18: in the sampled deals a network answers tractors and throws, and only when the hand has too few cards of the suit."""
import ctypes
import math
import os
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

import advanced_ai
import shengji_ai_v12 as v12
import shengji_ai_v15 as v15
import shengji_ai_v17 as v17
import shengji_ai_v18 as v18
import sj_bury
import sj_kernel
from shengji_engine import effective_suit, validate_shengji_follow
from test_shengji_ai_v14 import positions, state, weights
from test_shengji_ai_v15 import burying
from training.sj_tables import pointer


def rows(room, given=()):
    """The plays that the program compares here (or `given`): (card numbers, kinds, facts, scores)."""
    s, t, led = state(room, room.current_turn)
    played = [t.index[c.alias] for _, cs in room.current_trick for c in cs]
    cards, kind, x, score = np.zeros((48, led[0]), np.int16), np.zeros(48, np.int32), np.zeros((48, 54), np.float32), np.zeros(48, np.float32)
    flat = sj_kernel._shorts([a for p in given for a in p] + [0])
    n = v18.KERNEL.many_rows(*s[:5], led[0], sj_kernel._shorts(played), *s[6:], flat, len(given), *(pointer(a) for a in (cards, kind, x, score)))
    return cards[:n].tolist(), kind[:n], x[:n], score[:n]


def short(seeds):
    """Positions of a seat that has to answer a tractor or a throw and has too few cards of the suit."""
    found = []
    for room in positions(1, seeds):
        lead, ts, tr = room.lead_cards, room.trump_suit, room.trump_rank
        if len(lead) > 2 or len({c.alias for c in lead}) == 2:
            suit = effective_suit(lead[0], ts, tr)
            if sum(effective_suit(c, ts, tr) == suit for c in room.seats[room.current_turn].hand) < len(lead):
                found.append(room)
    return found


@unittest.skipIf(v18.KERNEL is None, "needs a C compiler")
class V18Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rooms = short(range(77000, 77100))

    def test_the_plays_are_legal_and_scored_as_the_weights_say(self):
        w, kinds = weights("sj_many_weights.h"), set()
        self.assertGreater(len(self.rooms), 25)
        for room in self.rooms:
            t, hand = sj_kernel.trump(room.trump_suit, room.trump_rank), room.seats[room.current_turn].hand
            plays, kind, x, score = rows(room)
            self.assertEqual(len({tuple(sorted(p)) for p in plays}), len(plays))
            for p in plays:
                left, cards = list(hand), []
                for a in p:
                    cards.append(left.pop(next(i for i, c in enumerate(left) if c.alias == t.aliases[a])))
                self.assertIsNone(validate_shengji_follow(hand, cards, room.lead_cards, room.trump_suit, room.trump_rank))
            h = np.maximum(np.concatenate([x, np.eye(9)[kind]], 1) @ w["M1"] + w["M1B"], 0)
            np.testing.assert_allclose(score, np.maximum(h @ w["M2"] + w["M2B"], 0) @ w["M3"], atol=2e-2)
            again = rows(room, plays)
            np.testing.assert_array_equal(again[2], x)  # the facts of plays that are given, as in training
            np.testing.assert_array_equal(again[1], kind)
            kinds |= {int(k) % 3 for k in kind}
        self.assertLessEqual({0, 1}, kinds)

    def test_a_void_hand_may_ruff(self):
        t, hand = sj_kernel.trump("S", "2"), ["3S", "3S", "4S", "4S", "9S", "JS", "JS", "5D", "KD", "7C", "TC"]
        for lead, ruffs in ((["7H", "7H", "8H", "8H"], {"3S 3S 4S 4S"}), (["AH", "AH", "KH"], {"3S 3S 4S", "3S 4S 4S", "3S JS JS"}), (["AH", "KH"], {"3S 3S", "3S 4S", "3S 9S", "3S JS"})):
            mine, led = [t.index[a] for a in hand], [t.index[a] for a in lead]
            left = [2 - led.count(a) for a in range(54)]
            top = [max((t.ord[a] for a in range(54) if t.es[a] == e and left[a]), default=-1) for e in range(5)]
            cards, kind, x, score = np.zeros((48, len(led)), np.int16), np.zeros(48, np.int32), np.zeros((48, 54), np.float32), np.zeros(48, np.float32)
            n = v18.KERNEL.many_rows(ctypes.byref(t.c), sj_kernel._shorts(mine), len(mine), 1, sj_kernel._ints([3]), len(led), sj_kernel._shorts(led), sj_kernel._ints([0] * 4),
                                     sj_kernel._ints(left), sj_kernel._ints(top), 0, 10, 40, None, 0, *(pointer(a) for a in (cards, kind, x, score)))
            found = {" ".join(sorted(t.aliases[a] for a in p)): bool(f[28 + 1]) for p, k, f in zip(cards[:n].tolist(), kind, x) if k % 3 == 2}
            self.assertEqual({p for p, wins in found.items() if wins}, ruffs, lead)

    def test_a_sampled_deal_follows_the_network_only_there(self):
        rule, differ = v12.rule(v12.LAST)[0], 0
        for room in self.rooms:
            seat, (_, t, _) = room.current_turn, state(room, room.current_turn)
            if len(room.seats[seat].hand) <= v12.LAST:
                continue
            trick, voids, left, top = v12.v8._public_state(room, t)
            hands, points = [[t.index[c.alias] for c in s.hand] for s in room.seats], sum(c.points for c in room.kitty)
            plays, _, _, score = rows(room)
            args = (voids, left, top, room.defender_score, seat, room.dealer % 2, points, rule)
            self.assertEqual(sj_kernel.playout(t, hands, trick, [], *args, v18.KERNEL), sj_kernel.playout(t, hands, trick, plays[int(score.argmax())], *args, v18.KERNEL))
            differ += sj_kernel.playout(t, hands, trick, [], *args, v15.KERNEL) != sj_kernel.playout(t, hands, trick, [], *args, v18.KERNEL)
        self.assertGreater(differ, 0)

    def test_older_versions_keep_their_program(self):
        self.assertFalse(hasattr(v15.KERNEL, "many_rows"))
        for room in positions(0.1, range(77340, 77342)):
            with mock.patch.object(v18, "KERNEL", v15.KERNEL):
                self.assertEqual(v18.ai_sj_play(room, room.current_turn, math.inf, 40), v17.ai_sj_play(room, room.current_turn, math.inf, 40))

    def test_plays_are_legal_and_repeatable(self):
        for room in positions(0.2, range(77330, 77333)):
            seat = room.current_turn
            ids = v18.ai_sj_play(v18.clone_sj_view_for_ai(room, seat), seat, math.inf, 40)
            self.assertEqual(ids, v18.ai_sj_play(room, seat, math.inf, 40))  # sees only what the seat may see
            self.assertTrue(room.submit_play(seat, ids)[0])

    @mock.patch.object(sj_bury, "LIMIT", math.inf)
    def test_the_kitty_is_legal_and_sees_only_the_dealers_cards(self):
        for seed in (77101, 77102):
            room, seat = burying(seed)
            ids = v18.ai_sj_bury(room, seat)
            self.assertEqual(ids, v18.ai_sj_bury(v18.clone_sj_view_for_ai(room, seat), seat))
            self.assertEqual(room.submit_bury(seat, ids), (True, None))

    def test_it_plays_without_a_compiler(self):
        room = positions(0.12)[2]
        with mock.patch.object(v15, "KERNEL", None), mock.patch.object(v18, "KERNEL", None):
            self.assertTrue(room.submit_play(room.current_turn, v18.ai_sj_play(room, room.current_turn, math.inf, 20))[0])

    def test_the_game_uses_it(self):
        self.assertEqual(advanced_ai.SHENGJI_BOT_VERSION, os.getenv("SHENGJI_BOT_VERSION") or "v18")
        code = ("import advanced_ai, shengji_ai_v18 as v, unittest.mock as m\n"
                "with m.patch.object(v, 'ai_sj_play', return_value=[7]) as f, m.patch.object(v, 'ai_sj_bury', return_value=[8]) as g:\n"
                "    print(advanced_ai.ai_sj_play(1, 2, 3), f.call_args.args, advanced_ai.ai_sj_bury(4, 5), g.call_args.args)")
        out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "SHENGJI_BOT_VERSION": "v18"}, cwd=os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.strip(), "[7] (1, 2, 3, None) [8] (4, 5)")


if __name__ == "__main__":
    unittest.main()
