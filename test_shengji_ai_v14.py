"""shengji_ai_v14: the C program plays what its table of weights says, plays are legal, AIs do not disturb each other."""
import ctypes
import math
import random
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

import shengji_ai_v12 as v12
import shengji_ai_v14 as v14
import shengji_ai_v14_classic as classic
import shengji_ai_v8 as v8
import sj_kernel
from shengji_engine import SPhase
from training import env

LEAD_GROUP, ANSWER_GROUP = [0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 2, 3, 3, 4, 5, 5]


def weights(name="sj_tables_weights.h"):
    text = Path(__file__).with_name(name).read_text()
    found = re.findall(r"float (\w+)((?:\[\d+\])+) = \{(.*?)\};", text, re.S)
    return {name: np.array([float(x) for x in re.findall(r"[-+.\de]+", body.replace("f", ""))]).reshape([int(n) for n in re.findall(r"\d+", shape)])
            for name, shape, body in found}


def state(room, seat):
    """What the tables see at this turn, with the seat as number 0 (`dt`: the dealer's team)."""
    t = sj_kernel.trump(room.trump_suit, room.trump_rank)
    trick, voids, _, _ = v8._public_state(room, t)
    hands = [[t.index[c.alias] for c in s.hand] for s in room.seats]
    left = [sum(h.count(a) for h in hands) + (0 if seat == room.dealer else [t.index[c.alias] for c in room.kitty].count(a)) for a in range(54)]
    top = [max((t.ord[a] for a in range(54) if t.es[a] == e and left[a]), default=-1) for e in range(5)]
    return (ctypes.byref(t.c), sj_kernel._shorts(hands[seat]), len(hands[seat]), len(trick), sj_kernel._ints([(s - seat) % 4 for s, _ in trick] + [0]),
            sj_kernel._shorts([cs[0] for _, cs in trick] + [0]), sj_kernel._ints([voids[(seat + k) % 4] for k in range(4)]), sj_kernel._ints(left),
            sj_kernel._ints(top), (room.dealer - seat) % 2, sum(c.points for c in room.kitty), room.defender_score), t, [len(cs) for _, cs in trick]


def positions(share, seeds=(31, 32), name="fast"):
    agent, found, rng = env.make_agent(name), [], random.Random(3)
    for seed in seeds:
        room = env.new_room("sj", seed)
        env.prepare(room, [agent] * 4)
        while room.phase == SPhase.PLAYING:
            if rng.random() < share:
                found.append(env.clone_room(room))
            env.submit(room, room.current_turn, agent.play(room, room.current_turn))
    return found


@unittest.skipIf(v14.KERNEL is None, "needs a C compiler")
class V14Test(unittest.TestCase):
    def test_c_program_plays_what_the_weights_say(self):
        w, k, kinds, compared = weights(), v14.KERNEL, set(), 0
        self.assertEqual((w["LW"].shape[1], w["AW"].shape[1]), (k.table_facts(0), k.table_facts(1)))
        for room in positions(1, range(77000, 77006)):
            seat = room.current_turn
            s, t, led = state(room, seat)
            if led and led[0] != 1:
                continue
            answer = len(led) > 0
            W, Q, group, facts = (w["AW"], w["AQ"], ANSWER_GROUP, k.table_facts(1)) if answer else (w["LW"], w["LQ"], LEAD_GROUP, k.table_facts(0))
            cards, size, kind = np.zeros((60, 40), np.int16), np.zeros(60, np.int32), np.zeros(60, np.int32)
            x = np.zeros((60, facts), np.float32)
            n = k.table_rows(*s, *(a.ctypes.data_as(ctypes.c_void_p) for a in (cards, size, kind, x)))
            score = np.array([W[c] @ f + f @ Q[group[c]] @ f for c, f in zip(kind[:n], x[:n])])
            out = (ctypes.c_short * 40)()
            m = k.table_choose(*s, out)
            chosen = next(i for i in range(n) if list(cards[i, :size[i]]) == out[:m])
            self.assertLess(score.max() - score[chosen], 1e-3)
            kinds.add((answer, int(kind[chosen])))
            compared += 1
            hand, ids = list(room.seats[seat].hand), []
            for a in out[:m]:
                c = next(c for c in hand if c.alias == t.aliases[a])
                hand.remove(c)
                ids.append(c.card_id)
            env.submit(room, seat, ids)  # raises if the play is not legal
        self.assertGreater(compared, 300)
        self.assertGreater(len(kinds), 10)

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = [(v14.clone_sj_view_for_ai(r, r.current_turn), r.current_turn) for r in positions(0.12)] * 2
        for ai in (v14, classic):
            def play(job):
                return ai.ai_sj_play(*job, math.inf, 120)

            alone = [play(j) for j in jobs]
            with ThreadPoolExecutor(6) as pool:
                self.assertEqual(list(pool.map(play, jobs)), alone)

    def test_version_12_plays_without_a_compiler(self):
        room = positions(0.12)[2]
        want = v12.ai_sj_play(room, room.current_turn, math.inf, 80)
        with mock.patch.object(v14, "KERNEL", None):
            self.assertEqual(v14.ai_sj_play(room, room.current_turn, math.inf, 80), want)

    def test_the_other_rules_playouts_are_unchanged(self):
        """sj_tables.h is compiled in only for version 14."""
        self.assertFalse(hasattr(v12.v10.KERNEL, "table_choose"))


if __name__ == "__main__":
    unittest.main()
