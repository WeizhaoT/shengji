"""shengji_ai_net plays like the tested agent, legally, without hidden cards or disturbing other tables, and steps aside when it does not fit."""
import copy
import math
import os
import random
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import advanced_ai
import dh_ai_net
import shengji_ai_net as net
import shengji_ai_v10 as v10
from training import env

ITERS = 120


@unittest.skipIf(net.NET is None or v10.KERNEL is None, "needs numpy and a C compiler")
class SJNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions, auto = [], env.make_agent("fast")
        for seed in (3, 4):
            room = env.new_room("sj", seed)
            assert env.prepare(room, [auto] * 4)
            for turn in range(1000):
                if room.phase.value != "PLAYING":
                    break
                if turn % 5 == 0:
                    cls.positions.append((copy.deepcopy(room), room.current_turn))
                env.submit(room, room.current_turn, auto.play(room, room.current_turn))

    def play(self, room, seat):
        return net.ai_sj_play(net.clone_sj_view_for_ai(room, seat), seat, math.inf, ITERS)

    def test_same_play_as_the_tested_agent(self):
        path = dh_ai_net.published_file("sj", "best")
        agent, differs = env.make_agent(f"blend:{path}?deals={net.DEALS}&wide=v10&iters={ITERS}"), 0
        for room, seat in self.positions:
            ids = self.play(room, seat)
            self.assertEqual(sorted(ids), sorted(agent.play(room, seat)))
            env.submit(copy.deepcopy(room), seat, ids)  # raises if illegal
            differs += sorted(ids) != sorted(v10.ai_sj_play(v10.clone_sj_view_for_ai(room, seat), seat, math.inf, ITERS))
        self.assertGreater(differs, 3)

    def test_other_hands_do_not_matter(self):
        swapped = 0
        for room, seat in self.positions[::3]:
            other = copy.deepcopy(room)
            a, b = other.seats[(seat + 1) % 4], other.seats[(seat + 2) % 4]
            if len(a.hand) != len(b.hand):
                continue
            a.hand, b.hand = b.hand, a.hand
            swapped += 1
            self.assertEqual(self.play(other, seat), self.play(room, seat))
        self.assertGreater(swapped, 3)

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = self.positions * 2
        random.Random(1).shuffle(jobs)
        alone = [self.play(*job) for job in jobs]
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(lambda job: self.play(*job), jobs)), alone)

    def test_version_10_plays_when_the_network_does_not_fit(self):
        room, seat = self.positions[4]
        view = net.clone_sj_view_for_ai(room, seat)
        want = v10.ai_sj_play(view, seat, math.inf, ITERS)
        with mock.patch.object(net, "NET", None):
            self.assertEqual(net.ai_sj_play(view, seat, math.inf, ITERS), want)
        one, auto = env.new_room("sj", 3, decks=1), env.make_agent("fast")
        self.assertTrue(env.prepare(one, [auto] * 4))
        with mock.patch.object(net.NET, "forward", side_effect=AssertionError("trained with two decks only")):
            self.assertTrue(net.ai_sj_play(net.clone_sj_view_for_ai(one, one.current_turn), one.current_turn, math.inf, ITERS))

    def test_the_game_uses_it(self):
        self.assertEqual(advanced_ai.SHENGJI_BOT_VERSION, os.getenv("SHENGJI_BOT_VERSION") or "net")
        code = ("import advanced_ai, shengji_ai_net as n, unittest.mock as m\n"
                "with m.patch.object(n, 'ai_sj_play', return_value=[7]) as f: print(advanced_ai.ai_sj_play(1, 2, 3), f.call_args.args)")
        out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "SHENGJI_BOT_VERSION": "net"}, cwd=os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.strip(), "[7] (1, 2, 3, None)")

    def test_damaged_file_is_not_used(self):
        with mock.patch.object(dh_ai_net.hashlib, "sha256") as h, self.assertLogs("shengji_ai_net", "WARNING"):
            h.return_value.hexdigest.return_value = "0"
            self.assertIsNone(net._load())


if __name__ == "__main__":
    unittest.main()
