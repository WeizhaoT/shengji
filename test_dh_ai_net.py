"""dh_ai_net: same plays as the tested network agent, no hidden cards, and nothing shared between AIs at work."""
import copy
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import advanced_ai
import dh_ai_net
import dh_ai_v2
from training import env

WORLDS = 60


def positions(seed: int, every: int = 5) -> list:
    """(room, seat) at every n-th move of one frame."""
    room, fast, found = env.new_room("dh", seed), [env.make_agent("fast")] * 4, []
    env.prepare(room, fast)

    def keep(room, seat, ids):
        keep.n += 1
        if keep.n % every == 0:
            found.append((copy.deepcopy(room), seat))
    keep.n = 0
    env.play_out(room, fast, on_turn=keep)
    return found


class DHNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions = [p for seed in (7, 8, 9) for p in positions(seed)]

    def test_plays_like_the_tested_agent(self):
        self.assertIsNotNone(dh_ai_net.NET)
        agent = env.make_agent(env.expand("@dh_previous") + f"&worlds={WORLDS}")
        for room, seat in self.positions:
            self.assertEqual(dh_ai_net.ai_dh_play(room, seat, WORLDS), agent.play(room, seat))  # the agent is given the whole room

    def test_the_game_can_use_it(self):
        for room, seat in self.positions[::3]:
            with mock.patch.object(advanced_ai, "DH_BOT_VERSION", "net"):
                self.assertEqual(advanced_ai.ai_dh_play(room, seat, 60), dh_ai_net.ai_dh_play(room, seat, 60))

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = self.positions * 3
        random.Random(1).shuffle(jobs)  # different tables, seats and moments, eight at a time
        alone = [dh_ai_net.ai_dh_play(room, seat, WORLDS) for room, seat in jobs]
        before = [repr([s.hand for s in room.seats]) + repr(room.current_trick) for room, _ in jobs]
        with ThreadPoolExecutor(8) as pool:
            together = list(pool.map(lambda job: dh_ai_net.ai_dh_play(*job, WORLDS), jobs))
        self.assertEqual(together, alone)
        self.assertEqual([repr([s.hand for s in room.seats]) + repr(room.current_trick) for room, _ in jobs], before)
        self.assertFalse(any(w.flags.writeable for w in dh_ai_net.NET.w.values()))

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
            self.assertEqual(dh_ai_net.ai_dh_play(other, seat, WORLDS), dh_ai_net.ai_dh_play(room, seat, WORLDS))
        self.assertGreater(changed, 20)

    def test_search_plays_alone_when_the_network_does_not_fit(self):
        room, seat = self.positions[3]
        with mock.patch.object(dh_ai_net, "NET", None):
            self.assertEqual(dh_ai_net.ai_dh_play(room, seat, WORLDS), dh_ai_v2.ai_dh_play(room, seat, WORLDS))
        one = env.new_room("dh", 3, decks=1)
        env.prepare(one, [env.make_agent("fast")] * 4)
        with mock.patch.object(dh_ai_net.NET, "forward", side_effect=AssertionError("trained with two decks only")):
            self.assertTrue(dh_ai_net.ai_dh_play(one, one.current_turn, WORLDS))

    def test_damaged_file_is_not_used(self):
        with mock.patch.object(dh_ai_net.hashlib, "sha256") as h, self.assertLogs("dh_ai_net", "WARNING"):
            h.return_value.hexdigest.return_value = "0"
            self.assertIsNone(dh_ai_net._load())


if __name__ == "__main__":
    unittest.main()
