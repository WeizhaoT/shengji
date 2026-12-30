"""dh_ai_v4: experience shifts the search as intended, every decision is legal and reads no hidden card, AIs do not disturb each other."""
import copy
import math
import os
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import advanced_ai
import best_ai
import dh_ai_net
import dh_ai_v3 as v3
import dh_ai_v4 as v4
import dh_experience
from dh_plays import legal_plays
from game_engine import Card
from test_dh_ai_net import positions
from training import env

WORLDS = 60


def table(hand, tricks, seed=1):
    """A room in the first round after the opener's: the seat to move holds `hand`, `tricks` lie on the table (nobody has shown a void)."""
    room = env.new_room("dh", seed)
    env.prepare(room, [env.make_agent("fast")] * 4)
    seat = room.current_turn
    make = lambda names, first: [Card(first + i, a[0], a[1], 0) for i, a in enumerate(names)]
    room.seats[seat].hand = make(hand, 1000)
    n = len(tricks)
    room.current_trick = [((seat - n + i) % 4, make(cards, 2000 + 10 * i)) for i, cards in enumerate(tricks)]
    return room, seat


def off(hand, tricks, plays):
    room, seat = table(hand, tricks)
    cards = room.seats[seat].hand
    return dh_experience.penalties(room, seat, [[next(c for c in cards if c.alias[:2] == a) for a in p] for p in plays])


class ExperienceTest(unittest.TestCase):
    def test_third_seat_does_not_beat_a_queen_of_diamonds(self):
        self.assertEqual(off(["KD", "AD", "5D"], [["6D"], ["QD"]], [["KD"], ["AD"], ["5D"]]), [22, 22, 0])

    def test_high_diamonds_are_not_led_or_played_early_while_the_sheep_is_out(self):
        self.assertEqual(off(["KD", "5D", "7C"], [], [["KD"], ["5D"], ["7C"]]), [22, 0, 0])
        self.assertEqual(off(["KD", "5D"], [["6D"]], [["KD"], ["5D"]]), [22, 0])

    def test_hearts_are_ducked_with_the_highest_card_that_ducks(self):
        self.assertEqual(off(["AH", "8H", "3H"], [["9H"]], [["AH"], ["8H"], ["3H"]]), [35, 0, 22])

    def test_the_pig_goes_to_the_winner_and_away_when_free(self):
        self.assertEqual(off(["QS", "4S"], [["5S"], ["AS"]], [["QS"], ["4S"]]), [0, 22])
        self.assertEqual(off(["QS", "AH", "JD"], [["5C"]], [["QS"], ["AH"], ["JD"]]), [0, 22, 32])

    def test_nothing_to_choose_no_penalty(self):
        self.assertEqual(off(["KD"], [["6D"], ["QD"]], [["KD"]]), [0])
        self.assertEqual(off(["KD", "AD"], [["6D"], ["QD"]], [["KD"], ["AD"]]), [0, 0])


@unittest.skipIf(v3.KERNEL is None, "needs a C compiler")
class DHV4Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions = [p for seed in (7, 8, 9) for p in positions(seed)]

    def test_human_network_scores_exactly_the_legal_plays(self):
        compared = 0
        for room, seat in self.positions:
            plays = legal_plays(room, seat)
            if len(plays) < 2 or max(map(len, plays)) > 2:
                continue
            known = v3.network_scores(room, seat, v4.NETS[1])
            self.assertEqual(set(known), {v3.faces(map(v3._code, p)) for p in plays})
            ids, value = v3.network_play(room, seat, v4.NETS[1])
            code = {c.card_id: v3._code(c) for c in room.seats[seat].hand}
            self.assertAlmostEqual(known[v3.faces(code[i] for i in ids)], value, places=4)
            self.assertAlmostEqual(max(known.values()), value, places=4)
            compared += 1
        self.assertGreater(compared, 40)

    def test_prior_only_shifts_the_results(self):
        for room, seat in self.positions[::5]:
            plays, plain = v3.score_plays(room, seat, 80, race=False, net=v4.NETS[0])
            _, moved = v3.score_plays(room, seat, 80, race=False, net=v4.NETS[0], prior=v4.experience)
            if len(plays) > 1:
                for x, y, e in zip(plain, moved, v4.experience(room, seat, plays)):
                    self.assertAlmostEqual(y - x, e, places=6)
                    self.assertGreaterEqual(e, v4.TAU * v4.UNLIKELY - 200)
                    self.assertLessEqual(e, 0)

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
            self.assertEqual(v4.ai_dh_play(other, seat, WORLDS), v4.ai_dh_play(room, seat, WORLDS))
        self.assertGreater(changed, 10)

    def test_ais_thinking_together_do_not_disturb_each_other(self):
        jobs = self.positions[::2] * 2
        random.Random(1).shuffle(jobs)
        alone = [v4.ai_dh_play(room, seat, WORLDS) for room, seat in jobs]
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(lambda job: v4.ai_dh_play(*job, WORLDS), jobs)), alone)

    def test_passing_and_exposing_read_only_the_own_hand(self):
        found = {}

        class Agent(env.FastAgent):
            def trade(self, room, seat):
                return self.check("trade", v4.ai_dh_trade, room, seat) or super().trade(room, seat)

            def expose(self, room, seat):
                return self.check("expose", v4.ai_dh_expose, room, seat)

            def check(self, name, decide, room, seat):
                if name in found:
                    return []
                other = copy.deepcopy(room)
                a, b = other.seats[(seat + 1) % 4], other.seats[(seat + 2) % 4]
                a.hand, b.hand = b.hand, a.hand
                found[name] = ids = decide(room, seat)
                case.assertEqual(ids, decide(other, seat))
                hand = {c.card_id: c for c in room.seats[seat].hand}
                case.assertTrue(set(ids) <= set(hand) and len(set(ids)) == len(ids))
                case.assertTrue(len(ids) == 3 if name == "trade" else all(hand[i].is_exposable for i in ids))
                return ids

        case = self
        room = env.new_room("dh", 5)
        self.assertTrue(env.prepare(room, [Agent()] * 4))
        self.assertIn("expose", found)

    def test_best_ai_and_the_game_use_it(self):
        if not os.getenv("DH_BOT_VERSION"):
            self.assertEqual(advanced_ai.DH_BOT_VERSION, "v4")
        agent = best_ai.load("dh", worlds=WORLDS)
        for room, seat in self.positions[::4]:
            want = v4.ai_dh_play(room, seat, WORLDS)
            self.assertEqual(agent.play(room, seat), want)
            with mock.patch.object(advanced_ai, "DH_BOT_VERSION", "v4"):
                self.assertEqual(advanced_ai.ai_dh_play(room, seat, WORLDS), want)
        room = env.new_room("dh", 5)
        with mock.patch.object(advanced_ai, "DH_BOT_VERSION", "v4"):
            for name in ("ai_dh_trade", "ai_dh_expose"):
                with mock.patch.object(v4, name, return_value=[name]):
                    self.assertEqual(getattr(advanced_ai, name)(room, 0), [name])

    def test_version_3_decides_when_the_networks_do_not_fit(self):
        room, seat = self.positions[3]
        with mock.patch.object(v4, "NETS", None):
            self.assertEqual(v4.ai_dh_play(room, seat, WORLDS), v3.ai_dh_play(room, seat, WORLDS))
        one = env.new_room("dh", 3, decks=1)
        env.prepare(one, [env.make_agent("fast")] * 4)
        self.assertEqual(v4.ai_dh_play(one, one.current_turn), v3.ai_dh_play(one, one.current_turn))

    def test_damaged_file_is_not_used(self):
        with mock.patch.object(dh_ai_net.hashlib, "sha256") as h, self.assertLogs("dh_ai_v4", "WARNING"):
            h.return_value.hexdigest.return_value = "0"
            self.assertIsNone(v4._load())


if __name__ == "__main__":
    unittest.main()
