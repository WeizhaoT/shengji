"""sj_plays: every play is legal, nothing of version 8's list is lost, short choices are complete, and version 9 searches the list."""
import itertools
import random
import unittest
from unittest import mock

import shengji_ai_v8 as v8
import shengji_ai_v9 as v9
import sj_plays
from shengji_engine import SCard, effective_suit, validate_shengji_follow
from training import env
from training.scored_search import ScoredSearch


def names(play):
    return tuple(sorted(c.alias for c in play))


class SJPlaysTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions, rng = [], random.Random(2)
        agent = env.make_agent("fast")
        for seed in range(5):
            room = env.new_room("sj", 60 + seed)
            env.prepare(room, [agent] * 4)
            while room.phase.value == "PLAYING":
                seat = room.current_turn
                view = v8.clone_sj_view_for_ai(room, seat)
                cls.positions.append((view, seat))
                lead = not room.lead_cards and rng.random() < 0.5  # leads other than the rule's, so that pairs and throws occur
                ids = [c.card_id for c in rng.choice(sj_plays.legal_plays(view, seat))] if lead else agent.play(room, seat)
                env.submit(room, seat, ids)

    def test_every_play_is_legal_and_nothing_is_lost(self):
        kinds, wider = set(), 0
        for room, seat in self.positions:
            hand, lead, ts, tr = room.seats[seat].hand, room.lead_cards, room.trump_suit, room.trump_rank
            own = v8._sj_follow_candidates_v2(room, seat) if lead else v8._sj_lead_candidates(room, seat)
            plays = sj_plays.legal_plays(room, seat)
            found, ids = [names(p) for p in plays], {c.card_id for c in hand}
            self.assertEqual(len(found), len(set(found)))
            self.assertLessEqual({names(p) for p in own}, set(found))
            self.assertLess(len(found), 120)
            wider += len(found) > len(own)
            for p in plays:
                self.assertTrue({c.card_id for c in p} <= ids and len({c.card_id for c in p}) == len(p))
                if lead:
                    self.assertIsNone(validate_shengji_follow(hand, p, lead, ts, tr))
                else:
                    self.assertEqual(len({effective_suit(c, ts, tr) for c in p}), 1)
            n = len(lead)
            if n == 0:
                self.assertLessEqual({(c.alias,) for c in hand}, set(found))  # any card may be led
            elif len(hand) <= 9 or n == 1:
                legal = {names(p) for p in itertools.combinations(hand, n) if validate_shengji_follow(hand, list(p), lead, ts, tr) is None}
                if len(legal) <= sj_plays.MOST:
                    self.assertEqual(set(found), legal)
            kinds.add(min(n, 3))
        self.assertEqual(kinds, {0, 1, 2, 3})
        self.assertGreater(wider, len(self.positions) // 4)

    def test_longer_list_of_version_10(self):
        """more=True only adds: throws that usually stand, and planned answers to three or more cards."""
        added = {"lead": 0, "answer": 0}
        for room, seat in self.positions:
            hand, lead, ts, tr = room.seats[seat].hand, room.lead_cards, room.trump_suit, room.trump_rank
            old, new = ([names(p) for p in sj_plays.legal_plays(room, seat, more)] for more in (False, True))
            self.assertEqual(new[:len(old)], old)
            self.assertEqual(len(new), len(set(new)))
            for p in sj_plays.legal_plays(room, seat, True)[len(old):]:
                added["answer" if lead else "lead"] += 1
                if lead:
                    self.assertIsNone(validate_shengji_follow(hand, p, lead, ts, tr))
                else:
                    self.assertGreater(len(p), 1)
                    self.assertEqual(len({effective_suit(c, ts, tr) for c in p}), 1)
        self.assertTrue(all(added.values()), added)

    def test_training_tools_search_the_list_of_version_10(self):
        """wide="v10" once took version 10's rule but version 9's plays: a network was then compared at a disadvantage."""
        search = ScoredSearch("sj", wide="v10")
        for room, seat in self.positions[::6]:
            new = [names(p) for p in sj_plays.legal_plays(room, seat, True)]
            self.assertEqual([names(p) for p in env.candidates(room, seat, wide="v10")], new)
            _, found = search(room, seat, iters=8, race=False)
            if len(new) > 1:
                self.assertLessEqual(set(new), {names(p) for p, _ in found})  # the search adds the rest in the last three tricks

    def test_longer_list_survives_a_failed_deal(self):
        room, seat = next((r, s) for r, s in self.positions if not r.lead_cards and len(r.seats[s].hand) > 15)
        with mock.patch.object(v8, "_sj_sample_worlds", side_effect=ValueError):
            self.assertEqual([names(p) for p in sj_plays.legal_plays(room, seat, True)], [names(p) for p in sj_plays.legal_plays(room, seat)])

    def test_same_position_same_list(self):
        for room, seat in self.positions[::4]:
            self.assertEqual([names(p) for p in sj_plays.legal_plays(room, seat)], [names(p) for p in sj_plays.legal_plays(room, seat)])

    def test_version_9_searches_the_list_and_version_8_its_own(self):
        room, seat = next((r, s) for r, s in self.positions if not r.lead_cards and len(r.seats[s].hand) > 15)
        for version, wide in ((v9, True), (v8, False)):
            scores = []
            version.ai_sj_play(room, seat, time_budget_s=60, max_iters=40, race_z=1e9, scores=scores)
            want = sj_plays.legal_plays(room, seat) if wide else v8._sj_lead_candidates(room, seat)
            self.assertEqual({names(p) for p, _ in scores}, {names(p) for p in want})


if __name__ == "__main__":
    unittest.main()
