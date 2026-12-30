"""dh_plays: every legal play is offered, large choices are cut down sensibly, and the AIs in the game use the list."""
import itertools
import random
import unittest
from unittest import mock

import dh_ai_net
import dh_ai_v2
import dh_ai_v3
import dh_plays
from game_engine import ERR_NORMAL, Card, validate_play
from training import env

# A real hand (2026-12-29): a pair of 9S led, 6S 8S and KS AS played, the last seat to play held both the king and a pig.
LAST_SEAT = "8C JC AC 2S 4S 7S JS QS KS 3H 3H 4H 7H 8H JH QH AH"
TRICK = {1: "9S 9S", 2: "6S 8S", 3: "KS AS"}


def names(play):
    return tuple(sorted(c.alias for c in play))


def cards(text, first_id):
    return [Card(first_id + i, a[0], a[1], 0) for i, a in enumerate(text.split())]


class DHPlaysTest(unittest.TestCase):
    def test_every_legal_play_is_offered(self):
        answers = cut = 0
        rng = random.Random(1)
        for seed in range(6):
            room = env.new_room("dh", 40 + seed)
            env.prepare(room, [env.make_agent("fast")] * 4)
            while room.phase.value == "PLAYING":
                seat, hand, lead = room.current_turn, room.seats[room.current_turn].hand, room.lead_cards
                sweep = not lead and len(dh_plays.legal_plays(room, seat)[0]) > 2  # a whole suit nobody else holds, led at once
                if len(lead) < 3 and len(hand) > 2 and not sweep:
                    found = [names(p) for p in dh_plays.legal_plays(room, seat)]
                    legal = {names(p) for n in ((len(lead),) if lead else (1, 2)) for p in itertools.combinations(hand, n)
                             if validate_play(hand, list(p), lead, room.first_round) == ERR_NORMAL}
                    self.assertEqual(len(found), len(set(found)))
                    self.assertLessEqual(set(found), legal)
                    if len(lead) == 2:
                        answers += 1
                    if len(legal) <= dh_plays.MOST:
                        self.assertEqual(set(found), legal)
                    else:
                        cut += 1
                        self.assertLess(len(found), 100)
                        held = {c.alias for c in hand}
                        for card in held & {"QS", "AH", "TC"}:  # what one may want to get rid of is still there
                            self.assertTrue(any(card in p for p in found), (card, sorted(held)))
                env.submit(room, seat, [c.card_id for c in rng.choice(dh_plays.legal_plays(room, seat))])
        self.assertGreater(answers, 20)
        self.assertGreater(cut, 0)

    def last_seat(self):
        room = env.new_room("dh", 1)
        env.prepare(room, [env.make_agent("fast")] * 4)
        deck = [f"{r}{s}" for s in "CDSH" for r in "23456789TJQKA"] * 2
        mine, trick = cards(LAST_SEAT, 1000), {s: cards(t, 2000 + 10 * s) for s, t in TRICK.items()}
        for c in mine + sum(trick.values(), []):
            deck.remove(c.alias)
        random.Random(3).shuffle(deck)
        for s in range(4):
            hand = mine if s == 0 else [Card(3000 + 100 * s + i, a[0], a[1], 0) for i, a in enumerate(deck[(s - 1) * 15:s * 15])]
            room.seats[s].hand, room.seats[s].assets = hand, []
        rest = deck[45:]
        room.trick_history = [{"leader": 0, "winner": 0, "leadSuit": None, "plays": [
            {"seat": s, "cards": rest[s::4]} for s in range(4)]}]
        room.current_trick, room.lead_cards, room.first_round = list(trick.items()), trick[1], False
        room.leader, room.current_turn = 1, 0
        return room

    def test_the_pig_can_go_with_a_high_card(self):
        found = {names(p) for p in dh_plays.legal_plays(self.last_seat(), 0)}
        self.assertLessEqual({("KS", "QS"), ("JS", "QS"), ("7S", "QS"), ("4S", "QS"), ("2S", "QS")}, found)
        self.assertEqual(len(found), 15)

    def test_the_ais_in_the_game_compare_them(self):
        room = self.last_seat()
        plays, _ = dh_ai_v3.score_plays(room, 0, 40)
        self.assertIn(("KS", "QS"), {names(p) for p in plays})
        with mock.patch.object(dh_ai_v2, "score_plays", wraps=dh_ai_v2.score_plays) as search:
            dh_ai_net.ai_dh_play(room, 0, 40)
        self.assertIn(("KS", "QS"), {names(p) for p in search.call_args.kwargs["plays"]})


if __name__ == "__main__":
    unittest.main()
