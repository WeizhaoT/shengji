"""Regression and consistency tests for Shengji V2's real and simulated moves."""
import random
import unittest
from itertools import combinations

from shengji_ai import _card_meta_table, _to_fcard
from shengji_bot.moves import (
    _cards, _fast_tree_cands, _rollout_pick_v2, _sj_follow_candidates_v2,
    _sj_lead_candidates, endgame_moves,
)
from shengji_engine import (
    SCard, SPhase, ShengjiConfig, ShengjiRoom, build_shengji_shoe,
    decompose_same_suit, effective_suit, is_single_suit,
    sort_shengji_hand, validate_shengji_follow,
)


def _room(hand, lead, ts="H", tr="2"):
    r = ShengjiRoom(ShengjiConfig())
    for seat in range(4):
        r.sit_down(seat, f"p{seat}", f"t{seat}", f"Player{seat}", seat)
    r.trump_suit, r.trump_rank = ts, tr
    r.phase = SPhase.PLAYING
    r.leader, r.current_turn, r.dealer = 0, 1, 0
    r.lead_cards = lead
    r.current_trick = [(0, lead)] if lead else []
    r.seats[1].hand = sort_shengji_hand(hand, ts, tr)
    return r


def _hand(aliases, offset=0):
    return [SCard(i, alias) for i, alias in enumerate(aliases.split(), offset)]


def _fast(room):
    table = _card_meta_table(room.trump_suit, room.trump_rank)
    return ([_to_fcard(c, table) for c in row] for row in (room.seats[1].hand, room.lead_cards))


class MoveTests(unittest.TestCase):
    def check_follows(self, room):
        hand, lead = _fast(room)
        ts, tr = room.trump_suit, room.trump_rank
        tree = _fast_tree_cands(hand, lead, ts, tr)
        root = _sj_follow_candidates_v2(room, 1)
        rollout = _rollout_pick_v2(hand, lead, [(0, lead)], 1, 0, ts, tr, [set() for _ in range(4)])
        self.assertTrue(root and tree and rollout)
        cards = room.seats[1].hand
        for move in root + [_cards(cs) for cs in tree] + [_cards(rollout)]:
            self.assertEqual(len(set(c.card_id for c in move)), len(lead))
            self.assertTrue(all(c in cards for c in move))
            self.assertIsNone(validate_shengji_follow(cards, move, room.lead_cards, ts, tr),
                              (ts, tr, room.lead_cards, cards, move))

    def test_middle_tractor(self):
        room = _room(_hand("3S 3S 6S 6S 7S 7S 9S 9S"), _hand("JS JS QS QS", 100))
        self.check_follows(room)
        options = _sj_follow_candidates_v2(room, 1)
        self.assertEqual(len(options), 1)
        ok, err, _ = room.submit_play(1, [c.card_id for c in options[0]])
        self.assertTrue(ok, err)

    def test_shape_cases(self):
        # Skipped level, equal secondary level ranks, tractor plus pair,
        # short suit, and complete void with a matching trump cut.
        for hand, lead, ts, tr in [
            ("4S 4S 6S 6S 8S 8S AS AS", "JS JS QS QS", "H", "7"),
            ("7S 7C 7D 7D BJ 3H", "AH AH", "H", "7"),
            ("2D 2D 2C 2C SJ SJ BJ BJ AS", "2H 2H 2S 2S", "NT", "2"),
            ("3S 3S 6S 6S 7S 7S 9S 9S TS TS KS", "JS JS QS QS AS AS", "H", "2"),
            ("4S 4S 8S 9D 9C 3H 3H", "JS JS QS QS", "H", "2"),
            ("4H 4H 6H 6H 7H 7H 9H 9H", "JS JS QS QS", "H", "2"),
        ]:
            with self.subTest(hand=hand, lead=lead):
                self.check_follows(_room(_hand(hand), _hand(lead, 100), ts, tr))

    def test_no_wasted_equal_control(self):
        for hand, lead in [("AH KH TH 7H 4H", "AH"), ("2C AD KD TD 6D", "2C")]:
            room = _room(_hand(hand), _hand(lead, 100), "D")
            moves = _sj_follow_candidates_v2(room, 1)
            self.assertTrue(moves)
            self.assertNotIn(lead, [move[0].alias for move in moves])

    def test_tractor_leads_and_pair_cuts(self):
        room = _room(_hand("6S 6S 7S 7S 8D"), [])
        room.seat_voids[0].add("S")
        self.assertIn(4, [len(m) for m in _sj_lead_candidates(room, 1)])
        hand, _ = _fast(room)
        self.assertIn(4, [len(m) for m in _fast_tree_cands(hand, [], "H", "2")])
        rollout = _rollout_pick_v2(hand, [], [], 1, 0, "H", "2", [set() for _ in range(4)])
        self.assertEqual(decompose_same_suit(_cards(rollout), "H", "2")[0].kind, "tractor")
        room = _room(_hand("3C 6H 6H 4D"), _hand("KS KS", 100))
        hand, lead = _fast(room)
        rollout = _rollout_pick_v2(hand, lead, [(0, lead)], 1, 0, "H", "2", [set() for _ in range(4)])
        self.assertEqual([c[4] for c in rollout], ["6H", "6H"])

    def test_partner_pair_wins_without_spending_trumps(self):
        room = _room(_hand("3H 3H 6C 8D KC TD"), _hand("4S 4S", 100))
        hand, lead = _fast(room)
        meta = _card_meta_table("H", "2")
        trick = [(0, lead), (1, [_to_fcard(c, meta) for c in _hand("AS AS", 102)]),
                 (2, [_to_fcard(c, meta) for c in _hand("5S 5S", 104)])]
        rollout = _rollout_pick_v2(hand, lead, trick, 3, 0, "H", "2", [set() for _ in range(4)])
        self.assertEqual({c[4] for c in rollout}, {"KC", "TD"})

    def test_no_loose_trump_cut_against_pair(self):
        room = _room(_hand("3H 4H 6C 8D"), _hand("4S 4S", 100))
        for move in _sj_follow_candidates_v2(room, 1):
            self.assertFalse(any(c.suit == "H" for c in move))

    def test_endgame_deduplicates_but_keeps_throws(self):
        room = _room(_hand("6S 6S 7S 7S 8D"), [])
        hand, _ = _fast(room)
        for led in ("", "AS", "AS AS", "3S 3S 4S 4S"):
            lead = _hand(led, 100)
            options = endgame_moves(hand, [_to_fcard(c, _card_meta_table("H", "2")) for c in lead], "H", "2")
            expected = set()
            for n in range(1, len(hand) + 1):
                for move in combinations(room.seats[1].hand, n):
                    if (is_single_suit(move, "H", "2") if not lead else
                            validate_shengji_follow(room.seats[1].hand, move, lead, "H", "2") is None):
                        expected.add(tuple(sorted(c.alias for c in move)))
            self.assertEqual({tuple(sorted(c[4] for c in m)) for m in options}, expected)
            self.assertEqual(len(options), len(expected))

    def test_seeded_follows_against_engine(self):
        rng = random.Random(142)
        for _ in range(300):
            ts = rng.choice(["H", "NT", "S"])
            tr = rng.choice(["2", "5", "7", "T", "A"])
            shoe = build_shengji_shoe(2, rng)
            led_suit = effective_suit(shoe[0], ts, tr)
            group = [c for c in shoe if effective_suit(c, ts, tr) == led_suit]
            n = rng.randint(1, 8)
            lead = group[:n]
            forced = rng.randint(0, min(12, len(group) - n))
            hand = group[n:n + forced]
            remainder = [c for c in shoe if effective_suit(c, ts, tr) != led_suit]
            hand.extend(remainder[:rng.randint(max(0, n - forced), 25 - forced)])
            self.check_follows(_room(hand, lead, ts, tr))


if __name__ == "__main__":
    unittest.main()
