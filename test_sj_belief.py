"""Regression tests for the v2 Shengji hidden-hand model."""
from collections import Counter
import random
import unittest

import shengji_ai_v4 as v4
from shengji_ai import _card_meta_table, _ES_TO_INT, clone_sj_view_for_ai
from shengji_bot.belief import _build_belief_context, _sample_world_bayesian, _sj_sample_worlds
from shengji_engine import SCard, ShengjiConfig, ShengjiRoom, build_shengji_shoe, effective_suit


def _room(decks=2):
    room = ShengjiRoom(ShengjiConfig(num_decks=decks))
    room.trump_suit, room.trump_rank, room.dealer = "H", "2", 0
    shoe = build_shengji_shoe(decks, random.Random(42))
    n = (len(shoe) - room.config.kitty_size) // 4
    for s in range(4):
        room.sit_down(s, f"id{s}", f"token{s}", f"Player{s}", s)
        room.seats[s].hand = shoe[n * s:n * (s + 1)]
    room.buried_record = [c.alias for c in shoe[n * 4:]]
    return room


class TestBelief(unittest.TestCase):
    def test_no_invalid_void_allocations(self):
        # The only possible allocation gives both spades to seat 1.
        ctx = dict(
            my_seat=0, partner=2, others=[1, 2, 3], target_sizes={1: 2, 2: 2, 3: 2},
            hard_voids=[set(), {_ES_TO_INT["C"]}, set(), set()],
            signals={}, short_trump_seats=set(), called_seats=set(),
            meta=_card_meta_table("H", "2"), kitty_need=0,
            rem_aliases="3C 4C 6C 7C 3S 4S".split(), fixed={1: [], 2: [], 3: []},
            my_hand_fc=[], hide_kitty=False, buried_fc=[],
        )
        rng = random.Random(42)
        for _ in range(1000):
            hands, _ = _sample_world_bayesian(ctx, rng)
            self.assertCountEqual([c[4] for c in hands[1]], ["3S", "4S"])
        ctx["hard_voids"][2].add(_ES_TO_INT["C"])
        with self.assertRaises(ValueError):
            _sample_world_bayesian(ctx, rng)

    def test_conservation_and_fairness(self):
        for decks in (1, 2):
            room = _room(decks)
            full = Counter(c.alias for c in build_shengji_shoe(decks))
            for seat in range(4):
                view = clone_sj_view_for_ai(room, seat)
                worlds = _sj_sample_worlds(room, seat, 10)
                self.assertEqual(worlds, _sj_sample_worlds(view, seat, 10))
                for hands, kitty in worlds:
                    self.assertEqual([len(h) for h in hands.values()],
                                     [len(s.hand) for s in room.seats])
                    self.assertEqual(len(kitty), room.config.kitty_size)
                    self.assertEqual(hands[seat], room.seats[seat].hand)
                    if seat == room.dealer:
                        self.assertEqual([c.alias for c in kitty], room.buried_record)
                    cards = [c for hand in hands.values() for c in hand] + kitty
                    self.assertEqual(Counter(c.alias for c in cards), full)
                    self.assertEqual(len({c.card_id for c in cards}), len(cards))

    def test_reinforcement_and_dealer_burial(self):
        room = _room()
        # Both exposed 2S copies are unknown to the observer. Re-showing
        # the first one during reinforcement cannot create a third copy.
        observer = next(s for s in (1, 2, 3)
                        if all(c.alias != "2S" for c in room.seats[s].hand))
        caller = next(s for s in (1, 2, 3) if s != observer)
        room.call_history = [
            {"seat": caller, "aliases": ["2S"]},
            {"seat": caller, "aliases": ["2S", "2S"]},
        ]
        for hands, _ in _sj_sample_worlds(room, observer, 10):
            self.assertEqual(sum(c.alias == "2S" for c in hands[caller]), 2)
        for event in room.call_history:
            event["seat"] = room.dealer
        room.seat_voids[room.dealer].add("TRUMP")
        for hands, kitty in _sj_sample_worlds(room, observer, 10):
            self.assertEqual(sum(c.alias == "2S" for c in kitty), 2)
            self.assertTrue(all(c.alias != "2S" for c in hands[room.dealer]))

    def test_cannot_reconstruct_tractor_after_missing_one(self):
        room = _room()
        room.seats[0].hand = [SCard(1, "AD")]
        room.buried_record = []
        room.trick_history = [{"leader": 0, "leadSuit": "S", "winner": 0, "plays": [
            {"seat": 0, "cards": "JS JS QS QS".split()},
            {"seat": 1, "cards": "3S 3S 7S 7S".split()},
            {"seat": 2, "cards": "4C 5C 6C 7C".split()},
            {"seat": 3, "cards": "3D 4D 6D 7D".split()},
        ]}]
        # A later 4S proves that another 4S cannot still be held. They
        # would have had to answer with 33 44 instead of two loose pairs.
        room.current_trick = [(0, [SCard(100, "AS")]), (1, [SCard(101, "4S")])]
        room.lead_cards = room.current_trick[0][1]
        ctx = _build_belief_context(room, 0, _card_meta_table("H", "2"))
        rng = random.Random(123)
        for _ in range(50):
            hands, _ = _sample_world_bayesian(ctx, rng)
            self.assertNotIn("4S", [c[4] for c in hands[1]])

    def test_current_trick_inference_beats_signals(self):
        room = _room()
        # A deliberately partial scenario, like the historical AI tests.
        room.trick_history = [{"leader": 0, "leadSuit": "C", "winner": 0, "plays": [
            {"seat": 0, "cards": ["AC"]}, {"seat": 1, "cards": ["5C"]},
            {"seat": 2, "cards": ["4C"]}, {"seat": 3, "cards": ["8C"]},
        ]}]
        room.lead_cards = [SCard(100, "KC"), SCard(101, "KC")]
        room.current_trick = [
            (0, room.lead_cards),
            (1, [SCard(102, "6C"), SCard(103, "7C")]),
            (2, [SCard(104, "8D"), SCard(105, "9D")]),
        ]
        room.seats[0].hand = [SCard(1, "AD")]
        room.buried_record = []
        ctx = _build_belief_context(room, 0, _card_meta_table("H", "2"))
        self.assertTrue(ctx["partial"])
        self.assertGreater(ctx["signals"]["C"], 0)
        rng = random.Random(13)
        for _ in range(100):
            hands, _ = _sample_world_bayesian(ctx, rng)
            clubs = [c[4] for c in hands[1] if c[4].endswith("C") and c[4] != "2C"]
            self.assertEqual(len(set(clubs)), len(clubs))
            self.assertFalse({"6C", "7C"} & set(clubs))
            self.assertFalse(any(c[1] == _ES_TO_INT["C"] for c in hands[2]))


class TestIntegerSampler(unittest.TestCase):
    def test_v4_to_v7_respect_each_known_void(self):
        """v4-v7 share this sampler; clubs and diamonds must mean the same as in the belief model."""
        for void in ("C", "D", "S"):
            room = _room()
            keep = [c for c in room.seats[1].hand if effective_suit(c, "H", "2") != void]
            for seat in room.seats:
                seat.hand = seat.hand[:len(keep)]
            room.seats[1].hand = keep
            played = Counter(c.alias for c in build_shengji_shoe(2))
            for cards in [[c.alias for c in s.hand] for s in room.seats] + [room.buried_record]:
                played.subtract(cards)
            room.trick_history = [{"leader": 0, "winner": 0, "leadSuit": None,
                                   "plays": [{"seat": 0, "cards": list(played.elements())}]}]
            room.seat_voids[1].add(void)
            ctx = _build_belief_context(room, 2, _card_meta_table("H", "2"))
            aliases, a_to_i, a_es, *_ = v4._build_alias_tables("H", "2")
            mask = sum(1 << e for e in ctx["hard_voids"][1])
            self.assertEqual({a for a, i in a_to_i.items() if mask >> a_es[i] & 1},
                             {a for a in aliases if effective_suit(SCard(0, a), "H", "2") == void})
            plan, checks = v4._prepare_plan_i(ctx, a_to_i, a_es)
            rng = random.Random(7)
            for _ in range(50):
                hands, _ = v4._sample_world_fast_i(ctx, plan, checks, aliases, rng, "H", "2", a_es)
                self.assertFalse(any(mask >> a_es[i] & 1 for i in hands[1]))


if __name__ == "__main__":
    unittest.main()
