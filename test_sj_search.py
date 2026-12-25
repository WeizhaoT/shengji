"""V2 policy and search regressions against the server's Shengji rules."""
import math
import random
import unittest
from unittest.mock import patch

import shengji_ai as legacy
import shengji_bot as bot
from shengji_bot import search
from shengji_engine import (
    SCard, SPhase, ShengjiConfig, ShengjiRoom, build_shengji_shoe, team_of,
)


def room_with_players(decks=2):
    room = ShengjiRoom(ShengjiConfig(num_decks=decks, throw_fail_show_delay=0))
    for seat in range(4):
        room.sit_down(seat, str(seat), str(seat), f"p{seat}", seat)
    room.trump_suit, room.trump_rank, room.dealer = "H", "2", 1
    room.leader = room.current_turn = 0
    room.phase = SPhase.PLAYING
    return room


def position(aliases, kitty="5D", score=65):
    room = room_with_players()
    room.defender_score = score
    meta = legacy._card_meta_table(room.trump_suit, room.trump_rank)
    hands = []
    for i, cards in enumerate(aliases):
        hand = [SCard(i * 30 + j, a) for j, a in enumerate(cards.split())]
        room.seats[i].hand = hand
        hands.append([legacy._to_fcard(c, meta) for c in hand])
    room.kitty = [SCard(150, kitty)]
    deal = search.Deal(room, 0, hands, [legacy._to_fcard(room.kitty[0], meta)], [])
    return room, deal


class SearchTests(unittest.TestCase):
    def test_scores_match_engine_at_all_boundaries(self):
        for decks in (1, 2):
            for points in range(0, 200 * decks + 1, 5):
                room = room_with_players(decks)
                room.defender_score = points
                room.phase = SPhase.FRAME_END
                result = room.finish_frame()
                step, threshold = room.config.score_step, room.config.score_threshold
                sign = 1 if result["upgradingTeam"] == 0 else -1
                bank = 0.5 if team_of(room.dealer) == 0 else -0.5
                expected = sign * result["levelDelta"] + bank
                self.assertEqual(search.terminal_value(points, threshold, step, True), expected)
                self.assertEqual(search.terminal_value(points, threshold, step, False), -expected)

    def test_save_pair_for_last_trick_to_take_bank(self):
        # Leading the jokers leaves a single for 65 + 2*5 = 75. Saving
        # the pair for the last trick gives 65 + 4*5 = 85 instead.
        _, deal = position(["BJ BJ AS", "3S 4S 6S", "7S 8S 9S", "JS QS 3S"])
        hand = deal.start.hands[0]
        values = search.endgame_values(deal, [hand[:2], hand[2:]], math.inf)
        self.assertEqual(values, [-1.5, 0.5])
        self.assertEqual([len(h) for h in deal.start.hands], [3] * 4)

    def test_failed_throw_matches_forced_engine_play(self):
        room, deal = position(["BJ TH", "AH 3C", "3D 4D", "3S 4S"])
        hand = deal.start.hands[0]
        attempted = deal.advance(deal.start, hand)
        self.assertEqual(attempted, deal.advance(deal.start, [hand[1]]))
        ok, _, event = room.submit_play(0, [c[0] for c in hand])
        self.assertTrue(ok and event["throwFailed"])
        self.assertEqual([c.alias for c in room.lead_cards], [c[4] for c in attempted.trick[0][1]])
        self.assertEqual(attempted.points, 65)

    def test_last_trick_multipliers_against_engine(self):
        for aliases in (["BJ", "3H", "5D", "KH"],
                        ["BJ BJ", "3H 3H", "5D 4H", "KH KH"],
                        ["SJ SJ BJ BJ", "3H 3H 4H 4H", "5D 4S 6H 6H", "KH KH AH AH"]):
            room, deal = position(aliases)
            pos = deal.start
            for seat, hand in enumerate(deal.start.hands):
                self.assertTrue(room.submit_play(seat, [c[0] for c in hand])[0])
                pos = deal.advance(pos, hand)
            room.resolve_trick()
            self.assertEqual(pos.points, room.defender_score)

    def test_hidden_hand_swap_does_not_change_search(self):
        room = room_with_players()
        shoe = build_shengji_shoe(2, random.Random(42))
        for seat, player in enumerate(room.seats):
            player.hand = shoe[25 * seat:25 * (seat + 1)]
        room.kitty = shoe[-8:]
        room.buried_record = [c.alias for c in room.kitty]
        with patch.object(search, "_iteration", wraps=search._iteration) as visits:
            first = bot.ai_sj_play(room, 0, math.inf, 12)
            self.assertEqual(visits.call_count, 12)
        room.seats[1].hand, room.seats[2].hand = room.seats[2].hand, room.seats[1].hand
        room.kitty, room.seats[3].hand[:8] = room.seats[3].hand[:8], room.kitty
        room.buried_record = [c.alias for c in room.kitty]
        self.assertEqual(bot.ai_sj_play(room, 0, math.inf, 12), first)
        self.assertEqual(bot.ai_sj_play(bot.clone_sj_view_for_ai(room, 0), 0, math.inf, 12), first)
        with patch.object(search, "_iteration", side_effect=search._BudgetReached):
            self.assertEqual(bot.ai_sj_play(room, 0, math.inf, 12), bot.ai_sj_play(room, 0, 0))

    def test_weak_pair_has_no_suit_support(self):
        room = room_with_players()
        room.phase = SPhase.CALLING
        room.call_seat, room.call_strength, room.trump_suit = 1, 1, "S"
        room.seats[0].hand = [SCard(i, a) for i, a in enumerate("2C 2C BJ SJ AS KS QS 8S 6S".split())]
        self.assertEqual(legacy.ai_sj_call(room, 0), [0, 1])
        self.assertEqual(bot.ai_sj_call(room, 0), [])
