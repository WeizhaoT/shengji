"""Regression and consistency tests for Shengji V2's real and simulated moves."""
import random
import unittest
from itertools import combinations

import shengji_ai as v1
import shengji_ai_v4 as v4
import shengji_ai_v6 as v6
from shengji_ai import _card_meta_table, _to_fcard
from shengji_bot.moves import (
    _cards, _fast_tree_cands, _rollout_pick_v2, _sj_follow_candidates_v2,
    _sj_lead_candidates, endgame_moves,
)
from shengji_engine import (
    SCard, SPhase, ShengjiConfig, ShengjiRoom, build_shengji_shoe,
    build_legal_follow, decompose_same_suit, effective_suit, is_single_suit,
    resolve_shengji_trick, sort_shengji_hand, validate_shengji_follow,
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


def _pairs_of(ranks, suit, offset=0):
    return [SCard(offset + i, r + suit) for i, r in enumerate(r for r in ranks for _ in range(2))]


def _simulated_follows(room):
    """Every follow the integer simulation shared by v4-v7 can produce here."""
    ts, tr = room.trump_suit, room.trump_rank
    aliases, a_to_i, es, order, pts, joker, _, ace = v4._build_alias_tables(ts, tr)
    hand = sorted(a_to_i[c.alias] for c in room.seats[1].hand)
    lead = sorted(a_to_i[c.alias] for c in room.lead_cards)
    trick, voids = [(0, lead)], [0] * 4
    moves = v4._fast_tree_cands_i(hand, lead, es, order, pts, joker, ace)
    moves.append(v4._rollout_pick_i(hand, lead, trick, 1, 0, voids, es, order, pts, joker, ace, ts, tr, aliases, 0))
    moves.append(v6._rollout_pick_v6(
        hand, lead, trick, 1, 0, voids, [15] * 5, es, order, pts, joker, ace, ts, tr, aliases, 0))
    out = []
    for move in moves:
        pool = list(room.seats[1].hand)
        cards = []
        for ai in move:
            card = next(c for c in pool if c.alias == aliases[ai])
            pool.remove(card)
            cards.append(card)
        out.append(cards)
    return out


class MoveTests(unittest.TestCase):
    def check_follows(self, room):
        hand, lead = _fast(room)
        ts, tr = room.trump_suit, room.trump_rank
        tree = _fast_tree_cands(hand, lead, ts, tr)
        root = _sj_follow_candidates_v2(room, 1)
        rollout = _rollout_pick_v2(hand, lead, [(0, lead)], 1, 0, ts, tr, [set() for _ in range(4)])
        self.assertTrue(root and tree and rollout)
        cards = room.seats[1].hand
        simulated = _simulated_follows(room)
        simulated.append(build_legal_follow(cards, room.lead_cards, ts, tr))
        for move in root + [_cards(cs) for cs in tree] + [_cards(rollout)] + simulated:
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

    def test_simulation_follows_middle_tractor(self):
        room = _room(_pairs_of("3679", "S"), _pairs_of("45", "S", 100))
        for move in _simulated_follows(room):
            self.assertEqual({c.alias for c in move}, {"6S", "7S"})

    def test_every_led_tractor_must_be_answered(self):
        hand = _pairs_of("J7643", "S") + [SCard(50, "3C")]
        lead = _pairs_of("AK98", "S", 100)
        for tr in ("2", "5"):
            def check(ranks):
                move = [c for c in hand if c.suit == "S" and c.rank in ranks]
                return validate_shengji_follow(hand, move, lead, "H", tr)
            self.assertEqual(check("J643"), "must_follow_tractor")
            self.assertIsNone(check("7643"))
            self.check_follows(_room(hand, lead, "H", tr))
        # With no answer to the longer led tractor, both runs of two are owed: one for it, one for the shorter.
        lead = _pairs_of("34578", "H", 100)
        hand = _pairs_of("69TQK", "H") + _hand("2S 2S SJ SJ", 50)
        def check(*aliases):
            return validate_shengji_follow(hand, [c for c in hand if c.alias in aliases], lead, "H", "2")
        self.assertEqual(check("6H", "9H", "TH", "2S", "SJ"), "must_follow_tractor")
        self.assertIsNone(check("6H", "9H", "TH", "QH", "KH"))
        self.check_follows(_room(hand, lead, "H", "2"))

    def test_shorter_tractors_answer_a_longer_lead(self):
        def verdicts(lead, hand, *moves):
            lead, hand = _pairs_of(lead, "S", 100), _pairs_of(hand, "S")
            self.check_follows(_room(hand, lead, "H", "2"))
            return [validate_shengji_follow(hand, [c for c in hand if c.rank in m], lead, "H", "2") for m in moves]
        owed = "must_follow_tractor"
        # Led 3-run: a run of two beats loose pairs.
        self.assertEqual(verdicts("QKA", "3578T", "357", "378", "78T"), [owed, None, None])
        # Led 4-run with a 3-run and two 2-runs: the 3-run comes first, then any pair.
        self.assertEqual(verdicts("JQKA", "34678T", "3467", "678T", "3678"), [owed, None, None])
        self.assertEqual(verdicts("9TJQ", "34678KA", "34KA", "678K", "3678"), [owed, None, None])
        # Without a 3-run, both 2-runs are owed.
        self.assertEqual(verdicts("JQKA", "34679", "3469", "3467"), [owed, None])
        # The best split counts, not the first: 2345 789 owes 789 + 23 + 45 to a throw of 3+2+2.
        lead = [c for ranks, at in (("TJQ", 100), ("67", 110), ("34", 120)) for c in _pairs_of(ranks, "S", at)]
        hand = _pairs_of("2345789K", "S")
        verdict = lambda ranks: validate_shengji_follow(hand, [c for c in hand if c.rank in ranks], lead, "H", "A")
        self.assertEqual((verdict("2345789"), verdict("234578K")), (None, owed))
        # Answering with shorter runs never wins, even with trumps.
        trick = [(0, _pairs_of("JQKA", "S")), (1, _pairs_of("3467", "H", 50)),
                 (2, _pairs_of("3467", "C", 100)), (3, _pairs_of("3467", "D", 150))]
        self.assertEqual(resolve_shengji_trick(trick, "H", "2"), 0)

    def test_trump_cut_packs_tractors_in_any_order(self):
        # 3+2+2 fits 2345 789 only as 789 + 23 + 45; the first run found (234) strands the 5.
        lead, cut = _pairs_of("34578JQ", "S"), _pairs_of("2345789", "H", 50)
        trick = [(0, lead), (1, cut), (2, _pairs_of("2346789", "C", 100)), (3, _pairs_of("2346789", "D", 150))]
        self.assertEqual(resolve_shengji_trick(trick, "H", "T"), 1)
        # Strength is the long tractor's top in a full fit: 234 + 67 + 89, not a stranded 789.
        weaker = _pairs_of("2346789", "H", 200)
        self.assertEqual(resolve_shengji_trick(trick[:2] + [(2, weaker)] + trick[3:], "H", "T"), 1)
        # Two runs of two cannot answer a tractor of three.
        short = _pairs_of("2356", "H", 250) + _pairs_of("89K", "H", 270)
        self.assertEqual(resolve_shengji_trick([trick[0], (1, short)] + trick[2:], "H", "T"), 0)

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


class TestRuleAudit(unittest.TestCase):
    def test_small_jokers_and_level_pair_form_a_tractor_only_in_no_trump(self):
        def kinds(aliases, ts):
            return [(c.kind, c.length) for c in decompose_same_suit(_hand(aliases), ts, "5")]
        self.assertEqual(kinds("SJ SJ 5D 5D", "NT"), [("tractor", 2)])
        self.assertEqual(kinds("BJ BJ SJ SJ 5C 5C", "NT"), [("tractor", 3)])
        self.assertEqual(kinds("5C 5C 5D 5D", "NT"), [("pair", 1), ("pair", 1)])
        self.assertEqual(kinds("SJ SJ 5D 5D", "H"), [("pair", 1), ("pair", 1)])
        self.assertEqual(kinds("SJ SJ 5H 5H 5D 5D", "H"), [("tractor", 3)])

    def test_koudi_multiplier_follows_the_led_pattern(self):
        for lead, expected in (("AS KS", 2), ("AS AS", 4)):
            r = _room([], _hand(lead), ts="H")
            r.dealer, r.kitty = 0, _hand("KC", 50)
            ruff = "3H 3H"
            r.current_trick += [(1, _hand(ruff, 10)), (2, _hand("3C 4C", 20)), (3, _hand("6C 7C", 30))]
            for s in r.seats:
                s.hand = []
            r.phase = SPhase.ROUND_END
            r.resolve_trick()
            self.assertEqual((r._finish_frame_data["winner"], r._finish_frame_data["kittyMult"]), (1, expected))

    def test_nobody_waits_for_a_caller_who_cannot_raise(self):
        cases = [(2, "2S", False), (2, "2S 2S", True), (2, "SJ SJ", False), (1, "2S", True), (1, "SJ", False)]
        for decks, call, done in cases:
            r = _room([], [])
            r.config, r.phase = ShengjiConfig(num_decks=decks), SPhase.CALLING
            r.trump_suit = None
            r.seats[1].hand = _hand(call + " 3C")
            r.seats[2].passed_call = True
            for s in (0, 2, 3):
                r.seats[s].hand = _hand("4C", 50 + s)
            r.kitty = _hand("5C", 90)
            self.assertTrue(r.submit_call(1, [c.card_id for c in _hand(call)])[0])
            self.assertEqual([s.passed_call for s in r.seats], [False, done, False, False], call)
            for s in (0, 2, 3):
                r.submit_call(s, [])
            self.assertEqual(r.phase, SPhase.BURYING if done else SPhase.CALLING, call)
        # Being countered puts the earlier caller back on the clock.
        r = _room([], [])
        r.phase, r.trump_suit = SPhase.CALLING, None
        r.seats[1].hand, r.seats[2].hand = _hand("2S 2S"), _hand("SJ SJ", 10)
        r.submit_call(1, [0, 1])
        r.submit_call(2, [10, 11])
        self.assertFalse(r.seats[1].passed_call)

    def test_v1_simulated_follows_are_legal(self):
        rng = random.Random(8)
        for _ in range(400):
            ts, tr = rng.choice("CDSH") if rng.random() < .8 else "NT", rng.choice("25TA")
            shoe = build_shengji_shoe(2, rng)
            hand, rest = shoe[:25], shoe[25:]
            suit = effective_suit(hand[0], ts, tr)
            group = [c for c in rest if effective_suit(c, ts, tr) == suit]
            pairs = [p for a in sorted({c.alias for c in group}) for p in [[c for c in group if c.alias == a]] if len(p) == 2]
            lead = [c for p in rng.sample(pairs, min(len(pairs), rng.randint(1, 3))) for c in p]
            if not lead:
                continue
            room = _room(hand, lead, ts, tr)
            fast_hand, fast_lead = _fast(room)
            trick = [(0, fast_lead)]
            plays = v1._fast_tree_cands(fast_hand, fast_lead, ts, tr)
            plays.append(v1._rollout_pick_v2(fast_hand, fast_lead, trick, 1, 0, ts, tr, [set() for _ in range(4)]))
            for play in plays:
                self.assertIsNone(validate_shengji_follow(hand, _cards(play), lead, ts, tr))


if __name__ == "__main__":
    unittest.main()
