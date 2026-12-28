"""Invariants of the state/action vectors over random frames of both games."""
import random
import unittest
from collections import Counter

import numpy as np

import auto_play
import vector_encoder as ve
from game_engine import Card, DoubleHeartsRoom, GameConfig, GamePhase
from shengji_ai import _sj_follow_candidates_v2, _sj_lead_candidates
from shengji_engine import (
    SCard, ShengjiConfig, ShengjiRoom, SPhase, call_strength, effective_suit, is_single_suit,
    validate_shengji_follow,
)


def _aliases(cards):
    return [c.alias for c in cards]


def _column(counts):
    out = np.zeros(ve.N_CARDS)
    for a, n in Counter(counts).items():
        out[ve.CARD_ROW[a]] = n
    return out


def _dh_room(rng, decks, gap_frame=0):
    room = DoubleHeartsRoom(GameConfig(num_decks=decks, deal_card_delay=0.0, last_card_auto_delay=0.0))
    room.rng = random.Random(rng.random())
    room.frame_num = gap_frame
    for s in range(4):
        room.sit_down(s, f"p{s}", f"t{s}", f"N{s}", s)
    for s in range(4):
        room.set_ready(s)
    return room


def _sj_room(rng, decks, first_game=False):
    room = ShengjiRoom(ShengjiConfig(
        num_decks=decks, deal_card_delay=0.01, last_card_auto_delay=0.0,
        throw_fail_show_delay=0.0, throw_fail_clear_delay=0.0,
    ))
    room.rng = random.Random(rng.random())
    for s in range(4):
        room.sit_down(s, f"p{s}", f"t{s}", f"N{s}", s)
    room.dealer = None if first_game else rng.randrange(4)  # in game 1 the caller becomes dealer
    room.team_levels = [rng.randrange(2, 15), rng.randrange(2, 15)]
    for s in range(4):
        room.set_ready(s)
    return room


def _random_call(room, seat, rng):
    hand = room.seats[seat].hand
    copies = [[c for c in hand if c.alias == a] for a in sorted({c.alias for c in hand})]
    options = [g[:n] for g in copies for n in (1, 2) if len(g) >= n
               and call_strength([g[0].alias] * n, room.trump_rank, room.config.num_decks)]
    return [c.card_id for c in rng.choice(options)] if options else []


class TestVectorEncoder(unittest.TestCase):
    def check(self, room):
        """Everything that must hold for each seat at any moment of a frame."""
        sj = isinstance(room, ShengjiRoom)
        hands = [_aliases(s.hand) for s in room.seats]
        for seat in range(4):
            v, y = ve.encode_state(room, seat), ve.encode_targets(room, seat)
            X, S, G, H = v["X"], v["S"], v["G"], v["H"]
            self.assertEqual((X.shape, S.shape, G.shape, H.shape[1]), ((54, 32), (4, 16), (24,), 62))
            self.assertTrue(all(np.isfinite(a).all() for a in v.values()))
            np.testing.assert_array_equal(X[:, ve.X_OUTSIDE], y.sum(axis=1))
            self.assertEqual(G[ve.G_OUTSIDE], S[1:, ve.S_HAND].sum() + y[:, 3].sum())
            self.assertEqual(G[ve.G_HIDDEN_KITTY] + G[ve.G_UNDEALT] if sj else 0, y[:, 3].sum())
            for r in range(4):
                hand = hands[(seat + r) % 4]
                self.assertEqual(S[r, ve.S_HAND], len(hand))
                self.assertTrue((X[:, ve.X_MIN_HELD + r] <= _column(hand)).all(), "min holding above the truth")
                for code, suit in enumerate(("TRUMP", "C", "D", "S", "H")):
                    mine = [a for a in hand if (
                        effective_suit(SCard(0, a), room.trump_suit, room.trump_rank) if sj else a[1]) == suit]
                    if S[r, ve.S_VOID + code]:
                        self.assertEqual(mine, [])
                    if S[r, ve.S_NO_PAIR + code]:
                        self.assertEqual(len(mine), len(set(mine)))
            if sj:
                kitty = [] if room.phase == SPhase.BURYING else _aliases(room.kitty)
                if room.phase not in (SPhase.DEALING, SPhase.CALLING):
                    self.assertTrue((X[:, ve.X_DEALER_MIN] <= _column(hands[room.dealer] + kitty)).all())
                self.assertEqual(S[:, ve.S_DEALER].tolist(), [(seat + r) % 4 == room.dealer for r in range(4)])
            else:
                self.assertFalse(X[52:, ve.X_TOTAL].any() or X[52:, ve.X_OUTSIDE].any())
            plays = H[H[:, ve.H_TYPE] == ve.EVENT_CODE["PLAY"]]
            np.testing.assert_array_equal(plays[:, :54].sum(axis=0), X[:, ve.X_PLAYED:ve.X_PLAYED + 4].sum(axis=1))
            table = plays[plays[:, ve.H_CURRENT] == 1]
            np.testing.assert_array_equal(table[:, :54].sum(axis=0), X[:, ve.X_TABLE:ve.X_TABLE + 4].sum(axis=1))
            self.assertTrue((np.diff(plays[:, ve.H_TRICK]) >= 0).all())

    def check_no_leak(self, room, rng):
        """Reshuffling the cards a seat cannot see must leave its input bit-identical."""
        for seat in range(4):
            before = ve.encode_state(room, seat)
            sj = isinstance(room, ShengjiRoom)
            saved = [(s, s.hand) for i, s in enumerate(room.seats) if i != seat]
            kitty, buried, received = getattr(room, "kitty", None), getattr(room, "buried_record", None), {}
            pool = [c for _, h in saved for c in h]
            hide_kitty = sj and room.phase == SPhase.PLAYING and seat != room.dealer
            pool += kitty if hide_kitty else []
            rng.shuffle(pool)
            for s, h in saved:
                s.hand, pool = pool[:len(h)], pool[len(h):]
            if hide_kitty:
                room.kitty, room.buried_record = pool, _aliases(pool)
            if not sj:
                received = room.trade_received_record, room.trade_sent_record
                room.trade_received_record = {k: v for k, v in received[0].items() if k == seat}
                room.trade_sent_record = {k: v for k, v in received[1].items() if k == seat}
            after = ve.encode_state(room, seat)
            for s, h in saved:
                s.hand = h
            if hide_kitty:
                room.kitty, room.buried_record = kitty, buried
            if not sj:
                room.trade_received_record, room.trade_sent_record = received
            for key in before:
                np.testing.assert_array_equal(before[key], after[key], err_msg=f"{key} depends on hidden cards")

    def test_double_hearts_frames(self):
        rng = random.Random(1)
        for game in range(8):
            room = _dh_room(rng, decks=1 + game % 2, gap_frame=game % 4)
            self.check(room)
            for s in range(4):
                if room.phase == GamePhase.TRADING:
                    cards = rng.sample(room.seats[s].hand, 3)
                    _, m = ve.encode_actions(room, s, [_aliases(cards), _aliases(cards[:2])])
                    self.assertEqual(m.tolist(), [True, False])
                    self.assertTrue(room.submit_trade(s, [c.card_id for c in cards])[0])
            for s in range(4):
                shown = [c for c in room.seats[s].hand if c.is_exposable and rng.random() < 0.5]
                self.assertTrue(ve.encode_actions(room, s, [_aliases(shown)])[1][0])
                self.assertTrue(room.submit_exposure(s, [c.card_id for c in shown])[0])
                self.check(room)
            if room.phase == GamePhase.OPENING_PAUSE:
                room.begin_playing()
            step = 0
            while room.phase == GamePhase.PLAYING:
                s = room.current_turn
                if step % 5 == 0:
                    self.check(room)
                    self.check_no_leak(room, rng)
                step += 1
                legal = auto_play._dh_legal(room, s)
                _, m = ve.encode_actions(room, s, [_aliases(p) for p in legal])
                self.assertTrue(m.all())
                self.assertFalse(ve.encode_actions(room, (s + 1) % 4, [_aliases(room.seats[(s + 1) % 4].hand[:1])])[1][0])
                ok, err, info = room.submit_play(s, [c.card_id for c in rng.choice(legal)])
                self.assertTrue(ok, err)
                if info["trickComplete"]:
                    room.resolve_trick()

    def test_shengji_frames(self):
        rng, failed_throws, dealers_called = random.Random(2), 0, 0
        for game in range(8):
            room = _sj_room(rng, decks=1 + game % 2, first_game=game % 4 >= 2)
            n = 0
            while room.phase == SPhase.DEALING:
                room.deal_one_card()
                n += 1
                if n % 9 == 0 and room.phase == SPhase.DEALING:
                    s = rng.randrange(4)
                    ids = _random_call(room, s, rng)
                    faces = [c.alias for c in room.seats[s].hand if c.card_id in ids]
                    legal = ve.encode_actions(room, s, [faces])[1][0]
                    self.assertEqual(legal, bool(ids) and room.submit_call(s, ids)[0])
                    self.check(room)
            for s in range(4):
                if room.phase == SPhase.CALLING:
                    room.submit_call(s, [])
                    self.check(room)
            self.assertEqual(room.phase, SPhase.BURYING)
            self.check(room)
            dealers_called += room.call_seat == room.dealer
            # Bury the called cards whenever possible: the hardest case for the known holdings.
            hand = sorted(room.seats[room.dealer].hand, key=lambda c: c.alias not in [x["alias"] for x in room.call_cards])
            kitty = hand[:room.config.kitty_size]
            self.assertTrue(ve.encode_actions(room, room.dealer, [_aliases(kitty)])[1][0])
            self.assertTrue(room.submit_bury(room.dealer, [c.card_id for c in kitty])[0])
            step = 0
            while room.phase == SPhase.PLAYING:
                s = room.current_turn
                hand = room.seats[s].hand
                if step % 5 == 0:
                    self.check(room)
                    self.check_no_leak(room, rng)
                step += 1
                lead = room.lead_cards
                cands = _sj_follow_candidates_v2(room, s) if lead else _sj_lead_candidates(room, s)
                if not lead:
                    suit = effective_suit(rng.choice(hand), room.trump_suit, room.trump_rank)
                    group = [c for c in hand if effective_suit(c, room.trump_suit, room.trump_rank) == suit]
                    cands = [rng.sample(group, rng.randint(1, min(5, len(group))))]
                cands = cands + [rng.sample(hand, min(len(hand), len(lead) or 3))]
                A, m = ve.encode_actions(room, s, [_aliases(c) for c in cands])
                for row, legal, cs in zip(A, m, cands):
                    truth = validate_shengji_follow(hand, cs, lead, room.trump_suit, room.trump_rank) is None \
                        if lead else is_single_suit(cs, room.trump_suit, room.trump_rank)
                    self.assertEqual(legal, truth)
                    self.assertEqual((row[:54].sum(), row[ve.A_CARDS]), (len(cs), len(cs)))
                ok, err, info = room.submit_play(s, [c.card_id for c in cands[0]])
                self.assertTrue(ok, err)
                if info["throwFailed"]:
                    failed_throws += 1
                    self.check(room)
                    H = ve.encode_state(room, 0)["H"]
                    self.assertEqual(H[-2:, ve.H_TYPE].tolist(), [ve.EVENT_CODE["FAILED_THROW"], ve.EVENT_CODE["PLAY"]])
                    self.assertGreater(H[-2, :54].sum(), H[-1, :54].sum())
                if info["trickComplete"]:
                    self.check(room)
                    room.resolve_trick()
        self.assertGreater(failed_throws, 5)
        self.assertGreater(dealers_called, 0)

    def test_traded_then_exposed_card_counts_once(self):
        room = _dh_room(random.Random(3), 2)
        room.phase, room.trade_gap = GamePhase.EXHIBITING, 1
        room.trade_sent_record = {0: (1, ["QS", "KH", "2D"])}
        room.seats[1].hand[0] = Card(900, "Q", "S", 0)
        room.submit_exposure(1, [900])
        X = ve.encode_state(room, 0)["X"]
        row = X[ve.CARD_ROW["QS"]]
        self.assertEqual((row[ve.X_MIN_HELD + 1], row[ve.X_TRADED_OUT], row[ve.X_REVEAL_COUNT]), (1, 1, 1))
        self.assertEqual(X[ve.CARD_ROW["KH"], ve.X_MIN_HELD + 1], 1)
        self.assertFalse(ve.encode_state(room, 2)["X"][ve.CARD_ROW["KH"], ve.X_MIN_HELD:ve.X_MIN_HELD + 4].any()
                         and "KH" not in _aliases(room.seats[2].hand), "a private trade reached a third seat")

    def test_action_features(self):
        room = _sj_room(random.Random(4), 2)
        room.phase, room.trump_suit, room.trump_rank = SPhase.PLAYING, "H", "2"
        room.dealer = room.leader = room.current_turn = 0
        room.seats[0].hand = [SCard(i, a) for i, a in enumerate("KS KS QS QS 5S 5S 5H AH 3C".split())]
        A, M = ve.encode_actions(room, 0, [["KS", "KS", "QS", "QS", "5S"], ["3C"], ["KS", "AH"], []])
        self.assertEqual(M.tolist(), [True, True, False, False])
        self.assertEqual(A[0, ve.A_TYPE:].tolist(), [5, 5, 2, 2, 2, 10, 25, 0, 1, 0])
        self.assertEqual(A[1, ve.A_TYPE:].tolist(), [5, 1, 0, 0, 1, 0, 0, 0, 0, 1])
        self.assertEqual(A[3, ve.A_TOP], ve.MISSING)

    def test_collate_pads(self):
        rooms = [_dh_room(random.Random(i), 2) for i in range(2)]
        rooms[1].submit_trade(0, [c.card_id for c in rooms[1].seats[0].hand[:3]])
        for s in (1, 2, 3):
            rooms[1].submit_trade(s, [c.card_id for c in rooms[1].seats[s].hand[:3]])
        batch = ve.collate([ve.encode_state(r, 0) for r in rooms])
        self.assertEqual(batch["X"].shape, (2, 54, 32))
        self.assertEqual(batch["H"].shape, (2, 2, 62))
        self.assertEqual(batch["H_mask"].tolist(), [[False, False], [True, True]])


if __name__ == "__main__":
    unittest.main()
