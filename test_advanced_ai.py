"""Verification & benchmark suite for web/advanced_ai.py and WS AI_SUGGEST."""
from __future__ import annotations

import asyncio
import json
import random
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn
import websockets

import advanced_ai
import auto_play
from game_engine import (
    ERR_NORMAL,
    Card,
    DoubleHeartsRoom,
    GameConfig,
    GamePhase,
    can_mono_suit_sweep,
    validate_play,
)
from server import create_app
from shengji_engine import (
    BIG_JOKER,
    SMALL_JOKER,
    SCard,
    ShengjiConfig,
    ShengjiRoom,
    SPhase,
    call_strength,
    decompose_same_suit,
    effective_suit,
    team_of,
    validate_shengji_follow,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_dh_room(seed: int = 42, num_decks: int = 2) -> DoubleHeartsRoom:
    room = DoubleHeartsRoom(GameConfig(num_decks=num_decks, deal_card_delay=0.0, last_card_auto_delay=0.0))
    room.rng = random.Random(seed)
    for s in range(4):
        room.sit_down(s, f"p{s}", f"t{s}", f"P{s}", s)
        room.set_ready(s)
    # Fast-forward dealing if slow dealing is enabled
    while room.phase == GamePhase.DEALING:
        room.deal_one_card()
    return room


def _make_sj_room(seed: int = 42, num_decks: int = 2) -> ShengjiRoom:
    room = ShengjiRoom(ShengjiConfig(num_decks=num_decks, deal_card_delay=0.0, last_card_auto_delay=0.0))
    room.rng = random.Random(seed)
    for s in range(4):
        room.sit_down(s, f"sp{s}", f"st{s}", f"S{s}", s)
        room.set_ready(s)
    while room.phase == SPhase.DEALING:
        room.deal_one_card()
    return room


def _play_dh_frame(room: DoubleHeartsRoom, play_fn_by_seat, latency_log: List[float]) -> List[int]:
    if room.phase == GamePhase.TRADING:
        for s in range(4):
            ids = advanced_ai.ai_dh_trade(room, s)
            assert len(ids) == 3, f"bad trade len {ids}"
            ok, err, _ = room.submit_trade(s, ids)
            assert ok, f"trade failed seat {s}: {err}"
    if room.phase == GamePhase.EXHIBITING:
        for s in range(4):
            ids = advanced_ai.ai_dh_expose(room, s)
            ok, err, _, _ = room.submit_exposure(s, ids)
            assert ok, f"expose failed seat {s}: {err}"
    if room.phase == GamePhase.OPENING_PAUSE:
        room.begin_playing()
    while room.phase == GamePhase.PLAYING:
        seat = room.current_turn
        t0 = time.perf_counter()
        ids = play_fn_by_seat[seat](room, seat)
        dt = (time.perf_counter() - t0) * 1000.0
        if play_fn_by_seat[seat] is advanced_ai.ai_dh_play:
            latency_log.append(dt)
        hand = room.seats[seat].hand
        cards = [c for c in hand if c.card_id in ids]
        err = validate_play(
            hand, cards, room.lead_cards, room.first_round,
            allow_mono_sweep=not room.lead_cards
            and can_mono_suit_sweep(hand, room.seat_voids, seat, room.first_round),
        )
        assert err == ERR_NORMAL, f"DH illegal play seat {seat}: ids={ids}, aliases={[c.alias for c in cards]}, err={err}"
        ok, perr, info = room.submit_play(seat, ids)
        assert ok, f"DH submit_play failed seat {seat}: {perr}"
        if info and info.get("trickComplete"):
            room.resolve_trick()
    assert room.phase == GamePhase.FRAME_END, f"unexpected DH phase {room.phase}"
    res = room.finish_frame()
    return list(res["frameScores"])


def _play_sj_frame(room: ShengjiRoom, play_fn_by_seat, latency_log: List[float]) -> Dict:
    # Calling phase
    if room.phase == SPhase.CALLING:
        for s in range(4):
            ids = advanced_ai.ai_sj_call(room, s)
            if ids:
                ok, err, _ = room.submit_call(s, ids)
                assert ok, f"SJ call failed seat {s}: {err} ids={ids}"
        for s in range(4):
            if room.phase == SPhase.CALLING and not room.seats[s].passed_call:
                ok, err, _ = room.submit_call(s, [])
                assert ok, f"SJ pass failed seat {s}: {err}"
    if room.phase == SPhase.READY_CHECK:
        # Game 1 all-pass redeal
        return {"redeal": True}
    assert room.phase == SPhase.BURYING, f"unexpected phase {room.phase}"
    d = room.dealer
    b_ids = advanced_ai.ai_sj_bury(room, d)
    assert len(b_ids) == room.config.kitty_size
    ok, err = room.submit_bury(d, b_ids)
    assert ok, f"SJ bury failed: {err}"
    while room.phase == SPhase.PLAYING:
        seat = room.current_turn
        t0 = time.perf_counter()
        ids = play_fn_by_seat[seat](room, seat)
        dt = (time.perf_counter() - t0) * 1000.0
        if play_fn_by_seat[seat] is advanced_ai.ai_sj_play:
            latency_log.append(dt)
        ok, err, info = room.submit_play(seat, ids)
        assert ok, f"SJ illegal play seat {seat}: ids={ids}, err={err}"
        if info and info.get("throwPending"):
            room.commit_failed_throw()
        if info and info.get("trickComplete"):
            room.resolve_trick()
    assert room.phase in (SPhase.FRAME_END, SPhase.MATCH_OVER), f"unexpected SJ phase {room.phase}"
    return {
        "redeal": False,
        "dealer_team": team_of(room.dealer),
        "defender_score": room.defender_score,
    }


def test_full_dh_and_sj_stress() -> None:
    dh_lat: List[float] = []
    for seed in range(1, 5):
        r = _make_dh_room(seed=100 + seed, num_decks=2)
        _play_dh_frame(r, {s: advanced_ai.ai_dh_play for s in range(4)}, dh_lat)
    sj_lat: List[float] = []
    completed = 0
    for seed in range(1, 6):
        r = _make_sj_room(seed=200 + seed, num_decks=2)
        res = _play_sj_frame(r, {s: advanced_ai.ai_sj_play for s in range(4)}, sj_lat)
        if not res["redeal"]:
            completed += 1
    assert completed >= 2, f"too many redeals: {completed}"
    print(
        f"[PASS] test_full_dh_and_sj_stress | "
        f"DH moves={len(dh_lat)} avg={sum(dh_lat)/len(dh_lat):.1f}ms max={max(dh_lat):.1f}ms | "
        f"SJ moves={len(sj_lat)} avg={sum(sj_lat)/len(sj_lat):.1f}ms max={max(sj_lat):.1f}ms"
    )


def test_dh_strategies_and_fairness() -> None:
    # 1. Trade memory pins unplayed QS in recipient hand
    room = _make_dh_room(seed=7, num_decks=2)
    room.phase = GamePhase.PLAYING
    room.first_round = False
    room.current_turn = 0
    room.leader = 0
    room.lead_cards = []
    room.current_trick = []
    room.trick_history = []
    room.trade_sent_record = {0: (1, ["QS", "KH", "2D"])}
    room.seats[0].hand = [Card(1, "A", "S", 0), Card(2, "3", "C", 0), Card(3, "4", "C", 0)]
    room.seats[1].hand = [Card(4, "Q", "S", 0), Card(5, "K", "H", 0), Card(6, "2", "D", 0)]
    room.seats[2].hand = [Card(7, "5", "H", 0), Card(8, "6", "D", 0), Card(9, "7", "C", 0)]
    room.seats[3].hand = [Card(10, "8", "H", 0), Card(11, "9", "D", 0), Card(12, "T", "C", 0)]
    worlds = advanced_ai._dh_sample_worlds(room, 0, num_worlds=12)
    assert all(any(c.alias == "QS" for c in w[1]) for w in worlds), "trade_sent_record QS not pinned to dst!"

    # 2. QS avoidance when QS is unseen
    ids = advanced_ai.ai_dh_play(room, 0)
    assert ids[0] != 1, f"AI recklessly led AS when QS was known to be with seat 1! got {ids}"

    # 3. JD needs length, not just AD+KD; don't expose naked QS with AS
    room.seats[0].hand = [
        Card(101, "J", "D", 0), Card(102, "A", "D", 0), Card(103, "K", "D", 0),
        Card(104, "Q", "S", 0), Card(105, "A", "S", 0), Card(106, "2", "C", 0),
    ]
    ex_ids = advanced_ai._ai_dh_expose_v1(room, 0)
    assert 101 not in ex_ids, "J/K/A alone cannot drain the diamonds: the sheep is easily captured"
    assert 104 not in ex_ids, "Should NOT expose QS while holding AS"
    long_diamonds = [Card(110 + i, r, "D", 0) for i, r in enumerate("AKJ975432")]
    side = [Card(120, "7", "C", 0), Card(121, "8", "S", 0)]
    for diamonds, expected in ((long_diamonds, True), (long_diamonds[1:], False), (long_diamonds[:6], False)):
        room.seats[0].hand = diamonds + side
        assert (112 in advanced_ai._ai_dh_expose_v1(room, 0)) == expected, f"JD expose with {len(diamonds)} diamonds"

    # A void hand may not discard JD in the first round, in simulations as in the engine
    for alias in ("JD", "QS", "5H", "AH"):
        assert advanced_ai._DH_I_R1_BAN[advanced_ai._dh_card_code(Card(0, alias[0], alias[1], 0))], alias

    # The opener may lead one 2C or both
    opener = _make_dh_room(seed=7, num_decks=2)
    opener.lead_cards, opener.first_round = [], True
    opener.seats[0].hand = [Card(1, "2", "C", 0), Card(2, "2", "C", 0), Card(3, "4", "C", 0), Card(4, "A", "S", 0)]
    leads = [[c.alias for c in p] for p in advanced_ai._dh_distinct_legal_plays(opener, 0)]
    assert sorted(leads) == [["2C"], ["2C", "2C"]], f"opening leads {leads}"

    # 4. Fairness check: swapping opponents' hidden cards doesn't affect seat 0's sampled worlds
    room.trade_sent_record = {}
    room.seats[0].hand = [Card(1, "A", "S", 0), Card(2, "3", "C", 0), Card(3, "4", "C", 0)]
    w1 = [sorted(c.alias for c in w[s]) for w in advanced_ai._dh_sample_worlds(room, 0, 8) for s in (1, 2, 3)]
    room.seats[1].hand, room.seats[2].hand = room.seats[2].hand, room.seats[1].hand
    w2 = [sorted(c.alias for c in w[s]) for w in advanced_ai._dh_sample_worlds(room, 0, 8) for s in (1, 2, 3)]
    assert w1 == w2, "DH world sampling leaked opponents' hidden hands!"
    print("[PASS] test_dh_strategies_and_fairness")


def test_dh_sampling_respects_voids() -> None:
    """No sampled world may give a seat a card of a suit it is known to be void in."""
    checked = 0
    for seed in range(3):
        room = _make_dh_room(seed)
        for s in range(4):
            room.submit_trade(s, advanced_ai.ai_dh_trade(room, s))
        for s in range(4):
            room.submit_exposure(s, advanced_ai.ai_dh_expose(room, s))
        if room.phase == GamePhase.OPENING_PAUSE:
            room.begin_playing()
        while room.phase == GamePhase.PLAYING:
            seat = room.current_turn
            voids = advanced_ai._dh_current_voids(room)
            unseen = sorted(c.alias for s in range(4) if s != seat for c in room.seats[s].hand)
            for w in advanced_ai._dh_sample_worlds(room, seat, 8):
                assert sorted(c.alias for s in range(4) if s != seat for c in w[s]) == unseen
                for s in range(4):
                    assert len(w[s]) == len(room.seats[s].hand)
                    assert s == seat or not any(c.suit in voids[s] for c in w[s]), f"seat {s} void {voids[s]}"
                    checked += s != seat and bool(voids[s])
            ok, err, info = room.submit_play(seat, advanced_ai.ai_dh_play(room, seat, num_worlds=2, max_horizon=2))
            assert ok, err
            if info["trickComplete"]:
                room.resolve_trick()
    assert checked > 0
    print(f"[PASS] test_dh_sampling_respects_voids ({checked} void hands checked)")


def _build_sj_play_room(trump_suit: str = "S", trump_rank: str = "2") -> ShengjiRoom:
    room = ShengjiRoom(ShengjiConfig(num_decks=2, deal_card_delay=0.0, last_card_auto_delay=0.0))
    for s in range(4):
        room.sit_down(s, f"sp{s}", f"st{s}", f"S{s}", s)
    room.phase = SPhase.PLAYING
    room.dealer = 0
    room.trump_suit = trump_suit
    room.trump_rank = trump_rank
    room.call_seat = 0
    room.call_strength = 2
    room.leader = 0
    room.current_turn = 0
    room.lead_cards = []
    room.current_trick = []
    room.trick_history = []
    room.seat_voids = [set() for _ in range(4)]
    room.call_history = []
    room.buried_record = []
    room.turn_seq = 1
    return room


def test_sj_calling_burying_and_throw() -> None:
    # 1. Calling: strong spade pair + long spades calls spades
    r = _build_sj_play_room(trump_suit=None, trump_rank="2")
    r.phase = SPhase.CALLING
    r.dealer = None
    r.call_seat = None
    r.call_strength = 0
    r.seats[0].hand = [
        SCard(1, "2S"), SCard(2, "2S"), SCard(3, "AS"), SCard(4, "KS"),
        SCard(5, "QS"), SCard(6, "JS"), SCard(7, "TS"), SCard(8, "9S"),
        SCard(9, "3H"), SCard(10, "4C"), SCard(11, "5D"),
    ]
    cids = advanced_ai.ai_sj_call(r, 0)
    assert len(cids) == 2 and set(cids) == {1, 2}, f"expected pair 2S call, got {cids}"

    # Weak hand passes
    r.seats[1].hand = [SCard(20, "3H"), SCard(21, "4D"), SCard(22, "6C"), SCard(23, "7S"), SCard(24, "2H")]
    assert advanced_ai.ai_sj_call(r, 1) == [], "weak hand should pass"

    # Partner respect: partner (seat 2) called single 2S; seat 0 with single 2H does not overwrite
    r.call_seat = 2
    r.call_strength = 1
    r.trump_suit = "S"
    r.seats[0].hand = [SCard(1, "2H"), SCard(2, "AH"), SCard(3, "KH"), SCard(4, "3H"), SCard(5, "4C")]
    assert advanced_ai.ai_sj_call(r, 0) == [], "should respect partner's call"

    # Enemy counter: opponent (seat 1) called single 2S; seat 0 with pair 2H + strong hearts counters
    r.call_seat = 1
    r.call_strength = 1
    r.trump_suit = "S"
    r.seats[0].hand = [
        SCard(1, "2H"), SCard(2, "2H"), SCard(3, "AH"), SCard(4, "KH"), SCard(5, "QH"), SCard(6, "JH"),
    ]
    cids = advanced_ai.ai_sj_call(r, 0)
    assert set(cids) == {1, 2}, f"should counter enemy single call with pair 2H, got {cids}"

    # 2. Burying: voids short club suit (3C, 4C) while keeping trump & pair & protected points
    r = _build_sj_play_room(trump_suit="S", trump_rank="2")
    r.phase = SPhase.BURYING
    r.config = ShengjiConfig(num_decks=2)  # kitty_size == 8
    r.seats[0].hand = [
        SCard(1, "BJ"), SCard(2, "2S"), SCard(3, "AS"), SCard(4, "KS"),
        SCard(5, "AH"), SCard(6, "6H"), SCard(7, "6H"), SCard(8, "JH"),
        SCard(9, "3C"), SCard(10, "4C"),
        SCard(11, "TD"), SCard(12, "KD"), SCard(13, "8D"), SCard(14, "7D"),
        SCard(15, "9D"), SCard(16, "AD"), SCard(17, "4H"), SCard(18, "3H"),
    ]
    bids = advanced_ai.ai_sj_bury(r, 0)
    assert len(bids) == 8, f"expected 8 buried cards, got {len(bids)}"
    assert {9, 10}.issubset(set(bids)), f"expected short suit 3C/4C buried, got {bids}"
    assert not ({1, 2, 3, 6, 7} & set(bids)), f"should preserve BJ/trump/6H pair, buried {bids}"

    # 3. Guaranteed unbeatable throw (铁甩): AS AS + KS KS in diamonds/spades
    r = _build_sj_play_room(trump_suit="H", trump_rank="2")
    r.seats[0].hand = [
        SCard(1, "AS"), SCard(2, "AS"), SCard(3, "KS"), SCard(4, "KS"),
        SCard(5, "3C"), SCard(6, "4D"),
    ]
    # Pretend all other cards are smaller so AS AS + KS KS is a guaranteed iron throw
    r.seats[1].hand = [SCard(11, "3S"), SCard(12, "4S"), SCard(13, "5S"), SCard(14, "6S"), SCard(15, "7S"), SCard(16, "8S")]
    r.seats[2].hand = [SCard(21, "3D"), SCard(22, "4D"), SCard(23, "5D"), SCard(24, "6D"), SCard(25, "7D"), SCard(26, "8D")]
    r.seats[3].hand = [SCard(31, "3C"), SCard(32, "4C"), SCard(33, "5C"), SCard(34, "6C"), SCard(35, "7C"), SCard(36, "8C")]
    tids = advanced_ai.ai_sj_play(r, 0)
    assert set(tids) == {1, 2, 3, 4}, f"expected iron throw AS AS + KS KS, got {tids}"

    # 4. Lead candidate coverage: clubs/diamonds/hearts must NOT be truncated out when trump/S/H have many cards!
    r = _build_sj_play_room(trump_suit="H", trump_rank="2")
    cid = 1
    hand = []
    for a in ["BJ", "SJ", "2H", "2S", "AH", "KH", "QH", "JH", "TH", "9H", "8H",
              "AS", "AS", "KS", "KS", "QS", "JS", "TS", "9S",
              "AC", "KC", "3C", "AD", "KD", "3D"]:
        hand.append(SCard(cid, a))
        cid += 1
    r.seats[0].hand = hand
    cands = advanced_ai._sj_lead_candidates(r, 0)
    cand_suits = {effective_suit(cs[0], "H", "2") for cs in cands}
    assert {"TRUMP", "S", "C", "D"}.issubset(cand_suits), f"lead candidates truncated suits! got {cand_suits}"
    print("[PASS] test_sj_calling_burying_and_throw")


def test_sj_partner_signals_and_fairness() -> None:
    # 1. Sending HAS_A signal when partner leads AH and seat holds another AH + 2H + 3H
    r = _build_sj_play_room(trump_suit="S", trump_rank="2")
    r.leader = 2
    r.current_turn = 0
    r.lead_cards = [SCard(100, "AH")]
    r.current_trick = [(2, [SCard(100, "AH")]), (3, [SCard(101, "5H")])]
    r.seats[0].hand = [SCard(1, "AH"), SCard(2, "4H"), SCard(3, "3H"), SCard(4, "8C")]
    # Remaining seats have matching length
    r.seats[1].hand = [SCard(11, "6H"), SCard(12, "7H"), SCard(13, "9H"), SCard(14, "TH")]
    r.seats[2].hand = [SCard(21, "JH"), SCard(22, "QH"), SCard(23, "KH")]
    r.seats[3].hand = [SCard(31, "3D"), SCard(32, "4D"), SCard(33, "5D")]
    ids_has = advanced_ai.ai_sj_play(r, 0)
    assert ids_has == [2], f"with another AH, expected 4H (SIGNAL_HAS_A), got {ids_has}"

    # 2. Sending NO_A signal when partner leads AH and seat holds NO other AH
    r.seats[0].hand = [SCard(1, "9H"), SCard(2, "4H"), SCard(3, "3H"), SCard(4, "8C")]
    ids_no = advanced_ai.ai_sj_play(r, 0)
    assert ids_no in ([1], [3]), f"without another AH, expected 3H or 9H (SIGNAL_NO_A), got {ids_no}"

    # 3. Decoding HAS_A signal and reflecting in world sampling
    r = _build_sj_play_room(trump_suit="S", trump_rank="2")
    r.trick_history = [
        {
            "leader": 0,
            "winner": 0,
            "leadSuit": "H",
            "plays": [
                {"seat": 0, "cards": ["AH"]},
                {"seat": 1, "cards": ["5H"]},
                {"seat": 2, "cards": ["4H"]},
                {"seat": 3, "cards": ["8H"]},
            ],
        }
    ]
    r.seats[0].hand = [SCard(1, "KH"), SCard(2, "3C"), SCard(3, "4D")]
    r.seats[1].hand = [SCard(11, "7H"), SCard(12, "5C"), SCard(13, "5D")]
    r.seats[2].hand = [SCard(21, "AH"), SCard(22, "6C"), SCard(23, "6D")]
    r.seats[3].hand = [SCard(31, "9H"), SCard(32, "7C"), SCard(33, "7D")]
    sigs = advanced_ai.decode_partner_signals(r, 0)
    assert sigs.get("H", 0.0) >= 0.9, f"expected strong HAS_A signal for H, got {sigs}"
    worlds = advanced_ai._sj_sample_worlds(r, 0, num_worlds=32)
    p_has_ah = sum(1 for wh, _ in worlds if any(c.alias == "AH" for c in wh[2]))
    assert p_has_ah >= 24, f"expected partner AH in >=24/32 worlds, got {p_has_ah}"

    # 4. Decoding NO_A signal and ensuring later off-suit void discard doesn't flip it positive!
    r.trick_history = [
        {
            "leader": 0,
            "winner": 0,
            "leadSuit": "H",
            "plays": [
                {"seat": 0, "cards": ["AH"]},
                {"seat": 1, "cards": ["5H"]},
                {"seat": 2, "cards": ["7H"]},  # NO_A signal!
                {"seat": 3, "cards": ["8H"]},
            ],
        },
        {
            "leader": 0,
            "winner": 0,
            "leadSuit": "C",
            "plays": [
                {"seat": 0, "cards": ["AC"]},
                {"seat": 1, "cards": ["5C"]},
                {"seat": 2, "cards": ["4H"]},  # Forced discard after NO_A signal!
                {"seat": 3, "cards": ["8C"]},
            ],
        },
    ]
    sigs2 = advanced_ai.decode_partner_signals(r, 0)
    assert sigs2.get("H", 0.0) <= -0.8, f"secondary discard overwrote explicit NO_A signal! got {sigs2}"

    # 5. Strict fairness: swapping opponents' hidden cards & unseen kitty doesn't change pool or signals
    r.buried_record = ["AS", "TD"]
    r.seats[0].hand = [SCard(1, "BJ"), SCard(2, "2S"), SCard(3, "AS")]
    p1 = advanced_ai._sj_unseen_pool(r, 1)  # seat 1 is NOT dealer
    s1 = advanced_ai.decode_partner_signals(r, 1)
    r.seats[0].hand, r.seats[3].hand = r.seats[3].hand, r.seats[0].hand
    r.buried_record = ["BJ", "SJ"]
    p2 = advanced_ai._sj_unseen_pool(r, 1)
    s2 = advanced_ai.decode_partner_signals(r, 1)
    assert p1 == p2 and s1 == s2, "SJ AI leaked opponent hands or unrevealed kitty!"
    print("[PASS] test_sj_partner_signals_and_fairness")


def test_strength_benchmark() -> None:
    # DoubleHearts: seat 0 advanced_ai vs seats 1-3 auto_play
    dh_adv, dh_base = [], []
    lat = []
    for seed in range(1, 13):
        r = _make_dh_room(seed=500 + seed, num_decks=2)
        pfs = {0: advanced_ai.ai_dh_play, 1: auto_play.choose_double_hearts_play, 2: auto_play.choose_double_hearts_play, 3: auto_play.choose_double_hearts_play}
        scores = _play_dh_frame(r, pfs, lat)
        dh_adv.append(scores[0])
        dh_base.append(sum(scores[1:]) / 3.0)
    avg_dh_adv = sum(dh_adv) / len(dh_adv)
    avg_dh_base = sum(dh_base) / len(dh_base)

    # Shengji: Team 0 (seats 0,2) advanced_ai vs Team 1 (seats 1,3) auto_play
    sj_t0_def, sj_t1_def = [], []
    sj_lat = []
    for seed in range(1, 13):
        r = _make_sj_room(seed=600 + seed, num_decks=2)
        # Force deterministic dealer alternation so both teams play offense & defense
        if r.phase == SPhase.CALLING:
            r.dealer = seed % 2
            r.trump_suit = ["S", "H", "C", "D"][seed % 4]
            r.call_seat = r.dealer
            r.call_strength = 1
            for s in range(4):
                r.seats[s].passed_call = True
            r._finalize_calling()
        pfs = {
            0: advanced_ai.ai_sj_play,
            2: advanced_ai.ai_sj_play,
            1: auto_play.choose_shengji_play,
            3: auto_play.choose_shengji_play,
        }
        res = _play_sj_frame(r, pfs, sj_lat)
        if res["dealer_team"] == 1:
            sj_t0_def.append(res["defender_score"])  # Team 0 defending
        else:
            sj_t1_def.append(res["defender_score"])  # Team 1 defending

    avg_t0 = sum(sj_t0_def) / max(1, len(sj_t0_def))
    avg_t1 = sum(sj_t1_def) / max(1, len(sj_t1_def))
    print(
        f"[BENCH] DoubleHearts (12 frames): adv={avg_dh_adv:.1f} vs auto_play={avg_dh_base:.1f} "
        f"(avg {sum(lat)/len(lat):.1f}ms/move) | "
        f"Shengji (12 frames): T0_adv def_score={avg_t0:.1f} vs T1_base def_score={avg_t1:.1f} "
        f"(avg {sum(sj_lat)/len(sj_lat):.1f}ms/move)"
    )


async def _ws_recv_type(ws, want_type: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.time()))
        msg = json.loads(raw)
        if msg.get("type") == want_type:
            return msg
    raise AssertionError(f"Timeout waiting for {want_type}")


async def _wait_until(condition, what: str, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, f"timeout: {what}"
        await asyncio.sleep(0.02)


async def _wait_for_phase(room, *phases) -> None:
    await _wait_until(lambda: room.phase in phases, f"one of {phases}")


async def _test_ws_dh_ai_suggest() -> None:
    port = _free_port()
    cfg = GameConfig(num_decks=1, deal_card_delay=0.0, last_card_auto_delay=0.0)
    app = create_app(cfg, "doublehearts")
    mgr = app.state.manager
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    await asyncio.sleep(0.35)
    try:
        clients = []
        for s in range(4):
            ws = await websockets.connect(f"ws://127.0.0.1:{port}/ws")
            clients.append(ws)
            await ws.send(json.dumps({"type": "SITDOWN", "seat": s, "avatar": s, "name": f"T{s}"}))
            await _ws_recv_type(ws, "SYNC")
        for s, ws in enumerate(clients):
            await ws.send(json.dumps({"type": "READY", "frameId": mgr.room.frame_id}))
            await asyncio.sleep(0.02)
        await _wait_for_phase(mgr.room, GamePhase.TRADING, GamePhase.EXHIBITING, GamePhase.PLAYING)
        fid = mgr.room.frame_id
        # TRADE
        if mgr.room.phase == GamePhase.TRADING:
            for s, ws in enumerate(clients):
                await ws.send(json.dumps({"type": "AI_SUGGEST", "mode": "TRADE", "frameId": fid}))
                act = await _ws_recv_type(ws, "AI_ACTION")
                assert act["mode"] == "TRADE" and act["frameId"] == fid and len(act["cardIds"]) == 3
                await ws.send(json.dumps({"type": "TRADE", "cardIds": act["cardIds"], "frameId": fid}))
            await _wait_for_phase(mgr.room, GamePhase.EXHIBITING, GamePhase.PLAYING)
        # EXPOSE
        if mgr.room.phase == GamePhase.EXHIBITING:
            for s, ws in enumerate(clients):
                await ws.send(json.dumps({"type": "AI_SUGGEST", "mode": "EXPOSE", "frameId": fid}))
                act = await _ws_recv_type(ws, "AI_ACTION")
                assert act["mode"] == "EXPOSE" and act["frameId"] == fid
                await ws.send(json.dumps({"type": "SHOW", "cardIds": act["cardIds"], "frameId": fid}))
        # PLAY one trick
        await _wait_for_phase(mgr.room, GamePhase.PLAYING)
        for _ in range(4):
            cur = mgr.room.current_turn
            tseq = mgr.room.turn_seq
            ws = clients[cur]
            await ws.send(json.dumps({"type": "AI_SUGGEST", "mode": "PLAY", "frameId": fid, "turnSeq": tseq}))
            act = await _ws_recv_type(ws, "AI_ACTION")
            assert act["mode"] == "PLAY" and act["frameId"] == fid and act["turnSeq"] == tseq and len(act["cardIds"]) >= 1
            await ws.send(json.dumps({"type": "PLAY", "cardIds": act["cardIds"], "frameId": fid, "turnSeq": tseq}))
            await _wait_until(lambda: mgr.room.turn_seq != tseq or not mgr.room.seats[cur].hand, "the play is accepted")
        for ws in clients:
            await ws.close()
        print("[PASS] _test_ws_dh_ai_suggest (TRADE/EXPOSE/PLAY via WS AI_SUGGEST -> AI_ACTION)")
    finally:
        srv.should_exit = True
        t.join(timeout=3)


async def _test_ws_sj_ai_suggest() -> None:
    port = _free_port()
    cfg = ShengjiConfig(num_decks=1, deal_card_delay=0.0, last_card_auto_delay=0.0, call_timeout=0.0)
    app = create_app(cfg, "shengji")
    mgr = app.state.manager
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    await asyncio.sleep(0.35)
    try:
        clients = []
        for s in range(4):
            ws = await websockets.connect(f"ws://127.0.0.1:{port}/ws")
            clients.append(ws)
            await ws.send(json.dumps({"type": "SITDOWN", "seat": s, "avatar": s, "name": f"SJ{s}"}))
            await _ws_recv_type(ws, "SYNC")
        for s, ws in enumerate(clients):
            await ws.send(json.dumps({"type": "READY", "frameId": mgr.room.frame_id}))
            await asyncio.sleep(0.02)
        await _wait_for_phase(mgr.room, SPhase.CALLING)
        fid = mgr.room.frame_id
        # CALL via AI_SUGGEST
        for s, ws in enumerate(clients):
            await ws.send(json.dumps({"type": "AI_SUGGEST", "mode": "CALL", "frameId": fid}))
            act = await _ws_recv_type(ws, "AI_ACTION")
            assert act["mode"] == "CALL" and act["frameId"] == fid
            if act["cardIds"]:
                await ws.send(json.dumps({"type": "CALL", "cardIds": act["cardIds"], "frameId": fid}))
                await asyncio.sleep(0.04)
        # Ensure we enter BURYING (force a valid call if all 4 random hands passed)
        if mgr.room.call_seat is None:
            for s in range(4):
                cands = [c.card_id for c in mgr.room.seats[s].hand if c.rank == mgr.room.trump_rank]
                if cands:
                    await clients[s].send(json.dumps({"type": "CALL", "cardIds": [cands[0]], "frameId": fid}))
                    await asyncio.sleep(0.04)
                    break
        for s, ws in enumerate(clients):
            if mgr.room.phase == SPhase.CALLING and not mgr.room.seats[s].passed_call:
                await ws.send(json.dumps({"type": "CALL", "cardIds": [], "frameId": fid}))
                await asyncio.sleep(0.04)
        assert mgr.room.phase == SPhase.BURYING, f"expected BURYING, got {mgr.room.phase}"
        d = mgr.room.dealer
        await clients[d].send(json.dumps({"type": "AI_SUGGEST", "mode": "BURY", "frameId": fid}))
        act = await _ws_recv_type(clients[d], "AI_ACTION")
        assert act["mode"] == "BURY" and len(act["cardIds"]) == mgr.room.config.kitty_size
        await clients[d].send(json.dumps({"type": "BURY", "cardIds": act["cardIds"], "frameId": fid}))
        await _wait_for_phase(mgr.room, SPhase.PLAYING)
        # PLAY one trick
        for _ in range(4):
            cur = mgr.room.current_turn
            tseq = mgr.room.turn_seq
            ws = clients[cur]
            await ws.send(json.dumps({"type": "AI_SUGGEST", "mode": "PLAY", "frameId": fid, "turnSeq": tseq}))
            act = await _ws_recv_type(ws, "AI_ACTION")
            assert act["mode"] == "PLAY" and act["frameId"] == fid and act["turnSeq"] == tseq and len(act["cardIds"]) >= 1
            await ws.send(json.dumps({"type": "PLAY", "cardIds": act["cardIds"], "frameId": fid, "turnSeq": tseq}))
            await _wait_until(lambda: mgr.room.turn_seq != tseq or not mgr.room.seats[cur].hand, "the play is accepted")
        for ws in clients:
            await ws.close()
        print("[PASS] _test_ws_sj_ai_suggest (CALL/BURY/PLAY via WS AI_SUGGEST -> AI_ACTION)")
    finally:
        srv.should_exit = True
        t.join(timeout=3)


def main() -> None:
    test_full_dh_and_sj_stress()
    test_dh_strategies_and_fairness()
    test_dh_sampling_respects_voids()
    test_sj_calling_burying_and_throw()
    test_sj_partner_signals_and_fairness()
    test_strength_benchmark()
    asyncio.run(_test_ws_dh_ai_suggest())
    asyncio.run(_test_ws_sj_ai_suggest())
    print("\nALL ADVANCED AI TESTS PASSED!")


if __name__ == "__main__":
    main()
