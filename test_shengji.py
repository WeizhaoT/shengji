#!/usr/bin/env python3
"""Comprehensive tests for Shengji (升级 / 拖拉机 / 80分) engine."""
from __future__ import annotations

import random
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from shengji_engine import (
    SCard,
    ShengjiConfig,
    ShengjiRoom,
    SPhase,
    call_strength,
    check_throw_beaten,
    decompose_same_suit,
    effective_suit,
    kitty_multiplier,
    rank_order_in_suit,
    resolve_shengji_trick,
    sort_shengji_hand,
    validate_shengji_follow,
)


def sc(alias: str, cid: int) -> SCard:
    return SCard(cid, alias)


def test_effective_suit_and_order():
    # Playing 7 with Spades as trump
    assert effective_suit(sc("BJ", 0), "S", "7") == "TRUMP"
    assert effective_suit(sc("SJ", 1), "S", "7") == "TRUMP"
    assert effective_suit(sc("7S", 2), "S", "7") == "TRUMP"
    assert effective_suit(sc("7H", 3), "S", "7") == "TRUMP"
    assert effective_suit(sc("AS", 4), "S", "7") == "TRUMP"
    assert effective_suit(sc("AH", 5), "S", "7") == "H"

    # Order: BJ(15) > SJ(14) > 7S(13) > 7H(12) > AS(11) > ... > 8S(5) > 6S(4) > ... > 2S(0)
    assert rank_order_in_suit(sc("BJ", 0), "S", "7") == 15
    assert rank_order_in_suit(sc("SJ", 1), "S", "7") == 14
    assert rank_order_in_suit(sc("7S", 2), "S", "7") == 13
    assert rank_order_in_suit(sc("7H", 3), "S", "7") == 12
    assert rank_order_in_suit(sc("AS", 4), "S", "7") == 11
    assert rank_order_in_suit(sc("8S", 5), "S", "7") == 5
    assert rank_order_in_suit(sc("6S", 6), "S", "7") == 4
    assert rank_order_in_suit(sc("2S", 7), "S", "7") == 0
    # Verify inverse power order left-to-right (strongest on left -> weakest on right)
    sample = [sc("2S", 1), sc("AS", 2), sc("7H", 3), sc("7S", 4), sc("SJ", 5), sc("BJ", 6), sc("3H", 7), sc("AH", 8)]
    ordered = [c.alias for c in sort_shengji_hand(sample, "S", "7")]
    assert ordered == ["BJ", "SJ", "7S", "7H", "AS", "2S", "AH", "3H"], f"Unexpected order: {ordered}"
    print("[PASS] test_effective_suit_and_order (incl. inverse power sort)")


def test_tractors_and_decomposition():
    # Skipping trump rank 7: 6H 6H 8H 8H IS a tractor!
    comps = decompose_same_suit([sc("6H", 1), sc("6H", 2), sc("8H", 3), sc("8H", 4)], "S", "7")
    assert len(comps) == 1 and comps[0].kind == "tractor" and comps[0].length == 2

    # Different-suit 副级牌 do NOT pair!
    comps2 = decompose_same_suit([sc("7H", 1), sc("7D", 2)], "S", "7")
    assert len(comps2) == 2 and all(c.kind == "single" for c in comps2)

    # Trump tractor: SJ SJ 7S 7S 7H 7H = 3-pair tractor!
    comps3 = decompose_same_suit(
        [sc("SJ", 1), sc("SJ", 2), sc("7S", 3), sc("7S", 4), sc("7H", 5), sc("7H", 6)],
        "S",
        "7",
    )
    assert len(comps3) == 1 and comps3[0].kind == "tractor" and comps3[0].length == 3

    # Quad 8H 8H 8H 8H is two separate pairs, NOT a tractor
    comps4 = decompose_same_suit([sc("8H", 1), sc("8H", 2), sc("8H", 3), sc("8H", 4)], "S", "7")
    assert len(comps4) == 2 and all(c.kind == "pair" for c in comps4)
    print("[PASS] test_tractors_and_decomposition")


def test_calling_and_throw_and_follow():
    assert call_strength(["2H"], "2", 2) == (1, "H")
    assert call_strength(["2H", "2H"], "2", 2) == (2, "H")
    assert call_strength(["SJ", "SJ"], "2", 2) == (3, "NT")
    assert call_strength(["BJ", "BJ"], "2", 2) == (4, "NT")
    assert call_strength(["SJ"], "2", 2) is None  # single joker invalid in 2-deck
    assert call_strength(["SJ"], "2", 1) == (2, "NT")  # valid in 1-deck

    # Throw check: A K of hearts fails if opponent holds K? No, fails if opponent holds A!
    lead_cards = [sc("KH", 1), sc("QH", 2)]
    comps = decompose_same_suit(lead_cards, "S", "2")
    hands = [
        lead_cards,
        [sc("AH", 10)],
        [sc("3H", 11)],
        [sc("4H", 12)],
    ]
    beaten = check_throw_beaten(0, comps, "H", hands, "S", "2")
    assert beaten is not None and beaten.cards[0].alias == "QH"

    # Follow check: must follow pair when holding one (trump_rank=2, so 3H is non-trump)
    hand = [sc("5H", 1), sc("5H", 2), sc("8H", 3), sc("3H", 4)]
    lead = [sc("9H", 10), sc("9H", 11)]
    assert validate_shengji_follow(hand, [sc("8H", 3), sc("3H", 4)], lead, "S", "2") == "must_follow_pair"
    assert validate_shengji_follow(hand, [sc("5H", 1), sc("5H", 2)], lead, "S", "2") is None

    # Trick resolution: trump kill & over-trump
    trick = [
        (0, [sc("AH", 1)]),
        (1, [sc("3S", 2)]),
        (2, [sc("KH", 3)]),
        (3, [sc("2H", 4)]),  # off-suit level card beats 3S!
    ]
    assert resolve_shengji_trick(trick, "S", "2") == 3

    # Pair lead cannot be killed by two mismatched single trumps
    trick2 = [
        (0, [sc("9H", 1), sc("9H", 2)]),
        (1, [sc("AS", 3), sc("KS", 4)]),
        (2, [sc("3H", 5), sc("4H", 6)]),
        (3, [sc("3S", 7), sc("3S", 8)]),  # pair of trumps wins!
    ]
    assert resolve_shengji_trick(trick2, "S", "2") == 3

    # Kitty multiplier
    assert kitty_multiplier([sc("AS", 1)], "S", "2") == 2
    assert kitty_multiplier([sc("AS", 1), sc("AS", 2)], "S", "2") == 4
    assert kitty_multiplier([sc("AS", 1), sc("AS", 2), sc("KS", 3), sc("KS", 4)], "S", "2") == 8
    print("[PASS] test_calling_and_throw_and_follow")


def test_full_shengji_frames():
    rng = random.Random(123)
    room = ShengjiRoom(ShengjiConfig(num_decks=2, deal_card_delay=0.0), rng=rng)
    for s in range(4):
        ok, err = room.sit_down(s, f"p{s}", f"tok_{s}", f"SJPlayer{s}", s)
        assert ok and err is None

    for frame in range(5):
        for s in range(4):
            ok, err, _ = room.set_ready(s, action_id=f"sr-{frame}-{s}")
            assert ok and err is None
        assert room.phase == SPhase.CALLING
        assert sum(len(room.seats[s].hand) for s in range(4)) + len(room.kitty) == 108

        # Try calling on seat 0 if possible, else all pass (triggers kitty flip)
        for s in range(4):
            tr = room.trump_rank
            candidates = [c for c in room.seats[s].hand if c.rank == tr]
            if s == 0 and candidates:
                ok, err, _ = room.submit_call(s, [candidates[0].card_id])
                assert ok and err is None
            ok, err, _ = room.submit_call(s, [])
            if room.phase != SPhase.CALLING:
                break
        # Finish any remaining passes
        while room.phase == SPhase.CALLING:
            for s in range(4):
                if not room.seats[s].passed_call:
                    room.submit_call(s, [])
                    break

        assert room.phase == SPhase.BURYING
        dealer = room.dealer
        assert dealer is not None
        assert len(room.seats[dealer].hand) == 33
        bury_ids = [c.card_id for c in room.seats[dealer].hand[:8]]
        ok, err = room.submit_bury(dealer, bury_ids)
        assert ok and err is None
        assert room.phase == SPhase.PLAYING

        # Play all 25 single-card tricks
        tricks = 0
        while room.phase == SPhase.PLAYING:
            for _ in range(4):
                cur = room.current_turn
                hand = room.seats[cur].hand
                if not room.lead_cards:
                    cid = hand[0].card_id
                else:
                    ls = effective_suit(room.lead_cards[0], room.trump_suit, room.trump_rank)
                    same = [c for c in hand if effective_suit(c, room.trump_suit, room.trump_rank) == ls]
                    cid = (same[0] if same else hand[0]).card_id
                ok, err, _ = room.submit_play(cur, [cid], turn_seq=room.turn_seq)
                assert ok and err is None, f"Trick {tricks} seat {cur} failed: {err}"
            assert room.phase == SPhase.ROUND_END
            room.resolve_trick()
            tricks += 1

        assert tricks == 25
        assert room.phase == SPhase.FRAME_END
        res = room.finish_frame()
        assert "defenderScore" in res and "levelDelta" in res
        assert "defenderPointCards" in res and "kittyPointCards" in res
        assert "playScore" in res and "oldTeamLevelRanks" in res and "newTeamLevelRanks" in res
        if room.phase == SPhase.MATCH_OVER:
            break

    print("[PASS] test_full_shengji_frames (5 full 108-card frames, calling/burying/tricks/scoring/level-up)")


async def _recv_sync(ws) -> dict:
    import json
    while True:
        raw = await ws.recv()
        msg = json.loads(raw)
        if msg.get("type") == "SYNC":
            return msg


async def test_live_shengji_ws() -> None:
    import asyncio
    import json
    import socket
    import threading
    import time
    import uvicorn
    import websockets
    from server import create_app

    # Pick a free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cfg = ShengjiConfig(num_decks=1, deal_card_delay=0.0, last_round_delay=0.02, frame_end_delay=0.02)
    app = create_app(cfg, game_type="shengji", disconnect_grace=5.0)
    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(uv_cfg)
    srv.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(40):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                break
        except OSError:
            time.sleep(0.05)

    try:
        uri = f"ws://127.0.0.1:{port}/ws"
        clients = []
        tokens = []
        for s_idx in range(4):
            ws = await websockets.connect(uri)
            welcome = json.loads(await ws.recv())
            assert welcome["type"] == "WELCOME" and welcome["gameType"] == "shengji"
            tokens.append(welcome["token"])
            await _recv_sync(ws)
            await ws.send(json.dumps({"type": "SITDOWN", "seat": s_idx, "avatar": s_idx, "name": f"WS{s_idx}"}))
            sync = await _recv_sync(ws)
            clients.append(ws)

        # All ready (plus duplicate READY spam on seat 0)
        for s_idx, ws in enumerate(clients):
            aid = f"rdy-{s_idx}"
            await ws.send(json.dumps({"type": "READY", "actionId": aid}))
            if s_idx == 0:
                await ws.send(json.dumps({"type": "READY", "actionId": aid}))

        # Wait until CALLING, then have a player holding a level card call (else redeal until called)
        states = [None] * 4
        while True:
            for s_idx, ws in enumerate(clients):
                while True:
                    st = await _recv_sync(ws)
                    states[s_idx] = st
                    if st["phase"] == "CALLING":
                        break
            called = False
            for s_idx, ws in enumerate(clients):
                tr_r = states[s_idx]["trumpRank"]
                cands = [c for c in states[s_idx]["myHand"] if c["alias"][0] == tr_r or c["alias"] in ("SJ", "BJ")]
                if cands:
                    await ws.send(json.dumps({"type": "CALL", "cardIds": [cands[0]["id"]], "frameId": states[s_idx]["frameId"], "actionId": f"call-{s_idx}-{cands[0]['id']}"}))
                    called = True
                    break
            if called:
                break
            for s_idx, ws in enumerate(clients):
                await ws.send(json.dumps({"type": "CALL", "cardIds": [], "frameId": states[s_idx]["frameId"], "actionId": f"pass-rd-{s_idx}"}))

        # Wait a beat for the call to propagate, then all pass -> BURYING
        for s_idx, ws in enumerate(clients):
            await ws.send(json.dumps({"type": "CALL", "cardIds": [], "frameId": states[s_idx]["frameId"], "actionId": f"pass-{s_idx}"}))
        for s_idx, ws in enumerate(clients):
            while True:
                st = await _recv_sync(ws)
                states[s_idx] = st
                if st["phase"] == "BURYING":
                    break

        dealer = states[0]["dealer"]
        assert dealer is not None
        # Test mid-game reconnect on dealer!
        await clients[dealer].close()
        clients[dealer] = await websockets.connect(f"{uri}?token={tokens[dealer]}")
        w2 = json.loads(await clients[dealer].recv())
        assert w2["type"] == "WELCOME"
        dealer_state = await _recv_sync(clients[dealer])
        assert dealer_state["yourSeat"] == dealer and dealer_state["phase"] == "BURYING"
        assert len(dealer_state["myHand"]) == 18  # 12 + 6 kitty in 1-deck

        bury_ids = [c["id"] for c in dealer_state["myHand"][:6]]
        await clients[dealer].send(json.dumps({"type": "BURY", "cardIds": bury_ids, "frameId": dealer_state["frameId"]}))

        # Sync all into PLAYING
        for s_idx, ws in enumerate(clients):
            while True:
                st = await _recv_sync(ws)
                states[s_idx] = st
                if st["phase"] == "PLAYING":
                    break

        # Play all 12 tricks over live WebSockets
        for trick in range(12):
            for step in range(4):
                cur = states[0]["currentTurn"]
                cur_state = states[cur]
                hand = cur_state["myHand"]
                if not cur_state["leadCards"]:
                    cid = hand[0]["id"]
                else:
                    lead_a = cur_state["leadCards"][0]["alias"]
                    tr_r = cur_state["trumpRank"]
                    tr_s = cur_state["trumpSuit"]
                    ls = effective_suit(sc(lead_a, 0), tr_s, tr_r)
                    same = [c for c in hand if effective_suit(sc(c["alias"], c["id"]), tr_s, tr_r) == ls]
                    cid = (same[0] if same else hand[0])["id"]
                await clients[cur].send(json.dumps({
                    "type": "PLAY",
                    "cardIds": [cid],
                    "frameId": cur_state["frameId"],
                    "turnSeq": cur_state["turnSeq"],
                    "actionId": f"play-{trick}-{step}",
                }))
                # Drain one SYNC per client
                if step < 3:
                    for s_idx, ws in enumerate(clients):
                        states[s_idx] = await _recv_sync(ws)
            # Wait for trick resolve -> next PLAYING or READY_CHECK
            target_phases = {"READY_CHECK", "MATCH_OVER"} if trick == 11 else {"PLAYING"}
            for s_idx, ws in enumerate(clients):
                while True:
                    st = await _recv_sync(ws)
                    states[s_idx] = st
                    if st["phase"] in target_phases and (trick == 11 or len(st["currentTrick"]) == 0):
                        break

        assert states[0]["lastResult"] is not None
        assert states[0]["frameNum"] == 1

        # LEAVE resets cleanly to LOBBY
        await clients[0].send(json.dumps({"type": "LEAVE"}))
        for s_idx in (1, 2, 3):
            while True:
                st = await _recv_sync(clients[s_idx])
                if st["phase"] == "LOBBY":
                    break

        for ws in clients:
            await ws.close()
        print("[PASS] test_live_shengji_ws (4-client WS, reconnect, duplicate spam, full 1-deck frame, LEAVE)")
    finally:
        srv.should_exit = True
        t.join(timeout=3.0)


def test_slow_dealing_and_first_seat():
    assert ShengjiConfig().deal_card_delay == 0.14
    assert ShengjiConfig().last_card_auto_delay == 0.5
    # Game 1 first dealt seat is random across seeds
    first_seats = set()
    for seed in range(20):
        r = ShengjiRoom(ShengjiConfig(num_decks=2, deal_card_delay=0.14), rng=random.Random(seed))
        for s in range(4):
            r.sit_down(s, f"p{s}", f"tok_{s}", f"P{s}", s)
        for s in range(4):
            r.set_ready(s)
        assert r.phase == SPhase.DEALING
        first_seats.add(r.deal_start_seat)
    assert len(first_seats) >= 3, f"Game 1 first dealt seat should be random, got {first_seats}"

    # Verify round-robin card-by-card deal, calling allowed during DEALING, pass blocked during DEALING
    r = ShengjiRoom(ShengjiConfig(num_decks=1, deal_card_delay=0.14), rng=random.Random(42))
    for s in range(4):
        r.sit_down(s, f"p{s}", f"tok_{s}", f"P{s}", s)
    for s in range(4):
        r.set_ready(s)
    assert r.phase == SPhase.DEALING
    start = r.deal_start_seat
    ok, err, _ = r.submit_call(0, [])
    assert not ok and err == "still_dealing"
    s0, c0, d0 = r.deal_one_card()
    assert s0 == start and not d0
    s1, c1, d1 = r.deal_one_card()
    assert s1 == (start + 1) % 4 and not d1
    called_during_deal = False
    while not d1:
        seat, card, d1 = r.deal_one_card()
        if not called_during_deal and seat is not None and card is not None and card.rank == r.trump_rank:
            ok, err, _ = r.submit_call(seat, [card.card_id])
            assert ok and err is None
            called_during_deal = True
    assert r.phase == SPhase.CALLING
    # Complete game 1 to verify game 2 first dealt seat == dealer
    while r.phase == SPhase.CALLING:
        for s in range(4):
            if not r.seats[s].passed_call:
                r.submit_call(s, [])
                break
    assert r.phase == SPhase.BURYING
    d = r.dealer
    r.submit_bury(d, [c.card_id for c in r.seats[d].hand[:6]])
    while r.phase == SPhase.PLAYING:
        for _ in range(4):
            cur = r.current_turn
            hand = r.seats[cur].hand
            if not r.lead_cards:
                cid = hand[0].card_id
            else:
                ls = effective_suit(r.lead_cards[0], r.trump_suit, r.trump_rank)
                same = [c for c in hand if effective_suit(c, r.trump_suit, r.trump_rank) == ls]
                cid = (same[0] if same else hand[0]).card_id
            r.submit_play(cur, [cid])
        r.resolve_trick()
    r.finish_frame()
    assert r.phase == SPhase.READY_CHECK
    next_dealer = r.dealer
    for s in range(4):
        r.set_ready(s)
    assert r.phase == SPhase.DEALING
    assert r.deal_start_seat == next_dealer, f"Game 2 should deal to dealer {next_dealer} first, got {r.deal_start_seat}"
    print("[PASS] test_slow_dealing_and_first_seat (default 140ms/card, 0.5s last-card config, random game 1, dealer game 2+, call during deal)")


def test_throw_fail_lifecycle_and_defender_point_cards():
    # Verify default throw-fail delays (3.0s show, 0.0s clear — clear pause removed)
    assert ShengjiConfig().throw_fail_show_delay == 3.0
    assert ShengjiConfig().throw_fail_clear_delay == 0.0
    # Test defenderPointCards & THROW_FAILED lifecycle (SHOWING -> CLEARED -> PLAYING)
    r = ShengjiRoom(ShengjiConfig(num_decks=1, deal_card_delay=0.0))
    for s in range(4):
        r.sit_down(s, f"p{s}", f"t{s}", f"P{s}", s)
    r.phase = SPhase.PLAYING
    r.dealer = 0
    r.trump_suit = "S"
    r.trump_rank = "2"
    r.current_turn = 0
    r.leader = 0
    r.seats[0].hand = [sc("KH", 1), sc("QH", 2), sc("5H", 3)]
    r.seats[1].hand = [sc("AH", 10), sc("TH", 11)]
    r.seats[2].hand = [sc("3H", 12)]
    r.seats[3].hand = [sc("4H", 13)]
    # Seat 0 tries to throw KH + QH + 5H (all beaten by AH in seat 1)
    ok, err, ev = r.submit_play(0, [1, 2, 3])
    assert ok and err is None and ev["throwPending"] is True
    assert r.phase == SPhase.THROW_FAILED
    tf = r.throw_fail_pending
    assert tf is not None and tf["stage"] == "SHOWING"
    assert set(tf["failedCardIds"]) == {1, 2, 3}
    assert len(r.seats[0].hand) == 3  # Not removed yet during SHOWING
    # Clear for 0.5s
    r.clear_failed_throw()
    assert r.throw_fail_pending["stage"] == "CLEARED"
    # Commit forced play (smallest beaten component = 5H)
    ev2 = r.commit_failed_throw()
    assert ev2 is not None and [c["alias"] for c in ev2["cards"]] == ["5H"]
    assert r.phase == SPhase.PLAYING and r.throw_fail_pending is None
    assert r.current_turn == 1 and len(r.seats[0].hand) == 2
    # Finish trick so defender (seat 1) wins 5H (5 pts)
    r.submit_play(1, [10])
    r.submit_play(2, [12])
    r.submit_play(3, [13])
    r.resolve_trick()
    assert r.defender_score == 5
    assert [c.alias for c in r.defender_point_cards] == ["5H"]
    assert [c["alias"] for c in r.snapshot_for_seat(0)["defenderPointCards"]] == ["5H"]
    print("[PASS] test_throw_fail_lifecycle_and_defender_point_cards")


def test_laps_redeal_nt_and_autoplay():
    from shengji_engine import level_to_laps, level_to_rank
    from auto_play import choose_double_hearts_play, choose_shengji_bury, choose_shengji_play
    from game_engine import Card, DoubleHeartsRoom, GameConfig, GamePhase

    # 1. Lap wrapping past A -> 2 with laps incremented
    assert level_to_rank(14) == "A" and level_to_laps(14) == 0
    assert level_to_rank(15) == "2" and level_to_laps(15) == 1
    assert level_to_rank(16) == "3" and level_to_laps(16) == 1
    assert level_to_rank(27) == "A" and level_to_laps(27) == 1
    assert level_to_rank(28) == "2" and level_to_laps(28) == 2

    # 2. Game 1 all-pass triggers REDEAL; Game 2 all-pass plays NT (无主)
    r = ShengjiRoom(ShengjiConfig(num_decks=1, deal_card_delay=0.0), rng=random.Random(10))
    for s in range(4):
        r.sit_down(s, f"p{s}", f"tok_{s}", f"P{s}", s)
    for s in range(4):
        r.set_ready(s)
    assert r.phase == SPhase.CALLING and r.dealer is None
    res = r.expire_calling()
    assert res["redeal"] is True and r.phase == SPhase.CALLING and r.dealer is None

    # Set dealer to simulate Game 2+: all pass -> trump_suit == "NT"
    r.dealer = 0
    r.trump_suit = None
    r.call_seat = None
    r.phase = SPhase.CALLING
    res2 = r.expire_calling()
    assert res2["redeal"] is False and r.trump_suit == "NT" and r.phase == SPhase.BURYING

    # 3. Compact auto-play produces strictly legal plays for both games
    bury_ids = choose_shengji_bury(r, 0)
    assert len(bury_ids) == 6
    ok, err = r.submit_bury(0, bury_ids)
    assert ok and err is None
    sj_ids = choose_shengji_play(r, r.current_turn)
    assert len(sj_ids) >= 1
    ok, err, _ = r.submit_play(r.current_turn, sj_ids)
    assert ok and err is None

    # DoubleHearts auto-play
    dh = DoubleHeartsRoom(GameConfig(num_decks=1, deal_card_delay=0.0), rng=random.Random(5))
    for s in range(4):
        dh.sit_down(s, f"p{s}", f"dtok_{s}", f"D{s}", s)
    dh.phase = GamePhase.PLAYING
    dh.first_round = False
    dh.current_turn = 0
    dh.leader = 0
    dh.cards_remaining = 2
    dh.seats[0].hand = [Card(1, "Q", "S"), Card(2, "2", "C")]
    dh.seats[1].hand = [Card(3, "K", "C"), Card(4, "3", "C")]
    dh.seats[2].hand = [Card(5, "A", "C"), Card(6, "4", "C")]
    dh.seats[3].hand = [Card(7, "J", "C"), Card(8, "5", "C")]
    dh_ids = choose_double_hearts_play(dh, 0)
    assert dh_ids == [2], f"Expected safe 2C lead instead of QS, got {dh_ids}"
    print("[PASS] test_laps_redeal_nt_and_autoplay")


def test_dealer_kitty_visibility():
    r = ShengjiRoom(ShengjiConfig(num_decks=1, deal_card_delay=0.0), rng=random.Random(7))
    for s in range(4):
        r.sit_down(s, f"p{s}", f"k_{s}", f"P{s}", s)
    # Set dealer to simulate Game 2+: kitty must stay hidden during DEALING & CALLING even for dealer
    r.dealer = 1
    r.phase = SPhase.DEALING
    assert r.snapshot_for_seat(1)["kitty"] is None
    assert r.snapshot_for_seat(0)["kitty"] is None
    r.phase = SPhase.CALLING
    r.kitty = [sc("5H", 90), sc("TH", 91), sc("KH", 92), sc("3C", 93), sc("4C", 94), sc("6C", 95)]
    for s in range(4):
        assert r.snapshot_for_seat(s)["kitty"] is None

    # During BURYING, only dealer sees kitty
    r.phase = SPhase.BURYING
    assert len(r.snapshot_for_seat(1)["kitty"]) == 6
    for s in (0, 2, 3, None):
        assert r.snapshot_for_seat(s)["kitty"] is None

    # During PLAYING, THROW_FAILED, ROUND_END, FRAME_END, dealer sees buried kitty; others get None
    expected_aliases = ["5H", "TH", "KH", "3C", "4C", "6C"]
    for ph in (SPhase.PLAYING, SPhase.THROW_FAILED, SPhase.ROUND_END, SPhase.FRAME_END):
        r.phase = ph
        dk = r.snapshot_for_seat(1)["kitty"]
        assert dk is not None and [c["alias"] for c in dk] == expected_aliases, f"Failed for dealer in {ph}"
        for s in (0, 2, 3, None):
            assert r.snapshot_for_seat(s)["kitty"] is None, f"Leaked kitty to seat {s} in {ph}"

    print("[PASS] test_dealer_kitty_visibility")


if __name__ == "__main__":
    import asyncio
    test_effective_suit_and_order()
    test_tractors_and_decomposition()
    test_calling_and_throw_and_follow()
    test_full_shengji_frames()
    test_slow_dealing_and_first_seat()
    test_throw_fail_lifecycle_and_defender_point_cards()
    test_laps_redeal_nt_and_autoplay()
    test_dealer_kitty_visibility()
    asyncio.run(test_live_shengji_ws())
    print("\nALL SHENGJI TESTS PASSED!")
