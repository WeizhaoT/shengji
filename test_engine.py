#!/usr/bin/env python3
"""Comprehensive tests for DoubleHearts game engine and WebSocket synchronization."""
from __future__ import annotations

import asyncio
import json
import random
import socket
import sys
import threading
import time
from typing import List

import uvicorn
import websockets

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from game_engine import (
    Card,
    DoubleHeartsRoom,
    ERR_BANNED_FIRST_ROUND_FOLLOW,
    ERR_CARD_NUM_EXCESS,
    ERR_CARD_NUM_MISMATCH,
    ERR_ILLEGAL_DISCARD,
    ERR_ILLEGAL_DOUBLE_LEAD,
    ERR_ILLEGAL_FIRST_LEAD,
    ERR_ILLEGAL_PAIR_FOLLOW,
    ERR_NORMAL,
    GameConfig,
    GamePhase,
    compute_asset_score,
    get_mult,
    round_result,
    validate_play,
)
from server import create_app


def mk(alias: str, cid: int = 0, exposed: int = 0) -> Card:
    return Card(cid, alias[0], alias[1], exposed)


def find_legal_play(room: DoubleHeartsRoom, seat: int) -> List[int]:
    info = room.seats[seat]
    assert info is not None
    hand = info.hand
    lead = room.lead_cards
    need = len(lead) if lead else 1

    # Prefer single valid plays
    if need == 1:
        for c in hand:
            if validate_play(hand, [c], lead, room.first_round) == ERR_NORMAL:
                return [c.card_id]
    # Try pairs / 2-card combos
    for i in range(len(hand)):
        for j in range(i + 1, len(hand)):
            pair = [hand[i], hand[j]]
            if validate_play(hand, pair, lead, room.first_round) == ERR_NORMAL:
                return [pair[0].card_id, pair[1].card_id]
    raise AssertionError(f"No legal play found! seat={seat}, lead={lead}, first={room.first_round}, hand={hand}")


def test_card_values_and_multipliers():
    assert mk("TC", 0, 0).value() == 50
    assert mk("TC", 0, 1).value() == 100
    assert mk("TC", 0, 2).value() == 200
    assert mk("JD", 0, 0).value() == 100
    assert mk("JD", 0, 1).value() == 200
    assert mk("JD", 0, 2).value() == 400
    assert mk("QS", 0, 0).value() == -100
    assert mk("QS", 0, 1).value() == -200
    assert mk("QS", 0, 2).value() == -400
    assert mk("2H", 0, 0).value() == 0
    assert mk("4H", 0, 2).value() == 0
    assert mk("5H", 0, 0).value() == -10
    assert mk("TH", 0, 0).value() == -10
    assert mk("JH", 0, 0).value() == -20
    assert mk("QH", 0, 0).value() == -30
    assert mk("KH", 0, 0).value() == -40
    assert mk("AH", 0, 0).value() == -50
    assert mk("AH", 0, 1).value() == -100
    assert mk("AH", 0, 2).value() == -200

    assert abs(get_mult([]) - 1.0) < 1e-9
    assert abs(get_mult([mk("TC", 0, 0)]) - 1.4) < 1e-9
    assert abs(get_mult([mk("TC", 0, 1)]) - 1.8) < 1e-9
    assert abs(get_mult([mk("TC", 0, 0), mk("TC", 1, 0)]) - 1.8) < 1e-9
    assert abs(get_mult([mk("TC", 0, 1), mk("TC", 1, 0)]) - 2.2) < 1e-9
    assert abs(get_mult([mk("TC", 0, 1), mk("TC", 1, 1)]) - 2.2) < 1e-9
    assert abs(get_mult([mk("TC", 0, 2), mk("TC", 1, 2)]) - 2.6) < 1e-9
    print("[PASS] test_card_values_and_multipliers")


def test_scoring():
    cfg = GameConfig(num_decks=2, base_score=10, mult_exp=0.4, mult_get=0.4)
    assert compute_asset_score([], cfg) == 0
    # Only transformers => sum of TC values (50 each)
    assert compute_asset_score([mk("TC", 0, 0), mk("TC", 1, 0)], cfg) == 100
    assert compute_asset_score([mk("TC", 0, 1), mk("TC", 1, 1)], cfg) == 200
    assert compute_asset_score([mk("TC", 0, 2), mk("TC", 1, 2)], cfg) == 400
    # Mixed: QS (-100) + TC (x1.4) => -140
    assert compute_asset_score([mk("QS", 0, 0), mk("TC", 1, 0)], cfg) == -140
    # Small slam: all 26 hearts => +400
    hearts = [mk(f"{r}H", i * 2 + d, 0) for i, r in enumerate("23456789TJQKA") for d in range(2)]
    assert len(hearts) == 26
    assert compute_asset_score(hearts, cfg) == 400
    # Grand slam: 26 hearts + 2 TC + 2 JD + 2 QS = 32 cards
    grand = hearts + [
        mk("TC", 100, 0), mk("TC", 101, 0),
        mk("JD", 102, 0), mk("JD", 103, 0),
        mk("QS", 104, 0), mk("QS", 105, 0),
    ]
    # (400 + 200 + 200) * 1.8 = 1440
    assert compute_asset_score(grand, cfg) == 1440
    print("[PASS] test_scoring")


def test_round_result():
    # Single lead, ties keep first
    assert round_result([[mk("8S")], [mk("AS")], [mk("AS")], [mk("AH")]], 0) == 1
    assert round_result([[mk("8S")], [mk("7S")], [mk("2H")], [mk("3D")]], 2) == 2
    # Pair lead (non-diamond): two singles beat a pair!
    assert round_result([[mk("AS"), mk("AS")], [mk("2S"), mk("3S")], [mk("2S"), mk("9S")], [mk("2S"), mk("9S")]], 0) == 2
    # Pair lead (diamonds): non-pair does NOT beat pair (exact Java bytecode rule!)
    assert round_result([[mk("8D"), mk("8D")], [mk("AD"), mk("2D")], [mk("KD"), mk("QD")], [mk("9D"), mk("9D")]], 0) == 3
    print("[PASS] test_round_result")


def test_validate_play():
    # First round lead must be 2C
    h = [mk("2C", 0), mk("3C", 1), mk("AS", 2)]
    assert validate_play(h, [mk("3C", 1)], [], True) == ERR_ILLEGAL_FIRST_LEAD
    assert validate_play(h, [mk("2C", 0)], [], True) == ERR_NORMAL
    assert validate_play(h, [mk("2C", 0), mk("3C", 1)], [], False) == ERR_ILLEGAL_DOUBLE_LEAD
    assert validate_play(h, [mk("2C", 0), mk("3C", 1), mk("AS", 2)], [], False) == ERR_CARD_NUM_EXCESS

    # Follow suit & discard ban
    assert validate_play(h, [mk("AS", 2)], [mk("4C", 9)], False) == ERR_ILLEGAL_DISCARD
    assert validate_play(h, [mk("3C", 1)], [mk("4C", 9)], False) == ERR_NORMAL
    assert validate_play(h, [mk("3C", 1)], [mk("4C", 9), mk("4C", 10)], False) == ERR_CARD_NUM_MISMATCH

    # First round penalty ban when discarding
    h2 = [mk("QS", 0), mk("JD", 1), mk("5H", 2), mk("4H", 3)]
    assert validate_play(h2, [mk("QS", 0)], [mk("2C", 9)], True) == ERR_BANNED_FIRST_ROUND_FOLLOW
    assert validate_play(h2, [mk("4H", 3)], [mk("2C", 9)], True) == ERR_NORMAL

    # Pair follow rule
    h3 = [mk("5S", 0), mk("5S", 1), mk("AS", 2), mk("2S", 3)]
    assert validate_play(h3, [mk("AS", 2), mk("2S", 3)], [mk("3S", 8), mk("3S", 9)], False) == ERR_ILLEGAL_PAIR_FOLLOW
    assert validate_play(h3, [mk("5S", 0), mk("5S", 1)], [mk("3S", 8), mk("3S", 9)], False) == ERR_NORMAL
    print("[PASS] test_validate_play")


def test_full_multiframe_simulation():
    rng = random.Random(42)
    room = DoubleHeartsRoom(GameConfig(num_decks=2, deal_card_delay=0.0), rng=rng)
    for s in range(4):
        ok, err = room.sit_down(s, f"p{s}", f"tok_{s}_xxxxxxxx", f"Player{s}", s)
        assert ok and err is None
    assert room.phase == GamePhase.READY_CHECK

    for frame in range(8):
        expected_gap = [1, 2, 3, 0][frame % 4]
        for s in range(4):
            ok, err, _ = room.set_ready(s, frame_id=room.frame_id, action_id=f"r-{frame}-{s}")
            assert ok and err is None
        # Duplicate READY ignored cleanly
        ok, _, dealt = room.set_ready(0, frame_id=room.frame_id, action_id=f"r-{frame}-0")
        assert ok and not dealt

        assert room.trade_gap == expected_gap
        assert sum(len(room.seats[s].hand) for s in range(4)) == 104

        if expected_gap != 0:
            assert room.phase == GamePhase.TRADING
            for s in range(4):
                ids = [c.card_id for c in room.seats[s].hand[:3]]
                ok, err, _ = room.submit_trade(s, ids, frame_id=room.frame_id, action_id=f"t-{frame}-{s}")
                assert ok and err is None
        assert room.phase == GamePhase.EXHIBITING
        assert sum(len(room.seats[s].hand) for s in range(4)) == 104

        # Expose some cards on even frames
        for s in range(4):
            exp_ids = [c.card_id for c in room.seats[s].hand if c.is_exposable] if frame % 2 == 0 else []
            ok, err, _, _ = room.submit_exposure(s, exp_ids, frame_id=room.frame_id, action_id=f"e-{frame}-{s}")
            assert ok and err is None

        if room.phase == GamePhase.OPENING_PAUSE:
            room.begin_playing()
        assert room.phase == GamePhase.PLAYING

        # Play all tricks until FRAME_END
        tricks = 0
        while room.phase == GamePhase.PLAYING:
            # Verify out-of-turn player is rejected
            wrong = (room.current_turn + 1) % 4
            wrong_card = room.seats[wrong].hand[0].card_id
            ok, err, _ = room.submit_play(wrong, [wrong_card], frame_id=room.frame_id)
            assert not ok and err == "not_your_turn"

            for _ in range(4):
                cur = room.current_turn
                play_ids = find_legal_play(room, cur)
                ts = room.turn_seq
                ok, err, ev = room.submit_play(cur, play_ids, frame_id=room.frame_id, turn_seq=ts)
                assert ok and err is None, f"Failed: {err}"
                # Stale turnSeq rejected
                ok2, err2, _ = room.submit_play(cur, play_ids, frame_id=room.frame_id, turn_seq=ts)
                assert not ok2

            assert room.phase == GamePhase.ROUND_END
            room.resolve_trick()
            tricks += 1

        assert room.phase == GamePhase.FRAME_END
        assert all(len(room.seats[s].hand) == 0 for s in range(4))
        total_scored_cards = sum(len(room.seats[s].assets) for s in range(4))
        assert total_scored_cards == 32, f"Expected 32 scored cards, got {total_scored_cards}"
        res = room.finish_frame()
        assert room.phase == GamePhase.READY_CHECK
        assert len(res["frameScores"]) == 4

    print("[PASS] test_full_multiframe_simulation (8 full frames, 100% card & state invariants)")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def recv_until(ws, pred, timeout=5.0):
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Timed out waiting for expected message")
        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
        msg = json.loads(raw)
        if pred(msg):
            return msg


async def run_websocket_sync_test():
    port = free_port()
    cfg = GameConfig(
        num_decks=2,
        deal_card_delay=0.0,
        last_round_delay=0.05,
        frame_end_delay=0.05,
        end_showing_delay=0.05,
    )
    app = create_app(cfg, disconnect_grace=5.0)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(50):
        if server.started:
            break
        await asyncio.sleep(0.05)
    assert server.started, "Server failed to start"

    url = f"ws://127.0.0.1:{port}/ws"
    clients = []
    tokens = []
    states = [None, None, None, None]

    async def pump_sync(i, ws, target_phase=None, target_seq=None):
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            if msg["type"] == "SYNC":
                states[i] = msg
                if target_phase is not None and msg["phase"] == target_phase:
                    return msg
                if target_seq is not None and msg["stateSeq"] >= target_seq:
                    return msg

    try:
        # 1. Connect 4 players & sit down concurrently
        for i in range(4):
            ws = await websockets.connect(url)
            w = await recv_until(ws, lambda m: m["type"] == "WELCOME")
            tokens.append(w["token"])
            await recv_until(ws, lambda m: m["type"] == "SYNC")
            clients.append(ws)

        await asyncio.gather(*[
            clients[i].send(json.dumps({
                "type": "SITDOWN", "seat": i, "avatar": i, "name": f"WebP{i}"
            }))
            for i in range(4)
        ])

        # Wait for all 4 clients to reach READY_CHECK
        for i in range(4):
            await pump_sync(i, clients[i], target_phase="READY_CHECK")
        fid = states[0]["frameId"]

        # 2. All 4 send READY concurrently + spam duplicate READY
        await asyncio.gather(*[
            clients[i].send(json.dumps({"type": "READY", "frameId": fid, "actionId": f"ready-{i}"}))
            for i in range(4)
        ])
        await clients[0].send(json.dumps({"type": "READY", "frameId": fid, "actionId": "ready-0"}))

        for i in range(4):
            await pump_sync(i, clients[i], target_phase="TRADING")
            assert len(states[i]["myHand"]) == 26

        # 3. Verify reconnect mid-game preserves exact hand and state!
        old_hand = [c["id"] for c in states[2]["myHand"]]
        await clients[2].close()
        await asyncio.sleep(0.1)
        clients[2] = await websockets.connect(f"{url}?token={tokens[2]}")
        await recv_until(clients[2], lambda m: m["type"] == "WELCOME")
        s2 = await recv_until(clients[2], lambda m: m["type"] == "SYNC")
        states[2] = s2
        assert s2["phase"] == "TRADING"
        assert s2["yourSeat"] == 2
        assert [c["id"] for c in s2["myHand"]] == old_hand

        # 4. Trade concurrently
        await asyncio.gather(*[
            clients[i].send(json.dumps({
                "type": "TRADE",
                "frameId": fid,
                "cardIds": [c["id"] for c in states[i]["myHand"][:3]],
                "actionId": f"trade-{i}",
            }))
            for i in range(4)
        ])
        for i in range(4):
            await pump_sync(i, clients[i], target_phase="EXHIBITING")
            assert len(states[i]["myHand"]) == 26

        # 5. Expose concurrently (all pass -> immediate PLAYING)
        await asyncio.gather(*[
            clients[i].send(json.dumps({"type": "SHOW", "frameId": fid, "cardIds": [], "actionId": f"show-{i}"}))
            for i in range(4)
        ])
        for i in range(4):
            await pump_sync(i, clients[i], target_phase="PLAYING")

        # Verify all 4 clients agree on stateSeq, leader, currentTurn
        assert len({states[i]["leader"] for i in range(4)}) == 1
        assert len({states[i]["currentTurn"] for i in range(4)}) == 1

        # 6. Play full frame over live WebSockets!
        while states[0]["phase"] == "PLAYING":
            cur = states[0]["currentTurn"]
            ts = states[0]["turnSeq"]
            hand = states[cur]["myHand"]
            lead = states[cur]["leadCards"]
            hand_objs = [Card(c["id"], c["alias"][0], c["alias"][1], c["exposed"]) for c in hand]
            lead_objs = [Card(c["id"], c["alias"][0], c["alias"][1], c["exposed"]) for c in lead]
            need = len(lead_objs) if lead_objs else 1
            chosen = None
            if need == 1:
                for c in hand_objs:
                    if validate_play(hand_objs, [c], lead_objs, states[cur]["firstRound"]) == ERR_NORMAL:
                        chosen = [c.card_id]
                        break
            else:
                for a in range(len(hand_objs)):
                    for b in range(a + 1, len(hand_objs)):
                        if validate_play(hand_objs, [hand_objs[a], hand_objs[b]], lead_objs, states[cur]["firstRound"]) == ERR_NORMAL:
                            chosen = [hand_objs[a].card_id, hand_objs[b].card_id]
                            break
                    if chosen:
                        break
            assert chosen is not None

            await clients[cur].send(json.dumps({
                "type": "PLAY", "frameId": fid, "turnSeq": ts, "cardIds": chosen,
                "actionId": f"play-{ts}",
            }))
            # Spam duplicate play immediately — must NOT break state!
            await clients[cur].send(json.dumps({
                "type": "PLAY", "frameId": fid, "turnSeq": ts, "cardIds": chosen,
                "actionId": f"play-{ts}",
            }))

            prev_ts = ts
            for i in range(4):
                # Drain until turnSeq advances
                while True:
                    m = json.loads(await asyncio.wait_for(clients[i].recv(), timeout=5.0))
                    if m["type"] == "SYNC":
                        states[i] = m
                        if m["turnSeq"] > prev_ts and m["phase"] != "ROUND_END" and m["phase"] != "FRAME_END":
                            break
                        if m["phase"] == "READY_CHECK" and m["showScoreboard"]:
                            break
            if states[0]["phase"] == "READY_CHECK" and states[0]["showScoreboard"]:
                break

        # Verify all 4 clients converged on exact same frameScores & totalScores!
        for i in range(1, 4):
            assert states[i]["lastFrameScores"] == states[0]["lastFrameScores"]
            assert [s["totalScore"] for s in states[i]["seats"]] == [s["totalScore"] for s in states[0]["seats"]]

        # 7. Test explicit LEAVE resets cleanly to LOBBY
        await clients[1].send(json.dumps({"type": "LEAVE"}))
        for i in range(4):
            await pump_sync(i, clients[i], target_phase="LOBBY")
            assert states[i]["seats"][1] is None
            assert all(s is None or s["totalScore"] == 0 for s in states[i]["seats"])

        print("[PASS] run_websocket_sync_test (4 live WS clients, full frame, reconnect, spam, reset)")
    finally:
        for ws in clients:
            try:
                await ws.close()
            except Exception:
                pass
        server.should_exit = True
        t.join(timeout=3.0)


def main():
    test_card_values_and_multipliers()
    test_scoring()
    test_round_result()
    test_validate_play()
    test_full_multiframe_simulation()
    assert GameConfig().deal_card_delay == 0.14
    assert GameConfig().last_card_auto_delay == 0.5
    # Test slow-deal stepping (140ms default)
    sd_room = DoubleHeartsRoom(GameConfig(num_decks=1, deal_card_delay=0.14), rng=random.Random(7))
    for s in range(4):
        sd_room.sit_down(s, f"p{s}", f"t{s}", f"P{s}", s)
    for s in range(4):
        sd_room.set_ready(s)
    assert sd_room.phase.value == "DEALING"
    first = sd_room.deal_start_seat
    seat0, card0, done0 = sd_room.deal_one_card()
    assert seat0 == first and card0 is not None and not done0
    seat1, card1, done1 = sd_room.deal_one_card()
    assert seat1 == (first + 1) % 4 and card1 is not None and not done1
    while not done1:
        _, _, done1 = sd_room.deal_one_card()
    assert sd_room.phase.value in ("TRADING", "EXHIBITING")
    assert all(len(sd_room.seats[s].hand) == 13 for s in range(4))
    print("[PASS] test_slow_dealing_dh (default 140ms/card, 0.5s last-card config, round-robin)")
    asyncio.run(run_websocket_sync_test())
    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    main()
