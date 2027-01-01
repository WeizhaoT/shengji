"""Exercise the real game message handlers with in-memory WebSockets."""
import asyncio
import json
import math
import time
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import WebSocket

import server
import shengji_bot
from shengji_engine import SCard, SPhase, ShengjiConfig


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        config = ShengjiConfig(
            deal_card_delay=0, last_round_delay=0, frame_end_delay=0,
            last_card_auto_delay=0, ai_call_delay=0, call_timeout=0,
            throw_fail_show_delay=0, throw_fail_clear_delay=0,
        )
        self.manager = server.ShengjiConnectionManager(config, log_callback=lambda message: None)
        self.addAsyncCleanup(self.manager.shutdown)
        self.room = self.manager.room
        self.room.rng.seed(42)
        self.connections, self.messages = [], []
        for seat in range(4):
            messages = asyncio.Queue()
            self.messages.append(messages)

            async def receive():
                return {"type": "websocket.connect"}

            async def send(event, q=messages):
                if "text" in event:
                    msg = json.loads(event["text"])
                    if msg["type"] in ("AI_ACTION", "REJECT", "ENDFRAME"):
                        q.put_nowait(msg)

            socket = WebSocket({"type": "websocket"}, receive, send)
            self.connections.append(await self.manager.connect(socket, None))
            await self.send(seat, "SITDOWN", seat=seat, name=f"Bot{seat}", avatar=seat)

    async def send(self, player, action, **fields):
        data = {"type": action, "frameId": self.room.frame_id, **fields}
        await self.manager.handle_message(self.connections[player], json.dumps(data))

    async def play_suggestion(self, seat, mode):
        await self.send(seat, "AI_SUGGEST", mode=mode, turnSeq=self.room.turn_seq)
        answer = await asyncio.wait_for(self.messages[seat].get(), 15)  # the searched kitty takes a while on a busy computer
        self.assertEqual(answer["type"], "AI_ACTION", answer)
        self.assertEqual(answer["mode"], mode)
        self.assertEqual(answer["frameId"], self.room.frame_id)
        self.assertEqual(answer["turnSeq"], self.room.turn_seq)
        await self.send(seat, mode, cardIds=answer["cardIds"], turnSeq=answer["turnSeq"])
        self.assertTrue(self.messages[seat].empty(), "decision was rejected by server")

    async def test_full_hand_from_four_clients(self):
        health = self.manager.health_payload()
        self.assertEqual(health["botVersion"], server.SHENGJI_BOT_VERSION)
        self.assertEqual(health["seated"], 4)
        room = self.room
        for seat in range(4):
            await self.send(seat, "READY")
        self.assertEqual(room.phase, SPhase.CALLING)
        for i in range(24):
            if room.phase != SPhase.CALLING:
                break
            if not room.seats[i % 4].passed_call:
                await self.play_suggestion(i % 4, "CALL")
        self.assertEqual(room.phase, SPhase.BURYING)
        await self.play_suggestion(room.dealer, "BURY")
        self.assertEqual(room.phase, SPhase.PLAYING)
        # Bound the test by iteration count for reproducible, fast decisions.
        play = server.ai_sj_play
        with patch.object(server, "ai_sj_play", lambda view, seat, budget, version: play(view, seat, math.inf, 4, version)):
            for _ in range(100):
                await self.play_suggestion(room.current_turn, "PLAY")
                if room.phase == SPhase.ROUND_END:
                    await asyncio.wait_for(self.manager._frame_task, 2)
                if room.phase != SPhase.PLAYING:
                    break
        for queue in self.messages:
            event = await asyncio.wait_for(queue.get(), 2)
            self.assertEqual(event["type"], "ENDFRAME")
            self.assertIn("levelDelta", event["result"])

    @unittest.skipUnless(server.SHENGJI_BOT_VERSION == "v2", "v2 declaration policy")
    async def test_delayed_call_reconsiders_new_partner_suit(self):
        room = self.room
        room.trump_rank, room.phase = "2", SPhase.CALLING
        cards = "2C 2C BJ SJ AS KS QS 8S 6S".split()
        room.seats[0].hand = [SCard(i, a) for i, a in enumerate(cards)]
        room.seats[2].hand = [SCard(30, "2S")]
        before = shengji_bot.ai_sj_call(room, 0)
        self.assertEqual(before, [0, 1])
        await self.send(2, "CALL", cardIds=[30])
        self.assertIsNotNone(self.manager._sj_call_meta(0, before))
        await self.manager._sj_ai_call_suggest_task(
            self.connections[0], 0, room.frame_id, room.frame_epoch, before, 0)
        self.assertEqual(self.messages[0].get_nowait()["cardIds"], [])

    def set_up_play(self):
        room = self.room
        room.phase, room.dealer = SPhase.PLAYING, 0
        room.current_turn = room.leader = 0
        room.trump_suit, room.trump_rank = "H", "2"
        for i in range(4):
            room.seats[i].hand = [SCard(i, f"{3+i}S")]

    async def test_stale_play_during_throw_warning_is_ignored(self):
        self.set_up_play()
        room = self.room
        search = self.manager._snapshot_search(0)
        room.phase = SPhase.THROW_FAILED  # frame and turn IDs have not changed
        await self.manager._ai_search_suggest_task(
            self.connections[0], 0, room.frame_id, room.turn_seq, search)
        self.assertTrue(self.messages[0].empty())

    async def timed(self, think, delay, request):
        """Seconds until seat 0 gets the AI's answer when the AI thinks for `think` s and the page asks for `delay` s."""
        def slow(view, seat, *_, **version):
            time.sleep(think)
            return [c.card_id for c in self.room.seats[seat].hand][:1]

        with patch.object(server, "ai_sj_play", slow), patch.object(server, "ai_sj_bury", slow):
            start = time.perf_counter()
            await self.send(0, "AI_SUGGEST", turnSeq=self.room.turn_seq, delay=1000 * delay, **request)
            answer = await asyncio.wait_for(self.messages[0].get(), 5)
        self.assertEqual(answer["mode"], request["mode"])
        return time.perf_counter() - start

    async def test_an_action_takes_the_longer_of_delay_and_thinking(self):
        self.set_up_play()
        for mode, phase in (("PLAY", SPhase.PLAYING), ("BURY", SPhase.BURYING)):
            self.room.phase = phase
            for think, delay in ((0.3, 0.3), (0.1, 0.4), (0.4, 0.1), (0.2, 0)):
                self.assertAlmostEqual(await self.timed(think, delay, {"mode": mode}), max(think, delay), delta=0.09)

    async def test_a_pass_waits_too_and_calls_do_not_add_up(self):
        room = self.room
        room.trump_rank, room.phase, room.config.ai_call_delay = "2", SPhase.CALLING, 0.3
        for ids, delay, want in (([], 0.2, 0.2), ([], 0, 0), ([0, 1], 0.1, 0.3), ([0, 1], 0.4, 0.4)):
            room.seats[0].hand = [SCard(i, "2C") for i in range(2)]
            with patch.object(server, "ai_sj_call", return_value=ids):
                self.assertAlmostEqual(await self.timed(0, delay, {"mode": "CALL"}), want, delta=0.09)

    async def test_auto_play_thinks_while_its_delay_runs(self):
        self.set_up_play()
        self.room.seats[0].auto_play, self.room.config.auto_play_delay = True, 0.3

        def slow(view, seat, *_, **version):
            time.sleep(0.3)
            return [0]

        with patch.object(server, "ai_sj_play", slow):
            start = time.perf_counter()
            self.manager._on_turn_ready()
            await asyncio.wait_for(self.manager._auto_play_task, 2)
        self.assertEqual(self.room.current_turn, 1)
        self.assertAlmostEqual(time.perf_counter() - start, 0.3, delta=0.09)

    async def test_strange_delays_are_harmless(self):
        for given, want in ((None, 0), ("5", 0), (-3, 0), (float("nan"), 0), (250, 0.25), (1e12, 60)):
            self.assertEqual(self.manager._requested_wait({"delay": given}), want)

    async def test_auto_play_finishes_broadcast_on_slow_socket(self):
        self.set_up_play()
        self.room.seats[0].auto_play = True
        self.room.config.auto_play_delay = 0

        async def slow_write():
            await asyncio.sleep(0)

        sync = AsyncMock(side_effect=slow_write)
        with patch.object(self.manager, "broadcast_sync", sync):
            self.manager._on_turn_ready()
            await asyncio.wait_for(self.manager._auto_play_task, 2)
        self.assertEqual(self.room.current_turn, 1)
        sync.assert_awaited_once()
