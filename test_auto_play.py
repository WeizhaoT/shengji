"""DoubleHearts 托管: fixed simple rules from high to low, and the game never asks the AI for an absent player."""
import asyncio
import json
import random
import time
import unittest
from unittest.mock import patch

from fastapi import WebSocket

import server
from auto_play import _dh_legal, autopilot_double_hearts
from game_engine import Card, GameConfig, GamePhase, round_result
from training import env

NO_AI = AssertionError("the AI must not play for an absent player")


def position(hand: str, trick: str, first_round=False):
    """`trick`: plays so far, e.g. "9C 2C" or "8SS 4S7S"; the asked seat is 0. A doubled suit letter means a pair."""
    def cards(text, start=0):
        out = []
        for word in text.split():
            out += [word[:2], word[0] + word[2]] if len(word) == 3 else [word[i:i + 2] for i in range(0, len(word), 2)]
        return [Card(start + i, a[0], a[1], 0) for i, a in enumerate(out)]
    room, plays = env.new_room("dh", 1), trick.split()
    room.seats[0].hand = cards(hand)
    room.leader = room.current_turn = -len(plays) % 4
    room.current_trick = [((room.leader + k) % 4, cards(p, 100 + 10 * k)) for k, p in enumerate(plays)]
    room.lead_cards = list(room.current_trick[0][1]) if plays else []
    room.first_round, room.phase, room.current_turn = first_round, GamePhase.PLAYING, 0
    return room


class RuleTest(unittest.TestCase):
    def check(self, want: str, hand: str, trick: str, **k):
        room = position(hand, trick, **k)
        name = {c.card_id: c.alias for c in room.seats[0].hand}
        self.assertEqual(sorted(name[i] for i in autopilot_double_hearts(room, 0)), sorted(want.split()), (hand, trick))

    def test_follows_with_the_highest_card_below_the_best_on_the_table(self):
        self.check("6C", "4C 5C 6C KC 2D", "2C 9C")  # from a real frame: the AI played 4C
        self.check("6D", "2D 5D 6D 9D", "7D 4D 8H")  # 8H does not count
        self.check("TS", "3S TS AS", "TS 4S")  # an equal card does not beat it
        self.check("QS", "3S QS", "KS")

    def test_discards_from_high_to_low(self):
        hand, order = "2S 4S 5S 6S 8S", []
        while hand:
            room = position(hand, "TD")
            name = {c.card_id: c.alias for c in room.seats[0].hand}
            order.append(name[autopilot_double_hearts(room, 0)[0]])
            hand = " ".join(a for a in hand.split() if a != order[-1])
        self.assertEqual(order, ["8S", "6S", "5S", "4S", "2S"])  # from a real frame: the AI played 6 2 4 5 8
        self.check("AC", "AC KH QS 2S", "TD")
        self.check("KH", "KC KH KS 3S", "TD")
        self.check("QS", "QC QS QD", "3H")

    def test_takes_the_trick_only_when_it_must(self):
        self.check("KC", "7C 9C KC", "3C 4C 5C")
        self.check("7C", "7C 9C KC", "3C 4C")
        self.check("KS", "QS KS", "3S")

    def test_two_cards(self):
        self.check("9S 9S", "4SS 9SS KSS 2D", "TSS")
        self.check("6S KD", "6S KD 3D JH", "TSS")
        self.check("AC KD", "AC KD 3D JH", "TSS")
        self.check("4S 6S", "4S 6S 8S KD", "TSS")  # any two spades beat a pair, so the lowest

    def test_leads_low_and_worthless(self):
        self.check("3S", "3S 5C KH QS JD", "")
        self.check("3S 3S", "3SS 5C KH", "")
        self.check("5H", "5H KH QS", "")

    def test_first_round_keeps_to_the_rules(self):
        self.check("AD", "AD KH QS", "2C 3C", first_round=True)

    def test_every_play_is_legal_and_quick(self):
        slowest = 0.0
        for seed in range(12):
            room = env.new_room("dh", seed, decks=1 + seed % 2)
            env.prepare(room, [env.make_agent("fast")] * 4)
            while room.phase == GamePhase.PLAYING:
                seat, start = room.current_turn, time.perf_counter()
                ids = autopilot_double_hearts(room, seat)
                slowest = max(slowest, time.perf_counter() - start)
                trick = [c for _, c in room.current_trick]
                if trick and len(trick[0]) == 1:
                    card = next(c for c in room.seats[seat].hand if c.card_id in ids)
                    for p in _dh_legal(room, seat):
                        if p[0].rank_value > card.rank_value and p[0].suit == card.suit:  # a higher one would take the trick
                            self.assertEqual(round_result(trick + [p], room.leader), seat)
                env.submit(room, seat, ids)  # raises on an illegal play
        self.assertLess(slowest, 0.1)


class ServerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        config = GameConfig(num_decks=2, deal_card_delay=0, last_card_auto_delay=0, auto_play_delay=0, last_round_delay=0,
                            end_showing_delay=0, frame_end_delay=0)
        self.manager = server.ConnectionManager(config, log_callback=lambda message: None)
        self.addAsyncCleanup(self.manager.shutdown)
        self.connections = []
        for seat in range(4):
            async def receive():
                return {"type": "websocket.connect"}

            async def send(event):
                pass
            self.connections.append(await self.manager.connect(WebSocket({"type": "websocket"}, receive, send), None))
            await self.manager.handle_message(self.connections[seat], json.dumps(
                {"type": "SITDOWN", "seat": seat, "name": f"Bot{seat}", "avatar": seat, "frameId": self.manager.room.frame_id}))
        room = self.manager.room
        for seat in range(4):
            room.set_ready(seat)
        env.prepare(room, [env.make_agent("fast")] * 4)

    async def test_absent_players_get_the_simple_rules(self):
        room = self.manager.room
        for s in room.seats:
            s.auto_play = True
        with patch.object(server, "ai_dh_play", side_effect=NO_AI):
            self.manager._on_turn_ready()
            for _ in range(400):
                await asyncio.sleep(0.01)
                if len(room.trick_history) >= 5:
                    break
        self.assertGreaterEqual(len(room.trick_history), 5)

    async def test_running_out_of_time_does_not_ask_the_ai(self):
        room = self.manager.room
        seat, cards = room.current_turn, len(room.seats[room.current_turn].hand)
        with patch.object(server, "ai_dh_play", side_effect=NO_AI):
            await self.manager._turn_timeout_worker(room.frame_epoch, room.turn_seq, seat, 0)
        self.assertLess(len(room.seats[seat].hand), cards)

    async def test_an_ai_seat_takes_the_longer_of_delay_and_thinking(self):
        manager, room = self.manager, self.manager.room
        seat = room.current_turn
        for think, delay in ((0.3, 0.3), (0.1, 0.4), (0.4, 0.1)):
            def slow(view, seat, *_, **version):
                time.sleep(think)
                return [1]

            answered = asyncio.Event()

            async def send_json(conn_id, message):
                if message["type"] == "AI_ACTION":
                    answered.set()

            with patch.object(server, "ai_dh_play", slow), patch.object(manager, "_send_json", send_json):
                start = time.perf_counter()
                await manager.handle_message(self.connections[seat], json.dumps(
                    {"type": "AI_SUGGEST", "mode": "PLAY", "frameId": room.frame_id, "turnSeq": room.turn_seq, "delay": 1000 * delay}))
                await asyncio.wait_for(answered.wait(), 3)
            self.assertAlmostEqual(time.perf_counter() - start, max(think, delay), delta=0.09)

    async def test_the_test_button_still_asks_the_ai(self):
        with patch.object(server, "ai_dh_play", return_value=[1]) as ai:
            self.assertEqual(self.manager._snapshot_search(0)(), [1])
        ai.assert_called_once()


if __name__ == "__main__":
    unittest.main()
