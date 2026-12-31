"""Four bots at one table (`server.py --bots`): they play whole frames, see only their own hands, and stop on request."""
import asyncio
import json
import math
import unittest
from unittest.mock import patch

import advanced_ai
import dh_ai_v5
import server
import server_gui
import shengji_ai_net
import shengji_ai_v15
from bot_table import Bot, BotTable, bot_names
from game_engine import DoubleHeartsRoom, GameConfig
from shengji_engine import ShengjiConfig, ShengjiRoom

QUICK = dict(deal_card_delay=0.001, last_card_auto_delay=0, auto_play_delay=0, last_round_delay=0.001, frame_end_delay=0)


class Page:
    """The socket of a watching page."""

    client = None

    def __init__(self):
        self.synced = {}
        self.replies = []

    async def accept(self):
        pass

    async def close(self, code=1000, reason=""):
        pass

    async def send_text(self, text):
        msg = json.loads(text)
        if msg["type"] == "SYNC":
            self.synced = msg
        elif msg["type"] == "REPLAY":
            self.replies.append(msg)


class BotTableTest(unittest.IsolatedAsyncioTestCase):
    async def open(self, manager, between_frames=60.0):
        self.manager, self.logged, self.records = manager, [], []
        manager._log_callback = self.logged.append
        manager.play_logger.record = lambda kind, record: self.records.append({"type": kind, **record})
        self.addAsyncCleanup(manager.shutdown)
        manager.bot_table = self.table = BotTable(manager, delay=0.001, between_frames=between_frames)
        self.seen_by_bots = []
        read = Bot.send_text

        async def listen(bot, text):
            self.seen_by_bots.append((bot.seat, json.loads(text)))
            await read(bot, text)

        spy = patch.object(Bot, "send_text", listen)
        spy.start()
        self.addCleanup(spy.stop)
        await self.table.open()
        self.page = Page()
        return manager.room

    async def watch(self):
        self.conn = await self.manager.connect(self.page, None)

    async def send(self, kind, **fields):
        await self.manager.handle_message(self.conn, json.dumps({"type": kind, **fields}))

    async def until(self, true, seconds=60):
        for _ in range(int(seconds / 0.005)):
            if true():
                return
            await asyncio.sleep(0.005)
        self.fail(f"nothing happened in {seconds} s: {self.manager.room.phase}, {self.logged[-5:]}")

    def moves(self):
        room = self.manager.room
        return 4 * len(room.trick_history) + len(room.current_trick)

    async def stands_still(self):
        await asyncio.sleep(0.05)
        before = self.manager.room.state_seq, self.moves()
        await asyncio.sleep(0.3)
        self.assertEqual((self.manager.room.state_seq, self.moves()), before)

    async def whole_frame(self, room):
        self.assertTrue(all(room.seats))
        self.assertEqual(len({s.name for s in room.seats}), 4)
        await self.stands_still()  # nobody is watching yet
        await self.watch()
        await self.until(lambda: self.moves() >= 6)

        await self.send("PAUSE", paused=True)
        self.assertTrue(self.page.synced["botTable"]["paused"])
        version = advanced_ai.bot_version(room)
        self.assertEqual(self.page.synced["botTable"]["versions"], [version] * 4)
        await self.stands_still()
        # A watcher can neither play nor take a seat.
        hands = [len(s.hand) for s in room.seats]
        seat = room.current_turn
        await self.send("PLAY", cardIds=[room.seats[seat].hand[0].card_id], turnSeq=room.turn_seq)
        await self.send("SITDOWN", seat=0, name="x", avatar=0)
        await self.send("LEAVE")
        self.assertEqual([len(s.hand) for s in room.seats], hands)
        # Every move so far can be shown again, with all hands.
        frame = self.page.synced["botTable"]["frames"][-1]
        self.assertEqual(frame["steps"], self.moves() + 1)
        for step in range(frame["steps"]):
            await self.send("REPLAY", frameId=frame["frameId"], step=step)
        await self.send("REPLAY", frameId=frame["frameId"], step=frame["steps"])  # not played yet
        views = [r["view"] for r in self.page.replies]
        self.assertEqual(len(views), frame["steps"])
        for step, view in enumerate(views):
            self.assertEqual(len(view["currentTrick"]), 0 if step == 0 else (step - 1) % 4 + 1)
        cards = [sum(len(s["hand"]) for s in view["seats"]) for view in views]
        self.assertEqual(cards[0], sum(len(h) for h in room.initial_hands) or cards[0])
        self.assertEqual(sorted(cards, reverse=True), cards)
        self.assertEqual(len(set(cards)), len(cards))
        self.assertEqual([len(s["hand"]) for s in views[-1]["seats"]], hands)

        await self.send("PAUSE", paused=False)
        moved = self.moves()
        await self.until(lambda: self.moves() > moved)
        await self.manager.disconnect(self.conn)  # the page is closed: the table waits
        await self.stands_still()
        await self.watch()

        await self.until(lambda: room.frame_num == 1)
        frame = self.page.synced["botTable"]["frames"][-1]
        self.assertEqual(frame["steps"], 4 * len(room.trick_history) + 1)
        self.assertEqual(room.phase.value, "READY_CHECK")
        await self.send("NEXT")  # without waiting for the time between frames
        await self.until(lambda: self.moves() >= 1 and room.phase.value == "PLAYING", 30)
        self.assertEqual(len(self.page.synced["botTable"]["frames"]), 2)

        # The log says which AI played, what it chose in how much time, and how many deals it looked at.
        self.assertEqual([r["botVersion"] for r in self.records if r["type"] == "frame_start"], [version] * 2)
        tricks = [r["plays"] for r in self.records if r["type"] == "trick"][:frame["steps"] // 4]
        self.assertEqual(len(tricks), frame["steps"] // 4)
        for plays in tricks[:-1]:  # the last cards play themselves
            for play in plays:
                self.assertGreaterEqual(play["ai"]["seconds"], 0)
                if "deals" in play["ai"]:
                    self.assertLessEqual(play["ai"]["deals"], 1)
        asked = [play for plays in tricks for play in plays if "ai" in play]
        self.assertGreater(sum(sorted(play["cards"]) == play["ai"]["cards"] for play in asked), 0.9 * len(asked))  # a throw can fail

        self.assertEqual([line for line in self.logged if "托管" in line], [])
        synced = [(seat, msg) for seat, msg in self.seen_by_bots if msg["type"] == "SYNC"]
        self.assertGreater(len(synced), 400)
        for seat, msg in synced:
            self.assertTrue(msg["yourSeat"] in (seat, None))
            self.assertFalse({"godMode", "godKitty", "botTable"} & set(msg))
            self.assertFalse(any("hand" in s for s in msg["seats"] if s))
            if msg.get("kitty") and msg["phase"] not in ("READY_CHECK", "MATCH_OVER"):
                self.assertEqual(msg["dealer"], seat)

    async def test_double_hearts(self):
        room = await self.open(server.ConnectionManager(GameConfig(end_showing_delay=0, **QUICK)))
        quick = {"ai_dh_play": lambda view, seat: server.autopilot_double_hearts(view, seat),
                 "ai_dh_trade": lambda view, seat: [c.card_id for c in view.seats[seat].hand[:3]], "ai_dh_expose": lambda view, seat: []}
        with patch.multiple(server, **quick):
            await self.whole_frame(room)

    async def test_shengji(self):
        room = await self.open(server.ShengjiConnectionManager(ShengjiConfig(
            ai_call_delay=0.001, call_timeout=5, throw_fail_show_delay=0, throw_fail_clear_delay=0, **QUICK)))
        play = server.ai_sj_play
        with patch.object(server, "ai_sj_play", lambda view, seat, budget: play(view, seat, math.inf, 1)):
            await self.whole_frame(room)

    async def test_the_real_ai_starts_a_frame(self):
        room = await self.open(server.ConnectionManager(GameConfig(end_showing_delay=0, **QUICK)))
        await self.watch()
        await self.until(lambda: self.moves() >= 3)
        self.assertEqual([line for line in self.logged if "托管" in line], [])

    async def test_a_fault_in_the_ai_does_not_stop_the_game(self):
        room = await self.open(server.ConnectionManager(GameConfig(end_showing_delay=0, **QUICK)))
        quick = {"ai_dh_play": lambda view, seat: [], "ai_dh_expose": lambda view, seat: [],
                 "ai_dh_trade": lambda view, seat: [c.card_id for c in view.seats[seat].hand[:3]]}
        with patch.multiple(server, **quick):
            await self.watch()
            await self.until(lambda: self.moves() >= 8)
        self.assertTrue(any("the AI gave no move" in line for line in self.logged))

    async def test_an_ordinary_table_never_stands_still(self):
        manager = server.ConnectionManager(GameConfig(**QUICK), log_callback=None)
        self.addAsyncCleanup(manager.shutdown)
        self.assertFalse(manager.held)
        page = Page()
        conn = await manager.connect(page, None)
        for kind in ("PAUSE", "NEXT", "REPLAY"):
            await manager.handle_message(conn, json.dumps({"type": kind, "paused": True, "frameId": 0, "step": 0}))
        self.assertFalse(manager.held)
        self.assertNotIn("botTable", page.synced)
        self.assertEqual(page.replies, [])


class VersionTest(unittest.TestCase):
    def test_the_name_says_if_a_weaker_ai_steps_in(self):
        dh, sj = DoubleHeartsRoom(GameConfig()), ShengjiRoom(ShengjiConfig())
        with patch.multiple(advanced_ai, DH_BOT_VERSION="v5", SHENGJI_BOT_VERSION="v15"):
            self.assertEqual((advanced_ai.bot_version(dh), advanced_ai.bot_version(sj)), ("v5", "v15"))
            with patch.object(dh_ai_v5, "NETS", None), patch.object(shengji_ai_net, "NET", None):
                self.assertEqual((advanced_ai.bot_version(dh), advanced_ai.bot_version(sj)), ("v4（v5 不可用）", "v15（缺大网络）"))
            with patch.object(shengji_ai_v15, "KERNEL", None):
                self.assertEqual(advanced_ai.bot_version(sj), "v15（缺编译器）")
        with patch.multiple(advanced_ai, DH_BOT_VERSION="net", SHENGJI_BOT_VERSION="v15_classic"):
            self.assertEqual((advanced_ai.bot_version(dh), advanced_ai.bot_version(sj)), ("v2＋网络", "v15 传统"))
            one_deck = DoubleHeartsRoom(GameConfig(num_decks=1))
            self.assertEqual(advanced_ai.bot_version(one_deck), "v2（v2＋网络 不可用）")


class ManagerPageTest(unittest.TestCase):
    def test_the_choice_reaches_the_server(self):
        manager = server_gui.InstanceManager()
        parsed = server_gui._validate_payload({"game_type": "shengji", "port": 24001, "bot_delay_ms": 1200})
        inst, err = manager.add_instance(**parsed)
        self.assertIsNone(err)
        command = inst.config.to_command()
        self.assertEqual(command[command.index("--bots") + 1], "1200")
        self.assertEqual(inst.to_dict("127.0.0.1")["botDelayMs"], 1200)
        self.assertNotIn("bot_delay_ms", inst.config.to_prefs())  # the next server is an ordinary one again
        self.assertNotEqual(manager.free_port(24001), 24001)
        ordinary, _ = manager.add_instance(**server_gui._validate_payload({"port": 24002}))
        self.assertNotIn("--bots", ordinary.config.to_command())

    def test_names(self):
        self.assertGreater(len(set(bot_names())), 40)


if __name__ == "__main__":
    unittest.main()
