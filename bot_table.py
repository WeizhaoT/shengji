"""Four bots at one table, and pages that only watch them (`server.py --bots MS`).

Each bot has a connection of its own, like the ?test=1 page: it is sent what its seat may see and acts through the
same messages as a person. The watching pages are sent every hand, can stop the table and can step back through
what was played; nothing of that reaches the bots. They choose which version of the AI plays on each seat. The table also
stands still while nobody is watching.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import advanced_ai
from advanced_ai import bot_choices, bot_version
from game_engine import DoubleHeartsRoom

NAMES_FILE = Path(__file__).parent / "static" / "js" / "bot_names.js"
KEPT_FRAMES = 12  # how many frames can be replayed
OVER = ("LOBBY", "READY_CHECK", "MATCH_OVER")


def bot_names() -> List[str]:
    names = re.findall(r'"([\u4e00-\u9fff]{2,4})"', NAMES_FILE.read_text(encoding="utf-8"))
    return names if len(set(names)) >= 4 else ["Bot 1", "Bot 2", "Bot 3", "Bot 4"]


class Bot:
    """One bot, and at the same time the "socket" that the server writes this seat's messages to."""

    client = None  # no network address

    def __init__(self, table: "BotTable", seat: int) -> None:
        self.table = table
        self.seat = seat
        self.conn_id = ""
        self.view: Dict[str, Any] = {}  # the last SYNC: only what this seat may see
        self.asked = ""  # the question that was last put to the AI, so that each is asked once
        self.tasks: Set[asyncio.Task] = set()

    async def accept(self) -> None:
        pass

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.forget()

    async def send_text(self, text: str) -> None:
        msg = json.loads(text)
        if msg["type"] == "SYNC":
            self.view = msg
            self.consider()
        elif msg["type"] == "AI_ACTION":
            self.answer(msg)
        elif msg["type"] == "REJECT":
            self.stuck(f"the server refused its move ({msg.get('reason')})")

    def forget(self) -> None:
        """Drop everything that is planned: the bot looks at the table afresh when play goes on."""
        for task in self.tasks:
            task.cancel()
        self.asked = ""

    def say(self, kind: str, wait: float = 0.0, **fields: Any) -> None:
        async def act() -> None:
            if wait > 0:
                await asyncio.sleep(wait)
            await self.table.manager.handle_message(self.conn_id, message)

        message = json.dumps({"type": kind, "frameId": self.view.get("frameId"), **fields})
        task = asyncio.create_task(act())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def todo(self) -> Optional[Tuple[str, str, Dict[str, Any], float]]:
        """What the game wants from this seat now: (key, message type, its fields, seconds to wait first)."""
        v, me = self.view, self.view["seats"][self.seat]
        phase, frame = v["phase"], v["frameId"]
        ask = {"delay": 1000 * self.table.delay}
        if me is None or me["autoPlay"] or me["autoPlayOnce"]:
            return None
        if phase in OVER and not me["ready"]:
            finished = bool(v.get("showScoreboard") or v.get("lastResult"))
            return f"ready-{frame}-{phase}", "READY", {}, self.table.between_frames if finished else 0.3
        if phase == "TRADING" and not me["tradeSubmitted"]:
            return f"trade-{frame}", "AI_SUGGEST", {"mode": "TRADE", **ask}, 0
        if phase == "EXHIBITING" and not me["hasShown"]:
            return f"expose-{frame}", "AI_SUGGEST", {"mode": "EXPOSE", **ask}, 0
        if phase == "DEALING" and any(c["alias"] in ("SJ", "BJ") or c["alias"][0] == v.get("trumpRank") for c in v["myHand"]):
            return f"deal-{frame}-{v['callStrength']}-{len(v['myHand'])}", "AI_SUGGEST", {"mode": "CALL"}, min(self.table.delay, 0.45)
        if phase == "CALLING" and not me["passedCall"]:
            return f"call-{frame}-{v['callStrength']}", "AI_SUGGEST", {"mode": "CALL", **ask}, 0
        if phase == "BURYING" and v["dealer"] == self.seat:
            return f"bury-{frame}", "AI_SUGGEST", {"mode": "BURY", **ask}, 0
        if phase == "PLAYING" and v["currentTurn"] == self.seat and v["myHand"]:
            return f"play-{frame}-{v['turnSeq']}", "AI_SUGGEST", {"mode": "PLAY", "turnSeq": v["turnSeq"], **ask}, 0
        return None

    def consider(self) -> None:
        todo = None if self.table.manager.held else self.todo()
        if todo is None or todo[0] == self.asked:
            return
        if self.view["phase"] == "DEALING" and self.tasks:
            return  # every card dealt raises the question again: one at a time
        self.asked, kind, fields, wait = todo
        self.say(kind, wait, **fields)

    def answer(self, msg: Dict[str, Any]) -> None:
        mode, ids = msg["mode"], msg["cardIds"]
        if self.table.manager.held or msg["frameId"] != self.view["frameId"]:
            return
        if mode == "CALL":
            if ids or self.view["phase"] == "CALLING":  # nobody can pass while the cards are being dealt
                self.say("CALL", cardIds=ids)
        elif mode in ("TRADE", "EXPOSE"):
            self.say("SHOW" if mode == "EXPOSE" else mode, cardIds=ids)
        elif ids:
            self.say(mode, cardIds=ids, turnSeq=msg["turnSeq"])
        else:
            self.stuck("the AI gave no move")

    def stuck(self, why: str) -> None:
        """The game must not stop for good because of a fault in an AI: say so in the log, and let 托管 finish the frame."""
        todo = self.todo()
        if todo is not None and todo[0] == self.asked and self.view["phase"] in ("BURYING", "PLAYING"):
            self.table.manager.log(f"Seat {self.seat}: {why} -> 托管 for the rest of this frame")
            self.say("SET_AUTO", mode="once")


class BotTable:
    def __init__(self, manager: Any, delay: float = 1.2, between_frames: float = 12.0) -> None:
        self.manager = manager
        self.delay = delay  # seconds a move takes at least, thinking included
        self.between_frames = between_frames  # seconds to look at the result
        self.paused = False
        self.bots: List[Bot] = []
        default = advanced_ai.DH_BOT_VERSION if isinstance(manager.room, DoubleHeartsRoom) else advanced_ai.SHENGJI_BOT_VERSION
        self.playing: List[str] = [default] * 4  # the AI of each seat, as in advanced_ai.bot_choices
        self.chosen = self.playing  # the same, but already changed while a newly chosen AI is being loaded
        self.versions: List[str] = [default] * 4  # the names of those that play; they say if a weaker one has to step in
        self.loading: Optional[asyncio.Task] = None
        self.frames: deque = deque(maxlen=KEPT_FRAMES)  # {"frameId", "frameNum", "steps": [state as JSON, ...]}

    async def open(self) -> None:
        self.manager.stop_clock()  # until somebody watches
        self.versions = await self.load(self.playing)
        names, avatars = random.sample(bot_names(), 4), random.sample(range(20), 4)
        for seat in range(4):
            bot = Bot(self, seat)
            self.bots.append(bot)
            bot.conn_id = await self.manager.connect(bot, None)
            await self.manager.handle_message(bot.conn_id, json.dumps(
                {"type": "SITDOWN", "seat": seat, "name": names[seat], "avatar": avatars[seat]}))

    async def load(self, versions: List[str]) -> List[str]:
        """Get these AIs ready, in a thread because that can take a while, and return their names."""
        return await asyncio.to_thread(lambda: [bot_version(self.manager.room, v) for v in versions])

    async def choose(self, versions: Any) -> None:
        """From their next move on the four seats are played by these AIs. A bot that is thinking already still answers itself."""
        if not isinstance(versions, list) or len(versions) != 4 or not all(isinstance(v, str) for v in versions) or set(versions) - set(bot_choices(self.manager.room)):
            return
        self.chosen = versions
        await self.manager.broadcast_sync()

        async def change() -> None:
            try:
                names, failed = await self.load(versions), None
            except Exception as e:  # the table goes on with the AIs that it has
                names, failed = [], f"{type(e).__name__}: {e}"
            async with self.manager._get_lock():
                if self.chosen is not versions:
                    return  # the choice has been changed again
                if failed:
                    self.chosen = self.playing
                    self.manager.log(f"AI versions {versions} cannot be loaded: {failed}")
                else:
                    self.playing, self.versions = versions, names
                    self.manager.log("AI versions by seat: " + ", ".join(names))
                await self.manager.broadcast_sync()

        self.loading = asyncio.create_task(change())

    def version_names(self) -> str:
        """For the log: one name, or the four by seat."""
        return self.versions[0] if len(set(self.versions)) == 1 else " / ".join(self.versions)

    def is_bot(self, conn_id: str) -> bool:
        return isinstance(self.manager.sockets.get(conn_id), Bot)

    @property
    def watchers(self) -> int:
        return sum(not isinstance(ws, Bot) for ws in self.manager.sockets.values())

    async def update_hold(self) -> None:
        """Stop or restart the game, and tell everybody, after `paused` or the watchers changed. Call it under the room lock."""
        hold = self.paused or not self.watchers
        if hold == self.manager.held:
            return
        if hold:
            self.manager.stop_clock()
            for bot in self.bots:
                bot.forget()
        else:
            self.manager.restart_clock()
        await self.manager.broadcast_sync()  # which also makes the bots look at the table again

    async def take(self, conn_id: str, msg: Dict[str, Any]) -> bool:
        """Handle a message here, under the room lock, if it is not one for the game. A watcher cannot play or sit down."""
        kind = msg.get("type")
        if self.is_bot(conn_id):
            return self.manager.held and kind != "SITDOWN"  # a move that crossed a pause: the bot will think again
        if kind == "PAUSE":
            self.paused = bool(msg.get("paused"))
            await self.update_hold()
        elif kind == "NEXT" and self.manager.room.phase.value in OVER:
            self.paused = False
            await self.update_hold()
            for bot in self.bots:
                bot.forget()
                todo = bot.todo()
                if todo is not None:
                    bot.asked = todo[0]
                    bot.say("READY")
        elif kind == "VERSIONS":
            await self.choose(msg.get("versions"))
        elif kind == "REPLAY":
            await self.replay(conn_id, msg.get("frameId"), msg.get("step"))
        return kind != "SYNC_REQUEST"

    async def replay(self, conn_id: str, frame_id: Any, step: Any) -> None:
        for frame in self.frames:
            if frame["frameId"] == frame_id and isinstance(step, int) and 0 <= step < len(frame["steps"]):
                await self.manager._send_json(conn_id, {
                    "type": "REPLAY", "frameId": frame_id, "step": step, "view": json.loads(frame["steps"][step])})

    def watched_state(self) -> Dict[str, Any]:
        """What the watching pages are sent: every hand, and what can be replayed."""
        view = self.manager.room.snapshot_for_seat(None, reveal_all=True)
        self.record(view)
        frames = [{"frameId": f["frameId"], "frameNum": f["frameNum"], "steps": len(f["steps"])} for f in self.frames]
        choices = list(bot_choices(self.manager.room).items())
        return {**view, "botTable": {"paused": self.paused, "frames": frames, "versions": self.versions, "chosen": self.chosen,
                                     "loading": self.chosen is not self.playing, "choices": choices}}

    def record(self, view: Dict[str, Any]) -> None:
        """Keep the state after every move: step 0 is the start of play, step 4k the k-th trick once it is complete."""
        if view["phase"] not in ("PLAYING", "ROUND_END"):
            return
        step = 4 * len(self.manager.room.trick_history) + len(view["currentTrick"])
        if step == 0 and not (self.frames and self.frames[-1]["frameId"] == view["frameId"]):
            self.frames.append({"frameId": view["frameId"], "frameNum": view["frameNum"] + 1, "steps": []})
        if self.frames and self.frames[-1]["frameId"] == view["frameId"] and step == len(self.frames[-1]["steps"]):
            self.frames[-1]["steps"].append(json.dumps({**view, "versions": self.versions}, ensure_ascii=False))
