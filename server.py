#!/usr/bin/env python3
"""Authoritative multi-game HTML5 WebSocket server (DoubleHearts & Shengji).

Single-threaded asyncio event loop eliminates every thread/latch race condition
from the original Java Server.jar. All game timers are bound to `frame_epoch`
and explicitly cancelled on disconnect/reset so stale callbacks can never
corrupt a new frame.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import ipaddress
import json
import os
import secrets
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from advanced_ai import (
    DH_BOT_VERSION,
    SHENGJI_BOT_VERSION,
    ai_dh_expose,
    ai_dh_play,
    ai_dh_trade,
    ai_sj_bury,
    ai_sj_call,
    ai_sj_play,
    clone_sj_view_for_ai,
)
from auto_play import autopilot_double_hearts
from bot_table import BotTable
from game_engine import DoubleHeartsRoom, GameConfig, GamePhase
from shengji_ai_v8 import SEARCH as SJ_SEARCH
from shengji_engine import ShengjiConfig, ShengjiRoom, SPhase, call_strength, level_to_laps

STATIC_DIR = Path(__file__).parent / "static"
LOGS_DIR = Path(__file__).parent / "logs"
SJ_PLAY_BUDGET = 1.6 if SHENGJI_BOT_VERSION == "v2" else 2.2


class _PlayLogger:
    """Append-only UTF-8 JSONL card-play logger for post-game AI review."""

    def __init__(
        self,
        game_type: str,
        port: int = 0,
        log_dir: Optional[Path] = None,
        enabled: bool = False,
    ) -> None:
        self.game_type = game_type
        self.port = port
        self.log_dir = Path(log_dir) if log_dir is not None else LOGS_DIR
        self.enabled = enabled
        self._lock = threading.Lock()

    def _file_path(self) -> Path:
        day = datetime.now().strftime("%Y%m%d")
        return self.log_dir / f"{self.game_type}_p{self.port}_{day}.jsonl"

    def record(self, event_type: str, payload: dict) -> Optional[Path]:
        if not self.enabled:
            return None
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "type": event_type,
            "gameType": self.game_type,
            "port": self.port,
            **payload,
        }
        try:
            with self._lock:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                path = self._file_path()
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                return path
        except Exception:
            return None


def _default_stdout_log(message: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {message}", flush=True)


def _parse_bool_param(val: Optional[str]) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def _is_loopback_host(host: Optional[str]) -> bool:
    """Return True strictly if `host` is a loopback address (same machine as server)."""
    if not host:
        return False
    raw = host.strip().lower()
    if raw == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(raw)
        if ip.is_loopback:
            return True
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return ip.ipv4_mapped.is_loopback
        return False
    except ValueError:
        return False


class BaseConnectionManager:
    """Shared WebSocket connection, token, reconnect grace, and shutdown plumbing."""

    game_type: str = "double_hearts"

    def __init__(
        self,
        room: Any,
        disconnect_grace_seconds: float = 15.0,
        log_callback: Optional[Callable[[str], None]] = None,
        play_logger: Optional[_PlayLogger] = None,
    ) -> None:
        self.room = room
        self.disconnect_grace_seconds = disconnect_grace_seconds
        self._log_callback = log_callback if log_callback is not None else _default_stdout_log
        self.play_logger = play_logger or _PlayLogger(self.game_type, enabled=False)
        self.sockets: Dict[str, WebSocket] = {}
        self.conn_tokens: Dict[str, str] = {}
        self.token_conns: Dict[str, str] = {}
        self.conn_god: Dict[str, bool] = {}
        self.thoughts: Dict[tuple, dict] = {}  # what the AI answered in this trick, for the log: see _noted
        self._frame_task: Optional[asyncio.Task] = None
        self._auto_play_task: Optional[asyncio.Task] = None
        self._turn_timer_task: Optional[asyncio.Task] = None
        self._call_timer_task: Optional[asyncio.Task] = None
        self._call_timer_gen: int = 0
        self._disconnect_tasks: Dict[str, asyncio.Task] = {}
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self.bot_table: Optional[BotTable] = None  # set when four bots play and everybody else watches
        self._hold: Optional[asyncio.Event] = None  # while the game stands still

    def log(self, message: str) -> None:
        if self._log_callback is not None:
            try:
                self._log_callback(message)
            except Exception:
                pass

    async def shutdown(self) -> None:
        """Cancel all pending timers and close active WebSocket connections cleanly."""
        self._cancel_frame_task()
        for task in list(self._disconnect_tasks.values()):
            if not task.done():
                task.cancel()
        self._disconnect_tasks.clear()
        sockets = list(self.sockets.values())
        self.sockets.clear()
        self.conn_tokens.clear()
        self.token_conns.clear()
        self.conn_god.clear()
        for ws in sockets:
            try:
                await ws.close(code=1001, reason="Server shutting down")
            except Exception:
                pass

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    @property
    def held(self) -> bool:
        return self._hold is not None

    @contextlib.asynccontextmanager
    async def _next_step(self):
        """The room lock for a step that the game takes by itself: it waits while the game stands still."""
        while True:
            while self._hold is not None:
                await self._hold.wait()
            async with self._get_lock():
                if self._hold is None:
                    yield
                    return

    def stop_clock(self) -> None:
        """Let the game stand still: no timer runs and `_next_step` waits. Players' own messages still count."""
        self._hold = asyncio.Event()
        self._cancel_auto_play_task()
        self._cancel_turn_timer()
        self._cancel_call_timer()
        self._cancel_pending_ai_calls()

    def restart_clock(self) -> None:
        if self._hold is not None:
            self._hold.set()
            self._hold = None
        self._start_call_timer()
        self._on_turn_ready()

    def _start_call_timer(self) -> None:
        """Only 升级 has a time limit for calling."""

    def _cancel_pending_ai_calls(self) -> None:
        """Only 升级 has calls that wait."""

    @staticmethod
    def _cancel_other_task(task: Optional[asyncio.Task]) -> None:
        # A worker advancing the turn must finish its own outgoing sync,
        # even if sending the next WebSocket message yields to the loop.
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def _cancel_turn_timer(self) -> None:
        self._cancel_other_task(self._turn_timer_task)
        self._turn_timer_task = None
        if hasattr(self.room, "turn_deadline_ts"):
            self.room.turn_deadline_ts = None

    def _cancel_call_timer(self) -> None:
        self._call_timer_gen += 1
        self._cancel_other_task(self._call_timer_task)
        self._call_timer_task = None
        if hasattr(self.room, "call_deadline_ts"):
            self.room.call_deadline_ts = None

    def _cancel_auto_play_task(self) -> None:
        self._cancel_other_task(self._auto_play_task)
        self._auto_play_task = None

    def _snapshot_search(self, seat: int, mode: str = "PLAY") -> Callable[[], List[int]]:
        """The AI's search (PLAY; sj also BURY, dh also TRADE and EXPOSE) on a copy of the room: call under the lock, run the result in a thread."""
        version = self._version(seat)
        if self.game_type == "shengji":
            view = clone_sj_view_for_ai(self.room, seat)
            if mode == "BURY":
                return lambda: ai_sj_bury(view, seat, version=version)
            return self._noted(seat, lambda: ai_sj_play(view, seat, SJ_PLAY_BUDGET, version=version))
        view = copy.deepcopy(self.room)
        search = {"PLAY": ai_dh_play, "TRADE": ai_dh_trade, "EXPOSE": ai_dh_expose}[mode]
        return self._noted(seat, lambda: search(view, seat, version=version)) if mode == "PLAY" else lambda: search(view, seat, version=version)

    def _version(self, seat: int) -> Optional[str]:
        """The AI to ask for this seat; None is the game's default."""
        return self.bot_table.playing[seat] if self.bot_table else None

    def _noted(self, seat: int, search: Callable[[], List[int]]) -> Callable[[], List[int]]:
        """The search, which also notes how long it took and (sj) how many deals it played out: a strange play may come from a busy computer."""
        key = (len(self.room.trick_history), seat)
        alias = {c.card_id: c.alias for c in self.room.seats[seat].hand}
        version = {"version": self.bot_table.versions[seat]} if self.bot_table else {}

        def run() -> List[int]:
            start, SJ_SEARCH.deals = time.perf_counter(), 0
            ids = search()
            note = {"cards": sorted(alias.get(i, "?") for i in ids), "seconds": round(time.perf_counter() - start, 2), **version}
            if self.game_type == "shengji":
                note["deals"] = SJ_SEARCH.deals
            self.thoughts[key] = note
            return ids

        return run

    def _logged_plays(self, trick: dict) -> List[dict]:
        """The plays of the trick just finished, each with what was noted if the AI was asked."""
        now = len(self.room.trick_history) - 1
        plays = [{**p, "ai": self.thoughts[now, p["seat"]]} if (now, p["seat"]) in self.thoughts else p for p in trick["plays"]]
        self.thoughts.clear()
        return plays

    def _absent_player(self, seat: int) -> Callable[[], List[int]]:
        """What to play for a seat on 托管 or out of time. DoubleHearts: simple rules, never the AI, so that being away costs points."""
        if self.game_type == "shengji":
            return self._snapshot_search(seat)
        ids = autopilot_double_hearts(self.room, seat)
        return lambda: ids

    async def _ai_search_suggest_task(
        self,
        conn_id: str,
        seat: int,
        req_fid: int,
        req_tseq: int,
        search: Callable[[], List[int]],
        mode: str = "PLAY",
        wait: float = 0.0,
    ) -> None:
        ids = await self._think(search, wait)
        async with self._get_lock():
            if conn_id not in self.sockets:
                return
            if self.room.frame_id != req_fid or self.room.turn_seq != req_tseq:
                return
            info = self.room.seats[seat]
            if info is None or info.player_id != conn_id:
                return
            phase = self.room.phase.value
            if not (phase == "PLAYING" and self.room.current_turn == seat if mode == "PLAY"
                    else phase == "BURYING" and self.room.dealer == seat if mode == "BURY"
                    else phase == "TRADING" and info.trade_out is None if mode == "TRADE"
                    else phase == "EXHIBITING" and not info.has_shown):
                return
            await self._send_json(
                conn_id,
                {
                    "type": "AI_ACTION",
                    "mode": mode,
                    "cardIds": ids,
                    "frameId": req_fid,
                    "turnSeq": req_tseq,
                },
            )

    def _compute_ai_suggestion(self, seat: int, mode: str) -> List[int]:
        if self.game_type == "shengji":
            view = clone_sj_view_for_ai(self.room, seat)
            if mode == "CALL":
                return ai_sj_call(view, seat, version=self._version(seat))
        return []

    @staticmethod
    async def _think(search: Callable[[], List[int]], wait: float) -> List[int]:
        """Run the search in a thread and return its answer after `wait` seconds, or when it is done if that takes longer: never the sum."""
        ids, _ = await asyncio.gather(asyncio.to_thread(search), asyncio.sleep(wait))
        return ids

    @staticmethod
    def _requested_wait(msg: Dict[str, Any]) -> float:
        """Seconds that an AI_SUGGEST wants the answer to take at least, thinking included ("delay" in ms)."""
        delay = msg.get("delay")
        return min(max(delay, 0), 60000) / 1000.0 if isinstance(delay, (int, float)) and delay == delay else 0.0

    def _on_turn_ready(self) -> None:
        """Schedule auto-play (托管), 0.5s last-card auto-play, or turn timeout countdown."""
        self._cancel_auto_play_task()
        self._cancel_turn_timer()
        if self.held:
            return
        phase_val = self.room.phase.value if hasattr(self.room.phase, "value") else str(self.room.phase)
        if phase_val == "BURYING" and self.game_type == "shengji":
            d = self.room.dealer
            d_info = self.room.seats[d] if d is not None else None
            if d is not None and d_info is not None and (d_info.auto_play or d_info.auto_play_once):
                epoch = self.room.frame_epoch
                delay = getattr(self.room.config, "auto_play_delay", 0.45)
                self._auto_play_task = asyncio.create_task(self._auto_bury_worker(epoch, d, delay))
            return
        if phase_val != "PLAYING":
            return
        cur = self.room.current_turn
        info = self.room.seats[cur]
        if info is None:
            return
        epoch = self.room.frame_epoch
        turn_seq = self.room.turn_seq

        if info.auto_play or info.auto_play_once:
            delay = getattr(self.room.config, "auto_play_delay", 0.45)
            reason = "本局托管出牌" if (info.auto_play_once and not info.auto_play) else "托管出牌"
            self._auto_play_task = asyncio.create_task(
                self._auto_play_turn_worker(epoch, turn_seq, cur, delay, reason)
            )
            return

        lead = self.room.lead_cards
        last_delay = getattr(self.room.config, "last_card_auto_delay", 0.0)
        if last_delay > 0 and len(info.hand) == 1 and (not lead or len(lead) == 1):
            card_id = info.hand[0].card_id
            self._auto_play_task = asyncio.create_task(
                self._auto_play_last_card_worker(epoch, turn_seq, cur, card_id, last_delay)
            )
            return

        timeout = getattr(self.room.config, "effective_turn_timeout", None)
        if timeout is not None and 1 <= timeout <= 120:
            self.room.turn_deadline_ts = time.time() * 1000.0 + timeout * 1000.0
            self._turn_timer_task = asyncio.create_task(
                self._turn_timeout_worker(epoch, turn_seq, cur, float(timeout))
            )

    def _schedule_auto_play_last_card(self) -> None:
        self._on_turn_ready()

    async def _execute_auto_play_locked(self, seat: int, turn_seq: int, card_ids: List[int], reason: str) -> None:
        epoch = self.room.frame_epoch
        ok, err, ev = self.room.submit_play(
            seat,
            card_ids,
            frame_id=self.room.frame_id,
            turn_seq=turn_seq,
            action_id=f"auto-{epoch}-{turn_seq}",
            is_auto=True,
        )
        if not ok or ev is None:
            return
        self.room.turn_deadline_ts = None
        self.log(f"Seat {seat} {reason}: {card_ids}")
        if self.game_type == "shengji" and (ev.get("throwPending") or ev.get("throwFailed")):
            self.play_logger.record(
                "throw_failed",
                {
                    "frameId": self.room.frame_id,
                    "frameNum": self.room.frame_num + 1,
                    "seat": seat,
                    "player": self.room.seats[seat].name if self.room.seats[seat] else None,
                    "cards": [c["alias"] for c in ev.get("cards", [])],
                    "failedCardIds": ev.get("failedCardIds", []),
                    "isAuto": True,
                },
            )
        if ev.get("throwPending"):
            await self.broadcast_event({"type": "THROW_FAILED", **ev}, include_sync=True)
            self._schedule_frame_task(self._after_throw_failed(epoch))
            return
        await self.broadcast_event({"type": "PLAYED", **ev}, include_sync=False)
        if ev.get("trickComplete"):
            await self.broadcast_sync()
            self._schedule_frame_task(self._after_trick_complete(epoch))
        else:
            self._on_turn_ready()
            await self.broadcast_sync()

    async def _auto_bury_worker(self, epoch: int, seat: int, delay: float) -> None:
        def due() -> bool:
            info = self.room.seats[seat]
            return (self.room.frame_epoch == epoch and self.room.phase == SPhase.BURYING and self.room.dealer == seat
                    and info is not None and (info.auto_play or info.auto_play_once))

        async with self._get_lock():
            if not due():
                return
            search = self._snapshot_search(seat, "BURY")
        ids = await self._think(search, delay)
        async with self._get_lock():
            if not due():
                return
            ok, err = self.room.submit_bury(seat, ids, frame_id=self.room.frame_id, action_id=f"auto-bury-{epoch}")
            if not ok:
                return
            self.log(f"Dealer (seat {seat}) auto-buried {len(ids)} kitty cards -> PLAYING")
            self._log_sj_frame_start()
            self._on_turn_ready()
            await self.broadcast_event({"type": "BURIED", "dealer": seat}, include_sync=True)

    async def _auto_play_turn_worker(self, epoch: int, turn_seq: int, seat: int, delay: float, reason: str) -> None:
        def due() -> bool:
            info = self.room.seats[seat]
            return (self.room.frame_epoch == epoch and self.room.phase.value == "PLAYING" and self.room.turn_seq == turn_seq
                    and self.room.current_turn == seat and info is not None and (info.auto_play or info.auto_play_once))

        async with self._get_lock():
            if not due():
                return
            search = self._absent_player(seat)
        ids = await self._think(search, delay)
        async with self._get_lock():
            if due() and ids:
                await self._execute_auto_play_locked(seat, turn_seq, ids, reason)

    async def _turn_timeout_worker(self, epoch: int, turn_seq: int, seat: int, timeout: float) -> None:
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return
        reason = ""
        async with self._get_lock():
            phase_val = self.room.phase.value if hasattr(self.room.phase, "value") else str(self.room.phase)
            if (
                self.room.frame_epoch != epoch
                or phase_val != "PLAYING"
                or self.room.turn_seq != turn_seq
                or self.room.current_turn != seat
            ):
                return
            info = self.room.seats[seat]
            if info is None:
                return
            info.timeout_streak += 1
            reason = f"timeout #{info.timeout_streak} auto-play"
            if info.timeout_streak >= 2:
                info.auto_play = True
                reason = "2 consecutive timeouts -> 托管 enabled, auto-play"
            search = self._absent_player(seat)
        ids = await asyncio.to_thread(search)
        async with self._get_lock():
            phase_val = self.room.phase.value if hasattr(self.room.phase, "value") else str(self.room.phase)
            if (
                self.room.frame_epoch != epoch
                or phase_val != "PLAYING"
                or self.room.turn_seq != turn_seq
                or self.room.current_turn != seat
            ):
                return
            if ids:
                await self._execute_auto_play_locked(seat, turn_seq, ids, reason)

    async def _auto_play_last_card_worker(
        self, epoch: int, turn_seq: int, seat: int, card_id: int, delay: float
    ) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        async with self._get_lock():
            phase_val = self.room.phase.value if hasattr(self.room.phase, "value") else str(self.room.phase)
            if (
                self.room.frame_epoch != epoch
                or phase_val != "PLAYING"
                or self.room.turn_seq != turn_seq
                or self.room.current_turn != seat
            ):
                return
            info = self.room.seats[seat]
            if info is None or len(info.hand) != 1 or info.hand[0].card_id != card_id:
                return
            await self._execute_auto_play_locked(seat, turn_seq, [card_id], f"auto-played last card after {delay:.1f}s")

    def _cancel_frame_task(self) -> None:
        self._cancel_auto_play_task()
        self._cancel_turn_timer()
        self._cancel_call_timer()
        self._cancel_other_task(self._frame_task)
        self._frame_task = None

    def _schedule_frame_task(self, coro) -> None:
        self._cancel_frame_task()
        self._frame_task = asyncio.create_task(coro)

    async def _send_json(self, conn_id: str, payload: dict) -> None:
        ws = self.sockets.get(conn_id)
        if ws is None:
            return
        try:
            await ws.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:
            pass

    async def send_sync(self, conn_id: str) -> None:
        if self.bot_table is not None and not self.bot_table.is_bot(conn_id):
            await self._send_json(conn_id, self.bot_table.watched_state())
            return
        token = self.conn_tokens.get(conn_id)
        seat = self.room.seat_of_token(token) if token else None
        reveal_all = self.conn_god.get(conn_id, False)
        await self._send_json(conn_id, self.room.snapshot_for_seat(seat, reveal_all=reveal_all))

    async def broadcast_event(self, event: dict, include_sync: bool = True) -> None:
        for conn_id in list(self.sockets.keys()):
            await self._send_json(conn_id, event)
            if include_sync:
                await self.send_sync(conn_id)

    async def broadcast_sync(self) -> None:
        for conn_id in list(self.sockets.keys()):
            await self.send_sync(conn_id)

    async def send_to_seat(self, seat: int, payload: dict) -> None:
        info = self.room.seats[seat]
        if info is None:
            return
        conn_id = self.token_conns.get(info.token)
        if conn_id is not None:
            await self._send_json(conn_id, payload)

    async def connect(self, ws: WebSocket, token: Optional[str], god_requested: bool = False) -> str:
        await ws.accept()
        async with self._get_lock():
            conn_id = uuid.uuid4().hex
            if not token or len(token) < 8 or len(token) > 128:
                token = secrets.token_urlsafe(18)

            client_host = ws.client.host if ws.client else None
            is_local = _is_loopback_host(client_host)
            god_active = bool(god_requested and is_local)
            if god_active:
                self.log(f"God mode enabled for local client ({client_host})")
            elif god_requested and not is_local:
                self.log(f"Denied god mode request from remote host ({client_host})")

            old_conn = self.token_conns.get(token)
            if old_conn and old_conn != conn_id:
                old_ws = self.sockets.pop(old_conn, None)
                self.conn_tokens.pop(old_conn, None)
                self.conn_god.pop(old_conn, None)
                if old_ws is not None:
                    try:
                        await old_ws.close(code=4000, reason="Replaced by new connection")
                    except Exception:
                        pass

            dt = self._disconnect_tasks.pop(token, None)
            if dt is not None and not dt.done():
                dt.cancel()

            self.sockets[conn_id] = ws
            self.conn_tokens[conn_id] = token
            self.token_conns[token] = conn_id
            self.conn_god[conn_id] = god_active

            seat = self.room.seat_of_token(token)
            if seat is not None:
                self.room.mark_reconnected(seat, conn_id)

            await self._send_json(
                conn_id,
                {
                    "type": "WELCOME",
                    "gameType": self.game_type,
                    "token": token,
                    "config": self.room.config.to_dict(),
                    "godMode": god_active,
                    "godAllowed": is_local,
                    "godDenied": bool(god_requested and not is_local),
                },
            )
            if seat is not None:
                await self.broadcast_sync()
            else:
                await self.send_sync(conn_id)
            if self.bot_table is not None:
                await self.bot_table.update_hold()
            return conn_id

    async def disconnect(self, conn_id: str) -> None:
        async with self._get_lock():
            if conn_id not in self.sockets:
                return
            self.sockets.pop(conn_id, None)
            self.conn_god.pop(conn_id, None)
            if self.bot_table is not None:
                await self.bot_table.update_hold()
            token = self.conn_tokens.pop(conn_id, None)
            if not token or self.token_conns.get(token) != conn_id:
                return
            self.token_conns.pop(token, None)

            seat = self.room.seat_of_token(token)
            if seat is None:
                return

            self.room.mark_disconnected(seat)
            info = self.room.seats[seat]
            if info is not None:
                self.log(f"Seat {seat} ({info.name}) disconnected (grace {self.disconnect_grace_seconds:.0f}s)")
            await self.broadcast_sync()

            if self.disconnect_grace_seconds <= 0:
                await self._remove_seat_locked(seat)
            else:
                old = self._disconnect_tasks.pop(token, None)
                if old is not None and not old.done():
                    old.cancel()
                self._disconnect_tasks[token] = asyncio.create_task(
                    self._grace_remove(token, seat)
                )

    async def _grace_remove(self, token: str, seat: int) -> None:
        try:
            await asyncio.sleep(self.disconnect_grace_seconds)
        except asyncio.CancelledError:
            return
        async with self._get_lock():
            self._disconnect_tasks.pop(token, None)
            info = self.room.seats[seat]
            if info is not None and info.token == token and not info.connected:
                await self._remove_seat_locked(seat)

    async def _remove_seat_locked(self, seat: int) -> None:
        self._cancel_frame_task()
        left_name = self.room.remove_seat_and_reset(seat)
        if left_name is not None:
            self.log(f"Seat {seat} ({left_name}) left — table reset to LOBBY")
            await self.broadcast_event(
                {
                    "type": "CONNRESET",
                    "seat": seat,
                    "name": left_name,
                },
                include_sync=True,
            )

    def health_payload(self) -> dict:
        raise NotImplementedError

    async def handle_message(self, conn_id: str, raw: str) -> None:
        raise NotImplementedError


class ConnectionManager(BaseConnectionManager):
    """Manages active WebSocket clients for DoubleHearts."""

    game_type = "double_hearts"

    def __init__(
        self,
        config: GameConfig,
        disconnect_grace_seconds: float = 15.0,
        log_callback: Optional[Callable[[str], None]] = None,
        play_logger: Optional[_PlayLogger] = None,
    ) -> None:
        super().__init__(DoubleHeartsRoom(config), disconnect_grace_seconds, log_callback, play_logger)

    def health_payload(self) -> dict:
        room: DoubleHeartsRoom = self.room
        seats_summary: List[dict] = []
        for i in range(4):
            s = room.seats[i]
            if s is None:
                seats_summary.append({"seat": i, "name": "-", "status": "Empty", "score": "0", "total": "0"})
            else:
                if not s.connected:
                    st = "Reconnecting"
                elif room.phase.value in ("LOBBY", "READY_CHECK"):
                    st = "Ready" if s.ready else "Waiting"
                elif room.phase.value == "DEALING":
                    st = f"Dealing ({len(s.hand)})"
                elif room.phase.value == "TRADING":
                    st = "Traded" if s.trade_out is not None else "Trading"
                elif room.phase.value == "EXHIBITING":
                    st = "Shown" if s.has_shown else "Exposing"
                else:
                    st = "Playing" if room.current_turn == i else "Connected"
                seats_summary.append(
                    {
                        "seat": i,
                        "name": s.name,
                        "status": st,
                        "score": str(s.last_frame_score),
                        "total": str(s.total_score),
                    }
                )
        return {
            "status": "ok",
            "gameType": self.game_type,
            "phase": room.phase.value,
            "stateSeq": room.state_seq,
            "frameId": room.frame_id,
            "frameNum": room.frame_num,
            "seated": sum(1 for s in room.seats if s is not None),
            "connections": len(self.sockets),
            "seats": seats_summary,
            "config": room.config.to_dict(),
            "pendingConfig": room.pending_config.to_dict() if room.pending_config else None,
        }

    async def handle_message(self, conn_id: str, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return

        mtype = msg.get("type")
        if mtype == "PING":
            await self._send_json(conn_id, {"type": "PONG", "ts": msg.get("ts")})
            return

        async with self._get_lock():
            token = self.conn_tokens.get(conn_id)
            if not token:
                return
            if self.bot_table is not None and await self.bot_table.take(conn_id, msg):
                return
            action_id = msg.get("actionId") if isinstance(msg.get("actionId"), str) else None
            frame_id = msg.get("frameId") if isinstance(msg.get("frameId"), int) else None
            turn_seq = msg.get("turnSeq") if isinstance(msg.get("turnSeq"), int) else None

            if mtype == "SYNC_REQUEST":
                await self.send_sync(conn_id)
                return

            if mtype == "SITDOWN":
                seat = msg.get("seat")
                avatar = msg.get("avatar")
                name = msg.get("name", "")
                if not isinstance(seat, int) or not isinstance(avatar, int) or not isinstance(name, str):
                    await self._send_json(conn_id, {"type": "DONOTSIT", "reason": "bad_request"})
                    return
                ok, err = self.room.sit_down(seat, conn_id, token, name, avatar)
                if not ok:
                    await self._send_json(conn_id, {"type": "DONOTSIT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                await self._send_json(conn_id, {"type": "TAKESEAT", "seat": seat})
                self.log(f"Seat {seat} taken by {name.strip()}")
                await self.broadcast_sync()
                return

            seat = self.room.seat_of_token(token)
            if seat is None:
                await self.send_sync(conn_id)
                return

            if mtype == "LEAVE":
                dt = self._disconnect_tasks.pop(token, None)
                if dt is not None and not dt.done():
                    dt.cancel()
                await self._remove_seat_locked(seat)
                return

            if mtype == "SET_AUTO":
                mode = str(msg.get("mode", "")).strip().lower()
                if mode not in ("off", "once", "always"):
                    mode = "always" if bool(msg.get("enabled", False)) else "off"
                self.room.set_auto_play(seat, mode != "off", mode=mode)
                label = "本局托管" if mode == "once" else ("长期托管 ON" if mode == "always" else "托管 OFF")
                self.log(f"Seat {seat} {label}")
                if self.room.current_turn == seat and self.room.phase == GamePhase.PLAYING:
                    self._on_turn_ready()
                await self.broadcast_sync()
                return

            if mtype == "AI_SUGGEST":
                mode = str(msg.get("mode", "")).upper()
                if frame_id is not None and frame_id != self.room.frame_id:
                    return
                if mode == "PLAY" and turn_seq is not None and turn_seq != self.room.turn_seq:
                    return
                if mode in ("PLAY", "TRADE", "EXPOSE"):
                    if mode == "PLAY" and (self.room.phase != GamePhase.PLAYING or self.room.current_turn != seat):
                        return
                    search = self._snapshot_search(seat, mode)
                    asyncio.create_task(self._ai_search_suggest_task(
                        conn_id, seat, self.room.frame_id, self.room.turn_seq, search, mode, self._requested_wait(msg)))
                    return
                ids = self._compute_ai_suggestion(seat, mode)
                await self._send_json(
                    conn_id,
                    {
                        "type": "AI_ACTION",
                        "mode": mode,
                        "cardIds": ids,
                        "frameId": self.room.frame_id,
                        "turnSeq": self.room.turn_seq,
                    },
                )
                return

            if mtype == "READY":
                ok, err, dealt = self.room.set_ready(seat, frame_id=frame_id, action_id=action_id)
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                if dealt:
                    self.log(
                        f"Frame {self.room.frame_num + 1} deal started (startSeat={self.room.deal_start_seat}, tradeGap={self.room.trade_gap})"
                    )
                    await self.broadcast_event({"type": "DEAL_START", "frameId": self.room.frame_id}, include_sync=True)
                    if self.room.phase == GamePhase.DEALING:
                        epoch = self.room.frame_epoch
                        self._schedule_frame_task(self._run_deal_loop(epoch))
                else:
                    await self.broadcast_sync()
                return

            if mtype == "TRADE":
                card_ids = msg.get("cardIds")
                if not isinstance(card_ids, list) or not all(isinstance(x, int) for x in card_ids):
                    await self._send_json(conn_id, {"type": "REJECT", "reason": "bad_request"})
                    return
                ok, err, all_traded = self.room.submit_trade(
                    seat, card_ids, frame_id=frame_id, action_id=action_id
                )
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                await self.broadcast_event({"type": "TRADE_READY", "seat": seat}, include_sync=False)
                if all_traded:
                    for s in range(4):
                        await self.send_to_seat(
                            s,
                            {
                                "type": "TRADE_IN",
                                "cardIds": self.room.last_trade_in.get(s, []),
                            },
                        )
                await self.broadcast_sync()
                return

            if mtype == "SHOW":
                card_ids = msg.get("cardIds", [])
                if not isinstance(card_ids, list) or not all(isinstance(x, int) for x in card_ids):
                    await self._send_json(conn_id, {"type": "REJECT", "reason": "bad_request"})
                    return
                ok, err, aliases, all_shown = self.room.submit_exposure(
                    seat, card_ids, frame_id=frame_id, action_id=action_id
                )
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                if aliases is not None:
                    self.log(f"Seat {seat} exposed: {aliases if aliases else 'PASS'}")
                    await self.broadcast_event(
                        {"type": "SHOWN", "seat": seat, "cards": aliases},
                        include_sync=False,
                    )
                if all_shown and self.room.phase == GamePhase.OPENING_PAUSE:
                    await self.broadcast_sync()
                    epoch = self.room.frame_epoch
                    self._schedule_frame_task(self._after_showing_pause(epoch))
                elif all_shown and self.room.phase == GamePhase.PLAYING:  # nobody showed a card
                    if aliases is not None:
                        self._log_dh_frame_start()
                    self._on_turn_ready()
                    await self.broadcast_sync()
                else:
                    await self.broadcast_sync()
                return

            if mtype == "PLAY":
                card_ids = msg.get("cardIds")
                if not isinstance(card_ids, list) or not all(isinstance(x, int) for x in card_ids):
                    await self._send_json(conn_id, {"type": "REJECT", "reason": "bad_request"})
                    return
                ok, err, ev = self.room.submit_play(
                    seat,
                    card_ids,
                    frame_id=frame_id,
                    turn_seq=turn_seq,
                    action_id=action_id,
                )
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                if ev is not None:
                    self._cancel_auto_play_task()
                    self._cancel_turn_timer()
                    await self.broadcast_event({"type": "PLAYED", **ev}, include_sync=False)
                if ev is not None and ev["trickComplete"]:
                    await self.broadcast_sync()
                    epoch = self.room.frame_epoch
                    self._schedule_frame_task(self._after_trick_complete(epoch))
                else:
                    self._on_turn_ready()
                    await self.broadcast_sync()
                return

    async def _run_deal_loop(self, epoch: int) -> None:
        while True:
            try:
                if self.room.config.deal_card_delay > 0:
                    await asyncio.sleep(self.room.config.deal_card_delay)
            except asyncio.CancelledError:
                return
            async with self._next_step():
                if self.room.frame_epoch != epoch or self.room.phase != GamePhase.DEALING:
                    return
                seat, card, done = self.room.deal_one_card()
                if seat is not None:
                    await self.broadcast_event(
                        {"type": "DEAL_CARD", "seat": seat, "progress": self.room.deal_cursor, "total": self.room.deal_total},
                        include_sync=True,
                    )
                if done:
                    self.log(f"Frame {self.room.frame_num + 1} deal complete -> {self.room.phase.value}")
                    await self.broadcast_sync()
                    return

    async def _after_showing_pause(self, epoch: int) -> None:
        try:
            if self.room.config.end_showing_delay > 0:
                await asyncio.sleep(self.room.config.end_showing_delay)
        except asyncio.CancelledError:
            return
        async with self._next_step():
            if self.room.frame_epoch != epoch or self.room.phase != GamePhase.OPENING_PAUSE:
                return
            self.room.begin_playing()
            self._log_dh_frame_start()
            self._on_turn_ready()
            await self.broadcast_event({"type": "OPENING", "leader": self.room.leader}, include_sync=True)

    def _log_dh_frame_start(self) -> None:
        room: DoubleHeartsRoom = self.room
        self.play_logger.record(
            "frame_start",
            {
                "frameId": room.frame_id,
                "frameNum": room.frame_num + 1,
                "config": room.config.to_dict(),
                "botVersion": self.bot_table.version_names() if self.bot_table else DH_BOT_VERSION,
                "seats": [
                    {
                        "seat": i,
                        "name": room.seats[i].name if room.seats[i] else None,
                        "exposedCards": list(room.seats[i].exposed_cards) if room.seats[i] else [],
                    }
                    for i in range(4)
                ],
                "exposedCounts": dict(room.exposed_counts),
                "initialHands": [[c["alias"] for c in h] for h in room.initial_hands],
                "leader": room.leader,
            },
        )

    async def _after_trick_complete(self, epoch: int) -> None:
        try:
            if self.room.config.last_round_delay > 0:
                await asyncio.sleep(self.room.config.last_round_delay)
        except asyncio.CancelledError:
            return
        async with self._next_step():
            if self.room.frame_epoch != epoch or self.room.phase != GamePhase.ROUND_END:
                return
            res = self.room.resolve_trick()
            if self.room.trick_history:
                trk = self.room.trick_history[-1]
                self.play_logger.record(
                    "trick",
                    {
                        "frameId": self.room.frame_id,
                        "frameNum": self.room.frame_num + 1,
                        "trickIndex": len(self.room.trick_history),
                        "leader": trk["leader"],
                        "leadSuit": trk["leadSuit"],
                        "plays": self._logged_plays(trk),
                        "winner": res["winner"],
                        "assets": [c["alias"] for c in res.get("assets", [])],
                    },
                )
            if res["frameDone"]:
                self._cancel_turn_timer()
                self._cancel_auto_play_task()
                await self.broadcast_event(
                    {
                        "type": "ASSET",
                        "winner": res["winner"],
                        "assets": res["assets"],
                    },
                    include_sync=True,
                )
                self._schedule_frame_task(self._after_frame_end(epoch))
            else:
                self._on_turn_ready()
                await self.broadcast_event(
                    {
                        "type": "ASSET",
                        "winner": res["winner"],
                        "assets": res["assets"],
                    },
                    include_sync=True,
                )

    async def _after_frame_end(self, epoch: int) -> None:
        try:
            if self.room.config.frame_end_delay > 0:
                await asyncio.sleep(self.room.config.frame_end_delay)
        except asyncio.CancelledError:
            return
        async with self._next_step():
            if self.room.frame_epoch != epoch or self.room.phase != GamePhase.FRAME_END:
                return
            res = self.room.finish_frame()
            self.log(f"Frame finished — scores={res['frameScores']}, totals={res['totalScores']}")
            self.play_logger.record(
                "frame_end",
                {
                    "frameId": self.room.frame_id - 1,
                    "frameNum": self.room.frame_num,
                    "seats": [self.room.seats[i].name if self.room.seats[i] else None for i in range(4)],
                    "frameScores": res["frameScores"],
                    "totalScores": res["totalScores"],
                    "initialHands": [[c["alias"] for c in h] for h in self.room.initial_hands],
                    "trickHistory": list(self.room.trick_history),
                },
            )
            await self.broadcast_event(
                {
                    "type": "ENDFRAME",
                    "frameScores": res["frameScores"],
                    "totalScores": res["totalScores"],
                },
                include_sync=True,
            )


class ShengjiConnectionManager(BaseConnectionManager):
    """Manages active WebSocket clients for Shengji (升级)."""

    game_type = "shengji"

    def __init__(
        self,
        config: ShengjiConfig,
        disconnect_grace_seconds: float = 15.0,
        log_callback: Optional[Callable[[str], None]] = None,
        play_logger: Optional[_PlayLogger] = None,
    ) -> None:
        super().__init__(ShengjiRoom(config), disconnect_grace_seconds, log_callback, play_logger)
        # seat -> (frame_id, strength, suit, task, conn_id)
        self._pending_ai_calls: Dict[int, tuple] = {}

    def _cancel_pending_ai_calls(self) -> None:
        for entry in list(self._pending_ai_calls.values()):
            task = entry[3]
            if task is not None and not task.done():
                task.cancel()
        self._pending_ai_calls.clear()

    def _cancel_frame_task(self) -> None:
        self._cancel_pending_ai_calls()
        super()._cancel_frame_task()

    def _sj_call_meta(self, seat: int, card_ids: List[int]) -> Optional[tuple]:
        room: ShengjiRoom = self.room
        if room.phase not in (SPhase.DEALING, SPhase.CALLING):
            return None
        info = room.seats[seat]
        if info is None or not card_ids or len(card_ids) != len(set(card_ids)):
            return None
        hand_map = {c.card_id: c for c in info.hand}
        chosen = [hand_map[cid] for cid in card_ids if cid in hand_map]
        if len(chosen) != len(card_ids):
            return None
        res = call_strength([c.alias for c in chosen], room.trump_rank, room.config.num_decks)
        if res is None:
            return None
        strength, suit = res
        if room.call_seat is not None:
            if room.call_seat == seat:
                if not (strength > room.call_strength and suit == room.trump_suit):
                    return None
            elif strength <= room.call_strength:
                return None
        return (strength, suit)

    def _log_sj_frame_start(self) -> None:
        room: ShengjiRoom = self.room
        self.play_logger.record(
            "frame_start",
            {
                "frameId": room.frame_id,
                "frameNum": room.frame_num + 1,
                "config": room.config.to_dict(),
                "botVersion": self.bot_table.version_names() if self.bot_table else SHENGJI_BOT_VERSION,
                "seats": [
                    {
                        "seat": i,
                        "name": room.seats[i].name if room.seats[i] else None,
                        "team": i % 2,
                    }
                    for i in range(4)
                ],
                "dealer": room.dealer,
                "teamLevels": list(room.team_levels),
                "trumpRank": room.trump_rank,
                "trumpSuit": room.trump_suit,
                "callSeat": room.call_seat,
                "callStrength": room.call_strength,
                "callHistory": list(room.call_history),
                "initialHands": [[c["alias"] for c in h] for h in room.initial_hands],
                "kitty": list(room.buried_record),
            },
        )

    def health_payload(self) -> dict:
        room: ShengjiRoom = self.room
        from shengji_engine import level_to_rank, team_of

        seats_summary: List[dict] = []
        for i in range(4):
            s = room.seats[i]
            t = team_of(i)
            team_tag = "Team A" if t == 0 else "Team B"
            if s is None:
                seats_summary.append({"seat": i, "name": "-", "status": "Empty", "score": "-", "total": f"Lv {level_to_rank(room.team_levels[t])}"})
            else:
                if not s.connected:
                    st = "Reconnecting"
                elif room.phase in (SPhase.LOBBY, SPhase.READY_CHECK, SPhase.MATCH_OVER):
                    st = "Ready" if s.ready else "Waiting"
                elif room.phase == SPhase.DEALING:
                    st = f"Dealing ({len(s.hand)})"
                elif room.phase == SPhase.CALLING:
                    st = "Passed" if s.passed_call else ("Caller" if room.call_seat == i else "Calling")
                elif room.phase == SPhase.BURYING:
                    st = "Burying" if room.dealer == i else "Waiting"
                else:
                    st = "Playing" if room.current_turn == i else f"{len(s.hand)} cards"
                dealer_mark = " (庄)" if room.dealer == i else ""
                seats_summary.append(
                    {
                        "seat": i,
                        "name": f"{s.name}{dealer_mark}",
                        "status": st,
                        "score": team_tag,
                        "total": f"Lv {level_to_rank(room.team_levels[t])}",
                    }
                )

        return {
            "status": "ok",
            "gameType": self.game_type,
            "phase": room.phase.value,
            "stateSeq": room.state_seq,
            "frameId": room.frame_id,
            "frameNum": room.frame_num,
            "seated": sum(1 for s in room.seats if s is not None),
            "connections": len(self.sockets),
            "seats": seats_summary,
            "botVersion": SHENGJI_BOT_VERSION,
            "trumpRank": room.trump_rank,
            "trumpSuit": room.trump_suit,
            "dealer": room.dealer,
            "teamLevels": list(room.team_levels),
            "teamLevelRanks": [level_to_rank(l) for l in room.team_levels],
            "teamLaps": [level_to_laps(l) for l in room.team_levels],
            "defenderScore": room.defender_score,
            "scoreThreshold": room.config.score_threshold,
            "numDecks": room.config.num_decks,
            "config": room.config.to_dict(),
            "pendingConfig": room.pending_config.to_dict() if room.pending_config else None,
        }

    async def handle_message(self, conn_id: str, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict):
            return

        mtype = msg.get("type")
        if mtype == "PING":
            await self._send_json(conn_id, {"type": "PONG", "ts": msg.get("ts")})
            return

        async with self._get_lock():
            token = self.conn_tokens.get(conn_id)
            if not token:
                return
            if self.bot_table is not None and await self.bot_table.take(conn_id, msg):
                return
            action_id = msg.get("actionId") if isinstance(msg.get("actionId"), str) else None
            frame_id = msg.get("frameId") if isinstance(msg.get("frameId"), int) else None
            turn_seq = msg.get("turnSeq") if isinstance(msg.get("turnSeq"), int) else None

            if mtype == "SYNC_REQUEST":
                await self.send_sync(conn_id)
                return

            if mtype == "SITDOWN":
                seat = msg.get("seat")
                avatar = msg.get("avatar")
                name = msg.get("name", "")
                if not isinstance(seat, int) or not isinstance(avatar, int) or not isinstance(name, str):
                    await self._send_json(conn_id, {"type": "DONOTSIT", "reason": "bad_request"})
                    return
                ok, err = self.room.sit_down(seat, conn_id, token, name, avatar)
                if not ok:
                    await self._send_json(conn_id, {"type": "DONOTSIT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                await self._send_json(conn_id, {"type": "TAKESEAT", "seat": seat})
                self.log(f"Seat {seat} taken by {name.strip()}")
                await self.broadcast_sync()
                return

            seat = self.room.seat_of_token(token)
            if seat is None:
                await self.send_sync(conn_id)
                return

            if mtype == "LEAVE":
                dt = self._disconnect_tasks.pop(token, None)
                if dt is not None and not dt.done():
                    dt.cancel()
                await self._remove_seat_locked(seat)
                return

            if mtype == "SET_AUTO":
                mode = str(msg.get("mode", "")).strip().lower()
                if mode not in ("off", "once", "always"):
                    mode = "always" if bool(msg.get("enabled", False)) else "off"
                self.room.set_auto_play(seat, mode != "off", mode=mode)
                label = "本局托管" if mode == "once" else ("长期托管 ON" if mode == "always" else "托管 OFF")
                self.log(f"Seat {seat} {label}")
                if self.room.phase == SPhase.PLAYING and self.room.current_turn == seat:
                    self._on_turn_ready()
                elif self.room.phase == SPhase.BURYING and self.room.dealer == seat:
                    self._on_turn_ready()
                await self.broadcast_sync()
                return

            if mtype == "AI_SUGGEST":
                mode = str(msg.get("mode", "")).upper()
                if frame_id is not None and frame_id != self.room.frame_id:
                    return
                if mode == "PLAY" and turn_seq is not None and turn_seq != self.room.turn_seq:
                    return
                wait = self._requested_wait(msg)
                if mode in ("PLAY", "BURY"):
                    turn = self.room.current_turn if mode == "PLAY" else self.room.dealer
                    if self.room.phase != (SPhase.PLAYING if mode == "PLAY" else SPhase.BURYING) or turn != seat:
                        return
                    search = self._snapshot_search(seat, mode)
                    asyncio.create_task(self._ai_search_suggest_task(
                        conn_id, seat, self.room.frame_id, self.room.turn_seq, search, mode, wait))
                    return
                if mode == "CALL":
                    req_fid = self.room.frame_id
                    req_epoch = self.room.frame_epoch
                    ids = self._compute_ai_suggestion(seat, mode)
                    delay = max(wait, float(getattr(self.room.config, "ai_call_delay", 2.0)) if ids else 0.0)
                    if delay <= 0:
                        await self._send_json(
                            conn_id,
                            {
                                "type": "AI_ACTION",
                                "mode": "CALL",
                                "cardIds": ids,
                                "frameId": req_fid,
                                "turnSeq": self.room.turn_seq,
                            },
                        )
                        return
                    meta = self._sj_call_meta(seat, ids) if ids else (-1, None)  # a pass gives way to any call
                    if meta is None:
                        return
                    strength, suit = meta
                    existing = self._pending_ai_calls.get(seat)
                    if existing is not None:
                        ex_fid, ex_str, ex_suit, ex_task, ex_conn = existing
                        if ex_task is not None and not ex_task.done() and ex_fid == req_fid:
                            # Keep existing timer if it is already at equal/higher strength
                            if ex_str >= strength and ex_conn == conn_id:
                                return
                            ex_task.cancel()
                    task = asyncio.create_task(
                        self._sj_ai_call_suggest_task(conn_id, seat, req_fid, req_epoch, list(ids), delay)
                    )
                    self._pending_ai_calls[seat] = (req_fid, strength, suit, task, conn_id)
                    return
                ids = self._compute_ai_suggestion(seat, mode)
                await self._send_json(
                    conn_id,
                    {
                        "type": "AI_ACTION",
                        "mode": mode,
                        "cardIds": ids,
                        "frameId": self.room.frame_id,
                        "turnSeq": self.room.turn_seq,
                    },
                )
                return

            if mtype == "READY":
                ok, err, dealt = self.room.set_ready(seat, frame_id=frame_id, action_id=action_id)
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                if dealt:
                    self.log(
                        f"Frame {self.room.frame_num + 1} deal started (startSeat={self.room.deal_start_seat}, trumpRank={self.room.trump_rank}, decks={self.room.config.num_decks})"
                    )
                    await self.broadcast_event({"type": "DEAL_START", "frameId": self.room.frame_id}, include_sync=True)
                    if self.room.phase == SPhase.DEALING:
                        epoch = self.room.frame_epoch
                        self._schedule_frame_task(self._run_deal_loop(epoch))
                    elif self.room.phase == SPhase.CALLING:
                        self._start_call_timer()
                        await self.broadcast_sync()
                else:
                    await self.broadcast_sync()
                return

            if mtype == "CALL":
                card_ids = msg.get("cardIds", [])
                if not isinstance(card_ids, list) or not all(isinstance(x, int) for x in card_ids):
                    await self._send_json(conn_id, {"type": "REJECT", "reason": "bad_request"})
                    return
                ok, err, ev = self.room.submit_call(seat, card_ids, frame_id=frame_id, action_id=action_id)
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                if ev is not None:
                    if ev["action"] == "CALL":
                        self.log(f"Seat {seat} called trump: {ev['suit']} (strength {ev['strength']})")
                        if not ev.get("advanced") and self.room.phase == SPhase.CALLING:
                            # Reset the 15s calling timer on every valid call!
                            self._start_call_timer()
                    else:
                        self.log(f"Seat {seat} passed call")
                    if ev.get("redeal"):
                        self._cancel_call_timer()
                        self._cancel_pending_ai_calls()
                        self.log("Game 1 all passed -> REDEALING")
                        await self.broadcast_event({"type": "REDEAL", "reason": "all_passed"}, include_sync=True)
                        if self.room.phase == SPhase.DEALING:
                            epoch = self.room.frame_epoch
                            self._schedule_frame_task(self._run_deal_loop(epoch))
                        return
                    if ev.get("advanced"):
                        self._cancel_call_timer()
                        self._cancel_pending_ai_calls()
                        self.log(
                            f"Trump finalized: {self.room.trump_suit} {self.room.trump_rank}, dealer=seat {self.room.dealer} -> BURYING"
                        )
                        self._on_turn_ready()
                    await self.broadcast_event({"type": "CALLED", **ev}, include_sync=False)
                await self.broadcast_sync()
                return

            if mtype == "BURY":
                card_ids = msg.get("cardIds")
                if not isinstance(card_ids, list) or not all(isinstance(x, int) for x in card_ids):
                    await self._send_json(conn_id, {"type": "REJECT", "reason": "bad_request"})
                    return
                ok, err = self.room.submit_bury(seat, card_ids, frame_id=frame_id, action_id=action_id)
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                self.log(f"Dealer (seat {seat}) buried {len(card_ids)} kitty cards -> PLAYING")
                self._log_sj_frame_start()
                self._on_turn_ready()
                await self.broadcast_event({"type": "BURIED", "dealer": seat}, include_sync=True)
                return

            if mtype == "PLAY":
                card_ids = msg.get("cardIds")
                if not isinstance(card_ids, list) or not all(isinstance(x, int) for x in card_ids):
                    await self._send_json(conn_id, {"type": "REJECT", "reason": "bad_request"})
                    return
                ok, err, ev = self.room.submit_play(
                    seat,
                    card_ids,
                    frame_id=frame_id,
                    turn_seq=turn_seq,
                    action_id=action_id,
                )
                if not ok:
                    await self._send_json(conn_id, {"type": "REJECT", "reason": err})
                    await self.send_sync(conn_id)
                    return
                if ev is not None:
                    if ev.get("throwPending"):
                        self.log(
                            f"Seat {seat} throw failed — showing {self.room.config.throw_fail_show_delay:.1f}s (failed={ev.get('failedCardIds')}), then forcing play"
                        )
                        self.play_logger.record(
                            "throw_failed",
                            {
                                "frameId": self.room.frame_id,
                                "frameNum": self.room.frame_num + 1,
                                "seat": seat,
                                "player": self.room.seats[seat].name if self.room.seats[seat] else None,
                                "cards": [c["alias"] for c in ev.get("cards", [])],
                                "failedCardIds": ev.get("failedCardIds", []),
                                "isAuto": False,
                            },
                        )
                        await self.broadcast_event({"type": "THROW_FAILED", **ev}, include_sync=True)
                        epoch = self.room.frame_epoch
                        self._schedule_frame_task(self._after_throw_failed(epoch))
                        return
                    if ev.get("throwFailed"):
                        self.log(f"Seat {seat} throw failed — forced to play smallest beaten component")
                        self.play_logger.record(
                            "throw_failed",
                            {
                                "frameId": self.room.frame_id,
                                "frameNum": self.room.frame_num + 1,
                                "seat": seat,
                                "player": self.room.seats[seat].name if self.room.seats[seat] else None,
                                "cards": [c["alias"] for c in ev.get("cards", [])],
                                "isAuto": False,
                            },
                        )
                    self._cancel_auto_play_task()
                    self._cancel_turn_timer()
                    await self.broadcast_event({"type": "PLAYED", **ev}, include_sync=False)
                if ev is not None and ev["trickComplete"]:
                    await self.broadcast_sync()
                    epoch = self.room.frame_epoch
                    self._schedule_frame_task(self._after_trick_complete(epoch))
                else:
                    self._on_turn_ready()
                    await self.broadcast_sync()
                return

    async def _sj_ai_call_suggest_task(
        self,
        conn_id: str,
        seat: int,
        req_fid: int,
        req_epoch: int,
        card_ids: List[int],
        delay: float,
    ) -> None:
        try:
            if card_ids:
                self.log(f"Seat {seat} AI decided to call {card_ids} — waiting {delay:.1f}s before executing")
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        async with self._get_lock():
            cur_entry = self._pending_ai_calls.get(seat)
            if cur_entry is not None and cur_entry[3] is asyncio.current_task():
                self._pending_ai_calls.pop(seat, None)
            if conn_id not in self.sockets:
                return
            if self.room.frame_id != req_fid or self.room.frame_epoch != req_epoch:
                return
            # New cards and a partner's declaration can make a still-legal
            # overcall undesirable. Reconsider on the current player view.
            info = self.room.seats[seat]
            if info is None or info.player_id != conn_id or info.passed_call:
                return
            if self.room.phase not in (SPhase.DEALING, SPhase.CALLING):
                return
            if SHENGJI_BOT_VERSION != "v1":
                card_ids = self._compute_ai_suggestion(seat, "CALL")
            if not card_ids and self.room.phase != SPhase.CALLING:
                return
            if card_ids and self._sj_call_meta(seat, card_ids) is None:
                return
            await self._send_json(
                conn_id,
                {
                    "type": "AI_ACTION",
                    "mode": "CALL",
                    "cardIds": card_ids,
                    "frameId": req_fid,
                    "turnSeq": self.room.turn_seq,
                },
            )

    def _start_call_timer(self) -> None:
        self._cancel_call_timer()
        timeout = getattr(self.room.config, "call_timeout", 15.0)
        if timeout <= 0 or self.held or self.room.phase != SPhase.CALLING:
            return
        self.room.call_deadline_ts = time.time() * 1000.0 + timeout * 1000.0
        epoch = self.room.frame_epoch
        gen = self._call_timer_gen
        self._call_timer_task = asyncio.create_task(self._call_timeout_worker(epoch, gen, float(timeout)))

    async def _call_timeout_worker(self, epoch: int, gen: int, timeout: float) -> None:
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return
        async with self._get_lock():
            if self.room.frame_epoch != epoch or self.room.phase != SPhase.CALLING or self._call_timer_gen != gen:
                return
            res = self.room.expire_calling()
            if res.get("redeal"):
                self.log("Calling timed out (Game 1, no call) -> REDEALING")
                await self.broadcast_event({"type": "REDEAL", "reason": "timeout"}, include_sync=True)
                if self.room.phase == SPhase.DEALING:
                    self._schedule_frame_task(self._run_deal_loop(self.room.frame_epoch))
            elif res.get("advanced"):
                self.log(
                    f"Calling timed out -> {self.room.trump_suit} {self.room.trump_rank}, dealer=seat {self.room.dealer} -> BURYING"
                )
                self._on_turn_ready()
                await self.broadcast_event({"type": "CALLED", "action": "TIMEOUT", "advanced": True}, include_sync=True)

    async def _run_deal_loop(self, epoch: int) -> None:
        while True:
            try:
                if self.room.config.deal_card_delay > 0:
                    await asyncio.sleep(self.room.config.deal_card_delay)
            except asyncio.CancelledError:
                return
            async with self._next_step():
                if self.room.frame_epoch != epoch or self.room.phase != SPhase.DEALING:
                    return
                seat, card, done = self.room.deal_one_card()
                if seat is not None:
                    await self.broadcast_event(
                        {"type": "DEAL_CARD", "seat": seat, "progress": self.room.deal_cursor, "total": self.room.deal_total},
                        include_sync=True,
                    )
                if done:
                    self.log(f"Frame {self.room.frame_num + 1} deal complete -> {self.room.phase.value}")
                    if self.room.phase == SPhase.CALLING:
                        self._start_call_timer()
                    elif self.room.phase == SPhase.BURYING:
                        self._on_turn_ready()
                    await self.broadcast_sync()
                    return

    async def _after_throw_failed(self, epoch: int) -> None:
        try:
            if self.room.config.throw_fail_show_delay > 0:
                await asyncio.sleep(self.room.config.throw_fail_show_delay)
        except asyncio.CancelledError:
            return
        if self.room.config.throw_fail_clear_delay > 0:
            async with self._next_step():
                if self.room.frame_epoch != epoch or self.room.phase != SPhase.THROW_FAILED:
                    return
                self.room.clear_failed_throw()
                await self.broadcast_sync()
            try:
                await asyncio.sleep(self.room.config.throw_fail_clear_delay)
            except asyncio.CancelledError:
                return
        async with self._next_step():
            if self.room.frame_epoch != epoch or self.room.phase != SPhase.THROW_FAILED:
                return
            ev = self.room.commit_failed_throw()
            if ev is not None:
                self._on_turn_ready()
                await self.broadcast_event({"type": "PLAYED", **ev}, include_sync=True)

    async def _after_trick_complete(self, epoch: int) -> None:
        try:
            if self.room.config.last_round_delay > 0:
                await asyncio.sleep(self.room.config.last_round_delay)
        except asyncio.CancelledError:
            return
        async with self._next_step():
            if self.room.frame_epoch != epoch or self.room.phase != SPhase.ROUND_END:
                return
            res = self.room.resolve_trick()
            if self.room.trick_history:
                trk = self.room.trick_history[-1]
                self.play_logger.record(
                    "trick",
                    {
                        "frameId": self.room.frame_id,
                        "frameNum": self.room.frame_num + 1,
                        "trickIndex": len(self.room.trick_history),
                        "leader": trk["leader"],
                        "leadSuit": trk["leadSuit"],
                        "plays": self._logged_plays(trk),
                        "winner": res["winner"],
                        "points": res["points"],
                        "defenderScore": self.room.defender_score,
                    },
                )
            if res["frameDone"]:
                self._cancel_turn_timer()
                self._cancel_auto_play_task()
                await self.broadcast_event(
                    {
                        "type": "TRICK_RESOLVED",
                        "winner": res["winner"],
                        "points": res["points"],
                    },
                    include_sync=True,
                )
                self._schedule_frame_task(self._after_frame_end(epoch))
            else:
                self._on_turn_ready()
                await self.broadcast_event(
                    {
                        "type": "TRICK_RESOLVED",
                        "winner": res["winner"],
                        "points": res["points"],
                    },
                    include_sync=True,
                )

    async def _after_frame_end(self, epoch: int) -> None:
        try:
            if self.room.config.frame_end_delay > 0:
                await asyncio.sleep(self.room.config.frame_end_delay)
        except asyncio.CancelledError:
            return
        async with self._next_step():
            if self.room.frame_epoch != epoch or self.room.phase != SPhase.FRAME_END:
                return
            res = self.room.finish_frame()
            self.log(
                f"Frame finished — defender={res['defenderScore']} "
                f"(koudi={res['koudi']} x{res['kittyMult']}), "
                f"team {res['upgradingTeam']} +{res['levelDelta']} -> levels={res['teamLevels']}"
            )
            self.play_logger.record(
                "frame_end",
                {
                    "frameId": self.room.frame_id - 1,
                    "frameNum": self.room.frame_num,
                    "seats": [self.room.seats[i].name if self.room.seats[i] else None for i in range(4)],
                    "trumpRank": res.get("trumpRank"),
                    "trumpSuit": res.get("trumpSuit"),
                    "callSeat": self.room.call_seat,
                    "callHistory": list(self.room.call_history),
                    "kitty": [c["alias"] for c in res.get("kitty", [])],
                    "initialHands": [[c["alias"] for c in h] for h in res.get("initialHands", [])],
                    "trickHistory": list(self.room.trick_history),
                    "defenderScore": res["defenderScore"],
                    "playScore": res.get("playScore"),
                    "koudi": res["koudi"],
                    "kittyMult": res["kittyMult"],
                    "kittyBonus": res.get("kittyBonus"),
                    "defenderPointCards": [c["alias"] for c in res.get("defenderPointCards", [])],
                    "kittyPointCards": [c["alias"] for c in res.get("kittyPointCards", [])],
                    "upgradingTeam": res["upgradingTeam"],
                    "dealerTeam": res["dealerTeam"],
                    "tookBank": res["tookBank"],
                    "levelDelta": res["levelDelta"],
                    "oldTeamLevels": res["oldTeamLevels"],
                    "teamLevels": res["teamLevels"],
                },
            )
            await self.broadcast_event(
                {
                    "type": "ENDFRAME",
                    "result": res,
                },
                include_sync=True,
            )


CHECK_FOR_CHANGES = {"Cache-Control": "no-cache"}  # browsers keep the page but ask each time whether it has changed


class PageFiles(StaticFiles):
    """Otherwise a browser may go on using an old program or style sheet for hours after an update."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if path.endswith((".js", ".css", ".html")):
            response.headers.update(CHECK_FOR_CHANGES)
        return response


def create_app(
    config: Optional[Union[GameConfig, ShengjiConfig]] = None,
    game_type: str = "double_hearts",
    disconnect_grace: float = 15.0,
    log_callback: Optional[Callable[[str], None]] = None,
    play_log_enabled: bool = False,
    play_log_dir: Optional[Path] = None,
    server_port: int = 0,
    bot_delay_ms: int = 0,
) -> FastAPI:
    """With `bot_delay_ms` > 0 four bots play each other and every page only watches (see bot_table.py)."""
    if isinstance(config, ShengjiConfig):
        game_type = "shengji"
    elif isinstance(config, GameConfig):
        game_type = "double_hearts"

    play_logger = _PlayLogger(
        game_type=game_type,
        port=server_port,
        log_dir=play_log_dir,
        enabled=play_log_enabled,
    )

    if game_type == "shengji":
        sj_cfg = config if isinstance(config, ShengjiConfig) else ShengjiConfig()
        manager: BaseConnectionManager = ShengjiConnectionManager(
            sj_cfg,
            disconnect_grace_seconds=disconnect_grace,
            log_callback=log_callback,
            play_logger=play_logger,
        )
        title = "Shengji (升级)"
        index_file = STATIC_DIR / "shengji.html"
    else:
        dh_cfg = config if isinstance(config, GameConfig) else GameConfig()
        manager = ConnectionManager(
            dh_cfg,
            disconnect_grace_seconds=disconnect_grace,
            log_callback=log_callback,
            play_logger=play_logger,
        )
        title = "DoubleHearts"
        index_file = STATIC_DIR / "index.html"

    app = FastAPI(title=title)
    app.state.manager = manager

    @app.on_event("startup")
    async def on_startup():
        if bot_delay_ms > 0:
            manager.bot_table = BotTable(manager, bot_delay_ms / 1000.0)
            await manager.bot_table.open()

    @app.on_event("shutdown")
    async def on_shutdown():
        await manager.shutdown()

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "bot_table.html" if bot_delay_ms > 0 else index_file, headers=CHECK_FOR_CHANGES)

    @app.get("/table")
    async def table():
        """The game page inside bot_table.html."""
        return FileResponse(index_file, headers=CHECK_FOR_CHANGES)

    @app.get("/health")
    async def health():
        payload = manager.health_payload()
        if manager.bot_table is not None:
            watchers = manager.bot_table.watchers
            payload.update(connections=watchers, botTable={"paused": manager.bot_table.paused, "watchers": watchers})
        return payload

    @app.post("/admin/config")
    async def update_config(req: Request):
        client_host = req.client.host if req.client else ""
        if client_host not in ("127.0.0.1", "::1", "localhost"):
            return JSONResponse({"error": "Forbidden"}, status_code=403)
        try:
            body = await req.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)

        async with manager._get_lock():
            if "grace_seconds" in body:
                grace = float(body["grace_seconds"])
                if grace >= 0:
                    manager.disconnect_grace_seconds = grace

            if manager.game_type == "shengji":
                cur: ShengjiConfig = manager.room.config
                new_cfg: Union[GameConfig, ShengjiConfig] = ShengjiConfig(
                    num_decks=int(body.get("num_decks", cur.num_decks)),
                    turn_timeout=int(body.get("turn_timeout", cur.turn_timeout)),
                    call_timeout=cur.call_timeout,
                    ai_call_delay=cur.ai_call_delay,
                    deal_card_delay=cur.deal_card_delay,
                    last_card_auto_delay=cur.last_card_auto_delay,
                    auto_play_delay=cur.auto_play_delay,
                    last_round_delay=cur.last_round_delay,
                    frame_end_delay=cur.frame_end_delay,
                    throw_fail_show_delay=cur.throw_fail_show_delay,
                    throw_fail_clear_delay=cur.throw_fail_clear_delay,
                )
            else:
                cur_dh: GameConfig = manager.room.config
                new_cfg = GameConfig(
                    num_decks=int(body.get("num_decks", cur_dh.num_decks)),
                    base_score=int(body.get("base_score", cur_dh.base_score)),
                    mult_exp=float(body.get("exp_mult", cur_dh.mult_exp)),
                    mult_get=float(body.get("get_mult", cur_dh.mult_get)),
                    cards_per_player=cur_dh.cards_per_player,
                    test_mode=cur_dh.test_mode,
                    turn_timeout=int(body.get("turn_timeout", cur_dh.turn_timeout)),
                    deal_card_delay=cur_dh.deal_card_delay,
                    last_card_auto_delay=cur_dh.last_card_auto_delay,
                    auto_play_delay=cur_dh.auto_play_delay,
                    last_round_delay=cur_dh.last_round_delay,
                    frame_end_delay=cur_dh.frame_end_delay,
                    end_showing_delay=cur_dh.end_showing_delay,
                )
            mode = manager.room.queue_config(new_cfg)
            if mode == "applied_now":
                manager.log(f"Config updated and applied immediately: {new_cfg.to_dict()}")
            else:
                manager.log(f"Config updated — queued for next frame: {new_cfg.to_dict()}")
            await manager.broadcast_sync()
            return {
                "ok": True,
                "mode": mode,
                "config": manager.room.config.to_dict(),
                "pendingConfig": manager.room.pending_config.to_dict() if manager.room.pending_config else None,
            }

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        token = ws.query_params.get("token")
        god_req = _parse_bool_param(ws.query_params.get("god"))
        conn_id = await manager.connect(ws, token, god_requested=god_req)
        try:
            while True:
                data = await ws.receive_text()
                await manager.handle_message(conn_id, data)
        except WebSocketDisconnect:
            await manager.disconnect(conn_id)
        except Exception:
            await manager.disconnect(conn_id)

    app.mount("/static", PageFiles(directory=str(STATIC_DIR)), name="static")
    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DoubleHearts & Shengji Web Server")
    p.add_argument(
        "--game",
        type=str,
        default="double_hearts",
        choices=["double_hearts", "shengji"],
        help="Game ruleset (default: double_hearts)",
    )
    p.add_argument("-p", "--port", type=int, default=23366, help="Server port (default: 23366)")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p.add_argument("-d", "--decks", type=int, default=2, choices=[1, 2], help="Number of decks (1 or 2)")
    p.add_argument("-b", "--base-score", type=int, default=10, help="DoubleHearts base score (default: 10)")
    p.add_argument("-e", "--exp-mult", type=float, default=0.4, help="DoubleHearts exposure multiplier (default: 0.4)")
    p.add_argument("-g", "--get-mult", type=float, default=0.4, help="DoubleHearts obtaining multiplier (default: 0.4)")
    p.add_argument("-t", "--test-cards", type=int, default=0, help="DoubleHearts test mode cards per player (1-26)")
    p.add_argument("--grace", type=float, default=15.0, help="Reconnect grace seconds (default: 15)")
    p.add_argument("--turn-timeout", type=int, default=121, help="Turn timeout in seconds (1-120 active; >120 infinite)")
    p.add_argument("--bots", type=int, default=0, metavar="MS",
                   help="Four bots play each other, each move taking at least MS ms; pages only watch (default: off)")
    p.add_argument("--parent-pid", type=int, default=0, help="Auto-exit if parent manager PID terminates")
    return p.parse_args()


def _start_parent_watchdog(parent_pid: int, srv: uvicorn.Server) -> None:
    if parent_pid <= 0:
        return

    def _watch() -> None:
        while True:
            time.sleep(0.5)
            dead = os.getppid() != parent_pid
            if not dead:
                try:
                    os.kill(parent_pid, 0)
                except OSError:
                    dead = True
            if dead:
                srv.should_exit = True
                try:
                    _default_stdout_log(f"Parent manager (PID {parent_pid}) exited — stopping server.")
                except Exception:
                    pass
                time.sleep(2.5)
                os._exit(0)

    threading.Thread(target=_watch, name="ParentWatchdog", daemon=True).start()


# Default ASGI app for `uvicorn server:app`
app = create_app()


if __name__ == "__main__":
    args = parse_args()
    if args.game == "shengji":
        cfg: Union[GameConfig, ShengjiConfig] = ShengjiConfig(
            num_decks=args.decks,
            turn_timeout=args.turn_timeout,
        )
        _default_stdout_log(f"Starting Shengji (升级) server on http://localhost:{args.port} (bot {SHENGJI_BOT_VERSION})")
        _default_stdout_log(
            f"Config: decks={cfg.num_decks}, kitty={cfg.kitty_size}, threshold={cfg.score_threshold}, step={cfg.score_step}, grace={args.grace}s, turnTimeout={args.turn_timeout}s"
        )
    else:
        cfg = GameConfig(
            num_decks=args.decks,
            base_score=args.base_score,
            mult_exp=args.exp_mult,
            mult_get=args.get_mult,
            cards_per_player=args.test_cards,
            test_mode=args.test_cards > 0,
            turn_timeout=args.turn_timeout,
        )
        _default_stdout_log(f"Starting DoubleHearts server on http://localhost:{args.port}")
        _default_stdout_log(
            f"Config: decks={cfg.num_decks}, base={cfg.base_score}, exp={cfg.mult_exp}, get={cfg.mult_get}, grace={args.grace}s, turnTimeout={args.turn_timeout}s"
        )
    if args.bots > 0:
        _default_stdout_log(f"Four bots play each other, at least {args.bots} ms per move; the game stands still while nobody watches")
    run_app = create_app(
        cfg,
        game_type=args.game,
        disconnect_grace=args.grace,
        play_log_enabled=True,
        server_port=args.port,
        bot_delay_ms=args.bots,
    )
    uv_cfg = uvicorn.Config(run_app, host=args.host, port=args.port, log_level="warning", access_log=False)
    uv_srv = uvicorn.Server(uv_cfg)
    _start_parent_watchdog(args.parent_pid, uv_srv)
    uv_srv.run()
