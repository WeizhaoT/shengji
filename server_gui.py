#!/usr/bin/env python3
"""Browser-based multi-instance, multi-process Server Manager (replaces Tkinter).

Why browser-based instead of Tkinter?
macOS Python 3.9 ships Tk 8.6.12, which has a known Cocoa/Aqua bug that swallows
button clicks intermittently. Running a tiny localhost FastAPI control panel in
the user's browser guarantees 100% reliable button clicks with zero extra deps.

Properties:
- Does NOT automatically launch any game server on startup.
- Each game server instance runs in its own OS process (`subprocess.Popen`) on its own port.
- Supports configuring new and existing individual server instances (incl. Turn Timeout).
- Remembers the last-used configuration combination in `web/.gui_config.json`.
- Cleanly terminates all running child game server processes on shutdown / Ctrl+C / window close.
"""
from __future__ import annotations

import atexit
import collections
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

WEB_DIR = Path(__file__).parent
SERVER_SCRIPT = WEB_DIR / "server.py"
ADMIN_HTML = WEB_DIR / "static" / "admin.html"
CONFIG_FILE = WEB_DIR / ".gui_config.json"

GAME_SHORT = {
    "double_hearts": "DoubleHearts",
    "shengji": "Shengji / 升级",
}

DEFAULT_PREFS = {
    "game_type": "double_hearts",
    "port": 23366,
    "num_decks": 2,
    "base_score": 10,
    "exp_mult": 0.4,
    "get_mult": 0.4,
    "grace_seconds": 15.0,
    "turn_timeout": 121,  # >120 => infinite (no timer)
}


def load_last_config() -> dict:
    prefs = dict(DEFAULT_PREFS)
    if CONFIG_FILE.exists():
        try:
            raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in DEFAULT_PREFS:
                    if k in raw:
                        prefs[k] = raw[k]
        except Exception:
            pass
    return prefs


def save_last_config(prefs: dict) -> None:
    try:
        clean = {k: prefs.get(k, DEFAULT_PREFS[k]) for k in DEFAULT_PREFS}
        CONFIG_FILE.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    return "127.0.0.1"


def is_port_free(port: int, host: str = "0.0.0.0") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


@dataclass
class InstanceConfig:
    instance_id: str
    name: str
    game_type: str  # "double_hearts" | "shengji"
    port: int
    num_decks: int = 2
    base_score: int = 10
    exp_mult: float = 0.4
    get_mult: float = 0.4
    grace_seconds: float = 15.0
    turn_timeout: int = 121  # >120 => infinite
    bot_delay_ms: int = 0  # >0: four bots play each other, each move taking at least this long; pages only watch

    def to_command(self) -> List[str]:
        cmd = [
            sys.executable,
            "-u",
            str(SERVER_SCRIPT),
            "--game",
            self.game_type,
            "-p",
            str(self.port),
            "-d",
            str(self.num_decks),
            "--grace",
            str(self.grace_seconds),
            "--turn-timeout",
            str(self.turn_timeout),
            "--parent-pid",
            str(os.getpid()),
        ]
        if self.game_type == "double_hearts":
            cmd.extend(
                [
                    "-b",
                    str(self.base_score),
                    "-e",
                    str(self.exp_mult),
                    "-g",
                    str(self.get_mult),
                ]
            )
        if self.bot_delay_ms > 0:
            cmd.extend(["--bots", str(self.bot_delay_ms)])
        return cmd

    def to_prefs(self) -> dict:
        return {
            "game_type": self.game_type,
            "port": self.port,
            "num_decks": self.num_decks,
            "base_score": self.base_score,
            "exp_mult": self.exp_mult,
            "get_mult": self.get_mult,
            "grace_seconds": self.grace_seconds,
            "turn_timeout": self.turn_timeout,
        }


class ServerInstance:
    """Represents a single independently managed server OS process."""

    def __init__(self, config: InstanceConfig, max_log_lines: int = 600) -> None:
        self.config = config
        self.proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._lifecycle_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self.logs: Deque[str] = collections.deque(maxlen=max_log_lines)
        self.status: str = "Stopped"
        self.last_error: Optional[str] = None
        self.health: Optional[dict] = None
        self._stop_requested = False

    def append_log(self, line: str) -> None:
        if not line.endswith("\n"):
            line += "\n"
        if not line.startswith("["):
            ts = datetime.now().strftime("%H:%M:%S")
            line = f"[{ts}] {line}"
        with self._log_lock:
            self.logs.append(line)

    def clear_logs(self) -> None:
        with self._log_lock:
            self.logs.clear()

    def get_logs_text(self) -> str:
        with self._log_lock:
            return "".join(self.logs)

    @property
    def is_alive(self) -> bool:
        proc = self.proc
        return proc is not None and proc.poll() is None

    @property
    def pid(self) -> Optional[int]:
        proc = self.proc
        return proc.pid if proc is not None and proc.poll() is None else None

    def start(self) -> Tuple[bool, Optional[str]]:
        with self._lifecycle_lock:
            if self.is_alive:
                return True, None
            if not is_port_free(self.config.port):
                err = f"Port {self.config.port} is already in use."
                self.status = "Error"
                self.last_error = err
                self.append_log(f"ERROR: {err}")
                return False, err

            self._stop_requested = False
            self.last_error = None
            self.health = None
            self.status = "Starting"
            cmd = self.config.to_command()
            tt = f"{self.config.turn_timeout}s" if 1 <= self.config.turn_timeout <= 120 else "∞"
            self.append_log(
                f"Launching {GAME_SHORT.get(self.config.game_type, self.config.game_type)} on port {self.config.port} (turnTimeout={tt})..."
            )
            try:
                env = dict(os.environ)
                env["PYTHONUNBUFFERED"] = "1"
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(WEB_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                self.proc = proc
            except Exception as exc:
                self.status = "Error"
                self.last_error = str(exc)
                self.append_log(f"ERROR: Failed to launch process: {exc}")
                return False, str(exc)

            self.append_log(f"Process started (PID {proc.pid}).")

            def _reader() -> None:
                try:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        self.append_log(raw_line.rstrip("\r\n"))
                except Exception:
                    pass
                rc = proc.wait()
                if self.proc is proc:
                    if self._stop_requested:
                        self.status = "Stopped"
                        self.append_log(f"Process stopped (PID {proc.pid}).")
                    elif rc != 0:
                        self.status = "Error"
                        self.last_error = f"Exited with code {rc}"
                        self.append_log(f"ERROR: Process exited unexpectedly (code {rc}).")
                    else:
                        self.status = "Stopped"
                        self.append_log(f"Process exited cleanly (PID {proc.pid}).")
                    self.health = None

            self._reader_thread = threading.Thread(
                target=_reader,
                name=f"ServerLog-{self.config.instance_id}",
                daemon=True,
            )
            self._reader_thread.start()
            return True, None

    def stop(self, timeout: float = 3.0) -> None:
        with self._lifecycle_lock:
            proc = self.proc
            if proc is None:
                self.status = "Stopped"
                self.health = None
                return
            self._stop_requested = True
            self.status = "Stopping"
            if proc.poll() is None:
                self.append_log(f"Stopping process (PID {proc.pid})...")
                try:
                    proc.terminate()
                except Exception:
                    pass
                deadline = time.monotonic() + timeout
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.5)
                    except Exception:
                        pass
            if self._reader_thread is not None and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=0.5)
            self.proc = None
            self._reader_thread = None
            self.health = None
            self.status = "Stopped"

    def poll_health(self, timeout: float = 0.45) -> None:
        if not self.is_alive:
            if self.status in ("Starting", "Running", "Stopping"):
                self.status = "Stopped" if self._stop_requested else self.status
            self.health = None
            return
        url = f"http://127.0.0.1:{self.config.port}/health"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if self.is_alive and not self._stop_requested:
                        self.health = data
                        self.status = "Running"
        except Exception:
            if self.status == "Running" and not self._stop_requested:
                self.status = "Starting"

    def to_dict(self, lan_ip: str) -> dict:
        h = self.health or {}
        alive = self.is_alive
        return {
            "id": self.config.instance_id,
            "name": self.config.name,
            "gameType": self.config.game_type,
            "port": self.config.port,
            "numDecks": self.config.num_decks,
            "baseScore": self.config.base_score,
            "expMult": self.config.exp_mult,
            "getMult": self.config.get_mult,
            "graceSeconds": self.config.grace_seconds,
            "turnTimeout": self.config.turn_timeout,
            "botDelayMs": self.config.bot_delay_ms,
            "alive": alive,
            "pid": self.pid,
            "status": self.status,
            "lastError": self.last_error,
            "phase": h.get("phase", "-") if alive else "-",
            "seated": h.get("seated", 0) if alive else 0,
            "frameNum": h.get("frameNum", 0) if alive else 0,
            "localUrl": f"http://localhost:{self.config.port}",
            "lanUrl": f"http://{lan_ip}:{self.config.port}",
            "health": h if alive else None,
            "logs": self.get_logs_text(),
        }


class InstanceManager:
    """Owns the registry of independent ServerInstance processes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.instances: Dict[str, ServerInstance] = {}
        self._next_seq = 1

    def suggest_next_port(self, start: int = 23366) -> int:
        used = {inst.config.port for inst in self.list_instances()}
        port = max(1, start)
        while port in used:
            port += 1
            if port > 65535:
                return start
        return port

    def free_port(self, start: int) -> int:
        """`start`, or the first port after it that no instance has and nothing listens on."""
        port = self.suggest_next_port(start)
        while port < 65535 and not is_port_free(port):
            port = self.suggest_next_port(port + 1)
        return port

    def list_instances(self) -> List[ServerInstance]:
        with self._lock:
            return list(self.instances.values())

    def get(self, instance_id: str) -> Optional[ServerInstance]:
        with self._lock:
            return self.instances.get(instance_id)

    def add_instance(
        self,
        game_type: str,
        port: int,
        num_decks: int = 2,
        base_score: int = 10,
        exp_mult: float = 0.4,
        get_mult: float = 0.4,
        grace_seconds: float = 15.0,
        turn_timeout: int = 121,
        name: str = "",
        bot_delay_ms: int = 0,
    ) -> Tuple[Optional[ServerInstance], Optional[str]]:
        with self._lock:
            for existing in self.instances.values():
                if existing.config.port == port:
                    return None, f"Port {port} is already assigned to instance '{existing.config.name}'."
            iid = f"srv-{self._next_seq}"
            self._next_seq += 1
            display_name = name.strip() or f"{GAME_SHORT.get(game_type, game_type)} #{self._next_seq - 1}"
            cfg = InstanceConfig(
                instance_id=iid,
                name=display_name,
                game_type=game_type,
                port=port,
                num_decks=num_decks,
                base_score=base_score,
                exp_mult=exp_mult,
                get_mult=get_mult,
                grace_seconds=grace_seconds,
                turn_timeout=turn_timeout,
                bot_delay_ms=bot_delay_ms,
            )
            inst = ServerInstance(cfg)
            self.instances[iid] = inst
            return inst, None

    def update_instance(self, instance_id: str, new_cfg: InstanceConfig) -> Tuple[bool, Optional[str]]:
        with self._lock:
            inst = self.instances.get(instance_id)
            if inst is None:
                return False, "Instance not found."
            for other_id, other in self.instances.items():
                if other_id != instance_id and other.config.port == new_cfg.port:
                    return False, f"Port {new_cfg.port} is already assigned to '{other.config.name}'."
            inst.config = new_cfg
            return True, None

    def remove_instance(self, instance_id: str, stop_timeout: float = 2.5) -> None:
        with self._lock:
            inst = self.instances.pop(instance_id, None)
        if inst is not None:
            inst.stop(timeout=stop_timeout)

    def stop_all(self, timeout: float = 2.5) -> None:
        insts = self.list_instances()
        threads = []
        for inst in insts:
            t = threading.Thread(target=inst.stop, args=(timeout,), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=timeout + 1.0)

    def poll_all_health(self) -> None:
        for inst in self.list_instances():
            if inst.is_alive:
                inst.poll_health()


def _validate_payload(body: dict) -> dict:
    game_type = str(body.get("game_type", "double_hearts"))
    if game_type not in ("double_hearts", "shengji"):
        raise ValueError("Invalid game type.")
    port = int(body.get("port", 23366))
    if not (1 <= port <= 65535):
        raise ValueError("Port must be between 1 and 65535.")
    num_decks = int(body.get("num_decks", 2))
    if num_decks not in (1, 2):
        raise ValueError("Decks must be 1 or 2.")
    grace_seconds = float(body.get("grace_seconds", 15.0))
    if grace_seconds < 0:
        raise ValueError("Grace timeout cannot be negative.")
    turn_timeout = int(body.get("turn_timeout", 121))
    if turn_timeout < 0:
        raise ValueError("Turn timeout must be >= 0 (>120 = infinite).")
    bot_delay_ms = int(body.get("bot_delay_ms", 0))
    if not (0 <= bot_delay_ms <= 60000):
        raise ValueError("Bot delay must be between 0 and 60000 ms.")
    base_score = int(body.get("base_score", 10)) if game_type == "double_hearts" else 10
    exp_mult = float(body.get("exp_mult", 0.4)) if game_type == "double_hearts" else 0.4
    get_mult = float(body.get("get_mult", 0.4)) if game_type == "double_hearts" else 0.4
    if game_type == "double_hearts" and (base_score <= 0 or exp_mult <= 0 or get_mult <= 0):
        raise ValueError("Base Score and Multipliers must be positive.")
    return {
        "game_type": game_type,
        "name": str(body.get("name", "")).strip(),
        "port": port,
        "num_decks": num_decks,
        "grace_seconds": grace_seconds,
        "turn_timeout": turn_timeout,
        "base_score": base_score,
        "exp_mult": exp_mult,
        "get_mult": get_mult,
        "bot_delay_ms": bot_delay_ms,
    }


def discover_external_servers(managed_pids: set[int], lan_ip: str) -> List[dict]:
    """Scan OS processes for any running `server.py` instances not owned by this manager."""
    found: List[dict] = []
    my_pid = os.getpid()
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid,ppid,args"],
            text=True,
            timeout=2.0,
        )
    except Exception:
        return found

    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        args_str = parts[2]
        if pid == my_pid or pid in managed_pids:
            continue
        if "server.py" not in args_str or "server_gui.py" in args_str:
            continue
        # Ensure it's a python server.py invocation (not grep/editor)
        if not re.search(r"\bpython\S*\s+.*\bserver\.py\b", args_str, re.I):
            continue

        # Parse CLI flags gracefully (handles older versions without --game / --turn-timeout)
        def _flag(pattern: str, default: str) -> str:
            m = re.search(pattern, args_str)
            return m.group(1) if m else default

        port = int(_flag(r"(?:-p|--port)[=\s]+(\d+)", "23366"))
        game_type = _flag(r"--game[=\s]+(double_hearts|shengji)", "double_hearts")
        num_decks = int(_flag(r"(?:-d|--decks)[=\s]+(\d+)", "2"))
        turn_timeout = int(_flag(r"--turn-timeout[=\s]+(\d+)", "121"))
        grace = float(_flag(r"--grace[=\s]+([0-9.]+)", "15"))
        bot_delay_ms = int(_flag(r"--bots[=\s]+(\d+)", "0"))

        health = None
        status = "Running"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.35) as resp:
                if resp.status == 200:
                    health = json.loads(resp.read().decode("utf-8"))
                    if health.get("gameType") in ("double_hearts", "shengji"):
                        game_type = health["gameType"]
        except Exception:
            status = "Starting"

        h = health or {}
        found.append(
            {
                "id": f"ext-{pid}",
                "name": f"External (PID {pid})",
                "gameType": game_type,
                "port": port,
                "numDecks": num_decks,
                "baseScore": 10,
                "expMult": 0.4,
                "getMult": 0.4,
                "graceSeconds": grace,
                "turnTimeout": turn_timeout,
                "botDelayMs": bot_delay_ms,
                "alive": True,
                "external": True,
                "pid": pid,
                "ppid": ppid,
                "status": status,
                "lastError": None,
                "phase": h.get("phase", "-"),
                "seated": h.get("seated", 0),
                "frameNum": h.get("frameNum", 0),
                "localUrl": f"http://localhost:{port}",
                "lanUrl": f"http://{lan_ip}:{port}",
                "health": health,
                "logs": f"[External process PID {pid}, PPID {ppid}]\nCommand: {args_str}\n\n(Note: stdout is owned by its original launcher. Click Restart to take it over under this manager.)",
            }
        )
    return found


def kill_external_pid(pid: int, timeout: float = 2.5) -> bool:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return True
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.08)
        except OSError:
            return True
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    return True


def create_manager_app(on_shutdown_request=None) -> FastAPI:
    app = FastAPI(title="Card Game Server Manager")
    manager = InstanceManager()
    app.state.manager = manager
    stop_poller = threading.Event()
    ext_lock = threading.Lock()
    ext_cache: List[dict] = []

    def _poller() -> None:
        nonlocal ext_cache
        tick = 0
        while not stop_poller.is_set():
            manager.poll_all_health()
            if tick % 2 == 0:
                managed_pids = {inst.pid for inst in manager.list_instances() if inst.pid is not None}
                scanned = discover_external_servers(managed_pids, get_lan_ip())
                with ext_lock:
                    ext_cache = scanned
            tick += 1
            time.sleep(0.75)

    poller_thr = threading.Thread(target=_poller, daemon=True)
    poller_thr.start()

    @app.on_event("shutdown")
    async def _on_shutdown() -> None:
        stop_poller.set()
        manager.stop_all(timeout=2.5)

    @app.get("/")
    async def index():
        return FileResponse(ADMIN_HTML)

    @app.get("/api/state")
    async def get_state():
        lan_ip = get_lan_ip()
        with ext_lock:
            ext_list = list(ext_cache)
        managed = [inst.to_dict(lan_ip) for inst in manager.list_instances()]
        for m in managed:
            m["external"] = False
        return {
            "lanIp": lan_ip,
            "defaults": load_last_config(),
            "instances": managed + ext_list,
        }

    @app.post("/api/instances")
    async def create_instance(req: Request):
        try:
            body = await req.json()
            parsed = _validate_payload(body)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        start_now = bool(body.get("start_now", False))
        if parsed["bot_delay_ms"] > 0:
            parsed["port"] = manager.free_port(parsed["port"])  # opened with one click: any port will do
        inst, err = manager.add_instance(**parsed)
        if err or inst is None:
            return JSONResponse({"error": err or "Cannot create instance"}, status_code=400)
        save_last_config(inst.config.to_prefs())
        if start_now:
            threading.Thread(target=inst.start, daemon=True).start()
        return {
            "instance": inst.to_dict(get_lan_ip()),
            "nextPort": manager.suggest_next_port(parsed["port"] + 1),
            "defaults": load_last_config(),
        }

    @app.put("/api/instances/{iid}")
    async def update_instance(iid: str, req: Request):
        inst = manager.get(iid)
        if inst is None:
            return JSONResponse({"error": "Instance not found"}, status_code=404)
        try:
            body = await req.json()
            parsed = _validate_payload(body)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        old_cfg = inst.config
        parsed["bot_delay_ms"] = old_cfg.bot_delay_ms  # who plays does not change
        new_cfg = InstanceConfig(instance_id=iid, **parsed)
        ok, err = manager.update_instance(iid, new_cfg)
        if not ok:
            return JSONResponse({"error": err or "Cannot update"}, status_code=400)
        save_last_config(new_cfg.to_prefs())

        apply_mode = "saved_stopped"
        if inst.is_alive:
            needs_restart = (old_cfg.port != new_cfg.port) or (old_cfg.game_type != new_cfg.game_type)
            if needs_restart:
                inst.append_log("Port or game type changed — restarting server to apply.")
                apply_mode = "restarted"
                def _do_restart() -> None:
                    inst.stop(timeout=2.5)
                    inst.start()
                threading.Thread(target=_do_restart, daemon=True).start()
            else:
                # Hot-update gameplay config without restarting! Applied now if idle, else next frame.
                try:
                    payload = json.dumps(new_cfg.to_prefs()).encode("utf-8")
                    r = urllib.request.Request(
                        f"http://127.0.0.1:{new_cfg.port}/admin/config",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(r, timeout=2.0) as resp:
                        resp_data = json.loads(resp.read().decode("utf-8"))
                        apply_mode = resp_data.get("mode", "queued_next_frame")
                    if apply_mode == "applied_now":
                        inst.append_log("Configuration applied immediately (no restart).")
                    else:
                        inst.append_log("Configuration queued for next frame (no restart).")
                except Exception as exc:
                    apply_mode = "push_failed"
                    inst.append_log(f"WARNING: Could not push live config ({exc}); will apply on next start.")
        else:
            inst.append_log("Configuration updated.")

        return {
            "instance": inst.to_dict(get_lan_ip()),
            "mode": apply_mode,
            "defaults": load_last_config(),
        }

    @app.post("/api/instances/{iid}/start")
    async def start_instance(iid: str):
        inst = manager.get(iid)
        if inst is None:
            return JSONResponse({"error": "Instance not found"}, status_code=404)
        threading.Thread(target=inst.start, daemon=True).start()
        return {"ok": True}

    @app.post("/api/instances/{iid}/stop")
    async def stop_instance(iid: str):
        if iid.startswith("ext-"):
            try:
                pid = int(iid[4:])
            except ValueError:
                return JSONResponse({"error": "Invalid external PID"}, status_code=400)
            threading.Thread(target=kill_external_pid, args=(pid, 2.5), daemon=True).start()
            return {"ok": True}
        inst = manager.get(iid)
        if inst is None:
            return JSONResponse({"error": "Instance not found"}, status_code=404)
        threading.Thread(target=inst.stop, args=(2.5,), daemon=True).start()
        return {"ok": True}

    @app.post("/api/instances/{iid}/restart")
    async def restart_instance(iid: str):
        if iid.startswith("ext-"):
            # Take over an external/legacy process: kill it, then spawn under this manager!
            with ext_lock:
                ext = next((x for x in ext_cache if x["id"] == iid), None)
            if ext is None:
                return JSONResponse({"error": "External process not found"}, status_code=404)
            pid = ext["pid"]
            inst, err = manager.add_instance(
                game_type=ext["gameType"],
                port=ext["port"],
                num_decks=ext["numDecks"],
                grace_seconds=ext["graceSeconds"],
                turn_timeout=ext["turnTimeout"],
                bot_delay_ms=ext["botDelayMs"],
                name=f"Adopted ({ext['port']})",
            )
            if err or inst is None:
                return JSONResponse({"error": err or "Cannot adopt instance"}, status_code=400)

            def _adopt() -> None:
                kill_external_pid(pid, 2.5)
                inst.start()

            threading.Thread(target=_adopt, daemon=True).start()
            return {"ok": True, "newId": inst.config.instance_id}
        inst = manager.get(iid)
        if inst is None:
            return JSONResponse({"error": "Instance not found"}, status_code=404)
        def _do() -> None:
            inst.stop(timeout=2.5)
            inst.start()
        threading.Thread(target=_do, daemon=True).start()
        return {"ok": True}

    @app.delete("/api/instances/{iid}")
    async def remove_instance(iid: str):
        manager.remove_instance(iid, stop_timeout=2.5)
        return {"ok": True}

    @app.post("/api/instances/{iid}/clear-log")
    async def clear_log(iid: str):
        inst = manager.get(iid)
        if inst is None:
            return JSONResponse({"error": "Instance not found"}, status_code=404)
        inst.clear_logs()
        return {"ok": True}

    @app.post("/api/shutdown")
    async def shutdown_manager():
        def _exit() -> None:
            time.sleep(0.2)
            manager.stop_all(timeout=2.5)
            if on_shutdown_request is not None:
                on_shutdown_request()
        threading.Thread(target=_exit, daemon=True).start()
        return {"ok": True}

    return app


def pick_admin_port(start: int = 23300) -> int:
    port = start
    while port < 65535 and not is_port_free(port, "127.0.0.1"):
        port += 1
    return port


def main() -> None:
    no_browser = "--no-browser" in sys.argv
    port = pick_admin_port(23300)
    url = f"http://127.0.0.1:{port}"
    server_holder: List[uvicorn.Server] = []

    def _request_exit() -> None:
        if server_holder:
            server_holder[0].should_exit = True

    app = create_manager_app(on_shutdown_request=_request_exit)
    atexit.register(lambda: app.state.manager.stop_all(timeout=2.0))
    for sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, lambda _s, _f: _request_exit())
            except Exception:
                pass

    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    srv = uvicorn.Server(uv_cfg)
    server_holder.append(srv)

    print(f"Card Game Server Manager running at {url}", flush=True)
    print("No game servers are started automatically. Close this terminal or click '停止全部并退出' to stop all.", flush=True)

    if not no_browser:
        def _open() -> None:
            time.sleep(0.5)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    srv.run()


if __name__ == "__main__":
    main()
