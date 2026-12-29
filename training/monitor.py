"""Live training dashboard in the browser (standard library + numpy).

  python -m training.monitor --runs training/runs --data training/data --results training/results
  then open http://localhost:8765

It finds new work by itself: running `training.*` commands (macOS/Linux), every */log.jsonl below --runs,
every folder of .npz shards below --data and every evaluation .json below --results. On Windows running
commands are not listed; a run counts as active while its log keeps growing.

--live DIR (optional) adds what this computer cannot see by itself:
  labels.json   {"run name": "text to show"}
  queue.json    ["next task", ...]
  remote/*.json {"name", "seen" (unix time), "online", "note", "tasks": [[seconds, [argv...]]], "data": {folder: decisions}}
The page only reads files, and only this computer can open it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ACTIVE_S = 240      # a log that grew within this time belongs to a running training
CHART_RUNS = 6      # newest runs drawn per game; older ones stay in the table


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def seconds(etime: str) -> int:
    days, _, rest = etime.rpartition("-")
    total = 0
    for part in rest.split(":"):
        total = total * 60 + int(part)
    return total + 86400 * int(days or 0)


def local_commands() -> List[list]:
    try:
        out = subprocess.run(["ps", "-axo", "etime=,command="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.splitlines():
        etime, _, command = line.strip().partition(" ")
        if "training." not in command and "distill.py" not in command:
            continue
        try:
            argv = shlex.split(command)
        except ValueError:
            continue
        if argv and "python" in Path(argv[0]).name.lower():
            found.append([seconds(etime), argv])
    return found


def short(spec: str) -> str:
    """A readable agent name: net:/long/path/runs/dh_M3/best.npz?gate=5 -> dh_M3 (gate=5)."""
    head, _, query = spec.partition("?")
    if head.startswith(("net:", "file:")):
        path = Path(head.split(":", 1)[1])
        head = path.parent.name if path.name.startswith("best") else path.stem
    opts = ", ".join(kv for kv in query.split("&") if kv)
    return f"{head} ({opts})" if opts else head


class State:
    def __init__(self, a: argparse.Namespace):
        self.a, self.counts, self.slots = a, {}, {"dh": {}, "sj": {}}

    def label(self, name: str) -> str:
        return self.labels.get(name, name)

    # ---- files
    def runs(self) -> List[dict]:
        found: Dict[str, dict] = {}
        for root in self.a.runs:
            for log in Path(root).glob("*/log.jsonl"):
                try:
                    recs = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
                    stamp = log.stat()
                except (OSError, ValueError):
                    continue
                if not recs:
                    continue
                name, gains = log.parent.name, [k for k in recs[-1] if k.startswith("gain@")]
                game = "sj" if any("0." in k for k in gains) or name.startswith("sj") else "dh"
                points = []
                for r in recs:
                    points.append([r["minutes"], round(100 * (1 - r["adv"] / r["adv_null"]), 3) if r.get("adv_null") else 0,
                                   max((r[k] for k in gains if k in r), default=0)])
                best = min(range(len(recs)), key=lambda i: recs[i]["score"])
                found[name] = {
                    "name": name, "label": self.label(name), "game": game, "points": points, "best": points[best],
                    "last": points[-1], "speed": recs[-1].get("samples_per_s"), "updated": stamp.st_mtime,
                    "active": time.time() - stamp.st_mtime < ACTIVE_S,
                }
        runs = sorted(found.values(), key=lambda r: r["updated"] - 60 * r["last"][0])  # oldest start first
        for game, slots in self.slots.items():
            shown = [r for r in runs if r["game"] == game][-CHART_RUNS:]
            for gone in set(slots) - {r["name"] for r in shown}:
                del slots[gone]
            for r in shown:
                if r["name"] not in slots:  # a run keeps its colour for as long as it is drawn
                    slots[r["name"]] = min(set(range(CHART_RUNS)) - set(slots.values()))
                r["slot"] = slots[r["name"]]
        return runs

    def decisions(self, folder: Path) -> int:
        total = 0
        for f in folder.glob("*.npz"):
            if ".tmp" in f.name:
                continue
            if str(f) not in self.counts:
                try:
                    with np.load(f) as z:
                        self.counts[str(f)] = len(z["K"])
                except (OSError, KeyError, ValueError):
                    continue
            total += self.counts[str(f)]
        return total

    def data(self) -> List[dict]:
        rows = []
        for root in self.a.data:
            root = Path(root)
            for d in sorted({f.parent for f in root.rglob("*.npz")}):
                rows.append({"where": "本机", "name": f"{root.name}/{d.relative_to(root)}".removesuffix("/."), "n": self.decisions(d),
                             "path": str(d.resolve())})
        return rows

    def results(self) -> List[dict]:
        rows, self.ladder = [], {}
        for root in self.a.results:
            for f in Path(root).glob("*.json"):
                r = read_json(f, {})
                if "margin" in r:
                    a = r.get("a_label") or self.label(short(r["a"]))
                    self.add_deals(a, r)
                    rows.append({k: r.get(k) for k in ("game", "deals", "margin", "se", "set", "illegal_a", "points_margin", "points_se")}
                                | {"a": a, "b": self.label(short(r["b"])), "ms": r["ms_a"]["mean"], "time": f.stat().st_mtime})
        return sorted(rows, key=lambda r: -r["time"])

    def add_deals(self, name: str, r: dict) -> None:
        """Collect a test against the current AI or the rule policy, deal by deal (a repeated deal counts once)."""
        raw = r["b"]
        against = "current" if raw.startswith(("current", "@sj_current")) else "auto" if raw == "auto" else None
        if against is None or raw == r["a"]:
            return
        e = self.ladder.setdefault((r["game"], name), {"current": {}, "auto": {}, "ms": 0.0, "points": {}})
        for d in r.get("per_deal", []):
            e[against][d["seed"]] = float(np.mean(d["margins"]))
        if against == "current":
            e["ms"] = r["ms_a"]["mean"]
            if r.get("points_margin") is not None:
                e["points"][r["first_seed"]] = (r["points_margin"], r["deals"])

    def ranking(self) -> dict:
        """Everything tested on at least 40 deals against the current AI, best first (sj: equal levels -> card points)."""
        def pooled(deals):
            x = np.array(list(deals.values()))
            return None if len(x) < 20 else {"margin": float(x.mean()), "se": float(x.std(ddof=1) / len(x) ** 0.5), "deals": len(x)}

        out = {}
        for game in ("dh", "sj"):
            rows = []
            for (g, name), e in self.ladder.items():
                if g == game and len(e["current"]) >= 40:
                    n = sum(k for _, k in e["points"].values())
                    rows.append({"name": name, "ms": e["ms"], "current": pooled(e["current"]), "auto": pooled(e["auto"]),
                                 "points": sum(p * k for p, k in e["points"].values()) / n if n else None})
            rows.sort(key=lambda r: (-round(r["current"]["margin"], 3), -(r["points"] or 0)))
            own = self.ladder.get((game, self.label("current" if game == "dh" else "current (sec=0.15)")))
            out[game] = {"rows": rows[:6], "current_vs_auto": pooled(own["auto"]) if own else None}
        return out

    # ---- commands
    def task(self, where: str, elapsed: float, argv: List[str], runs: List[dict], data: Dict[str, int]) -> Optional[dict]:
        text = " ".join(argv)
        opt = {argv[i][2:]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
        kind = next((k for k in ("train", "selfplay", "evaluate", "ratings") if f"training.{k}" in argv), None)
        if kind is None and re.search(r"distill\.py ", text):
            i = next(i for i, x in enumerate(argv) if x.endswith("distill.py"))
            keys = ("repo", "game", "out", "minutes", "workers", "seed")
            kind, opt = "distill", dict(zip(keys, argv[i + 1:]))
        if kind is None:
            return None
        t = {"where": where, "game": opt.get("game"), "elapsed": elapsed, "limit": None, "detail": ""}
        if kind == "train":
            name = Path(opt.get("out", "")).name
            run = next((r for r in runs if r["name"] == name), None)
            t |= {"run": name, "title": "训练 " + self.label(name), "limit": 60 * float(opt.get("max-minutes", 0)) or None}
            if run:
                t["detail"] = f"解释率 {run['last'][1]:.2f}%（最好 {run['best'][1]:.2f}%），{run['speed']:,} 条/秒"
        elif kind in ("selfplay", "distill"):
            n = data.get(f"{where}|{opt.get('out')}") if where != "本机" else data.get(str(Path(opt.get("out", ".")).resolve()))
            t |= {"title": "生成数据（搜索打分）" if kind == "distill" else "生成数据（自对弈）", "limit": 60 * float(opt.get("minutes", 60))}
            t["detail"] = f"{opt.get('workers', '?')} 个进程" + (f"，已存盘 {n:,} 条" if n is not None else "")
        elif kind == "evaluate":
            t |= {"title": "测试牌力", "detail": f"{self.label(short(opt.get('a', '?')))} 对 {self.label(short(opt.get('b', '?')))}，{opt.get('deals', '?')} 副牌"}
        else:
            t |= {"title": "计算等级分"}
        return t

    def snapshot(self) -> dict:
        live = Path(self.a.live) if self.a.live else None
        self.labels = read_json(live / "labels.json", {}) if live else {}
        runs, data = self.runs(), self.data()
        counts, tasks, remotes = {d.pop("path"): d["n"] for d in data}, [], []
        for elapsed, argv in local_commands():
            tasks.append(self.task("本机", elapsed, argv, runs, counts))
        for f in sorted((live / "remote").glob("*.json")) if live else []:
            r = read_json(f, None)
            if not r:
                continue
            age = time.time() - r["seen"]
            remotes.append({"name": r["name"], "online": r["online"] and age < 300, "age": age, "note": r.get("note", "")})
            if not remotes[-1]["online"]:
                continue
            for folder, n in r.get("data", {}).items():
                counts[f"{r['name']}|{folder}"] = n
                data.append({"where": r["name"], "name": folder, "n": n})
            tasks += [self.task(r["name"], s + age, argv, runs, counts) for s, argv in r.get("tasks", [])]
        if os.name != "nt":  # Windows gives no command list, so there a growing log means "running"
            training = {t.get("run") for t in tasks if t}
            for r in runs:
                r["active"] = r["name"] in training
        for r in runs if os.name == "nt" else []:
            if r["active"]:
                tasks.append({"where": "本机", "game": r["game"], "title": "训练 " + r["label"], "elapsed": 60 * r["last"][0], "limit": None,
                              "detail": f"解释率 {r['last'][1]:.2f}%"})
        return {"now": time.time(), "tasks": [t for t in tasks if t], "queue": read_json(live / "queue.json", []) if live else [],
                "remotes": remotes, "runs": runs, "data": data, "results": self.results(), "best": self.ranking()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    p.add_argument("--runs", nargs="+", default=[str(here / "runs")])
    p.add_argument("--data", nargs="+", default=[str(here / "data")])
    p.add_argument("--results", nargs="+", default=[str(here / "results")])
    p.add_argument("--live")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    state, page = State(a), Path(__file__).with_name("monitor.html")
    cache, lock = {"time": 0.0, "body": b"{}"}, threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1"):
                return self.send_error(403)
            if self.path == "/":
                body, kind = page.read_bytes(), "text/html; charset=utf-8"
            elif self.path == "/api/state":
                with lock:  # several browser tabs share one snapshot
                    if time.time() - cache["time"] > 3:
                        cache["body"], cache["time"] = json.dumps(state.snapshot(), ensure_ascii=False).encode(), time.time()
                    body, kind = cache["body"], "application/json; charset=utf-8"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"open http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
