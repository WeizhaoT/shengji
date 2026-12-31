"""Live training dashboard in the browser (standard library + numpy).

  python -m training.monitor --runs training/runs --data training/data --results training/results
  then open http://localhost:8765

It finds new work by itself: running `training.*` commands (macOS/Linux), every */log.jsonl below --runs,
every folder of .npz shards below --data and every evaluation .json below --results. On Windows running
commands are not listed; a run counts as active while its log keeps growing.

--live DIR (optional) adds what this computer cannot see by itself:
  labels.json   {"run name": "text to show"}
  queue.json    ["next task", ...]
  running/*.json {"pid", "started" (unix time), "title", "game", "detail", "minutes"}: any other program, shown while it runs
  remote/*.json {"name", "seen" (unix time), "online", "note", "tasks": [[seconds, [argv...]]], "data": {folder: decisions},
                 "progress": {"result.json.progress": [deals finished, deals]}}
In an evaluation .json you may add "a_label" / "b_label" for a version that has changed since, and "ranked": false for a test that
was used to choose settings: the winner of such a choice looks better than it is.
--matrix DIR holds the rows of `training.matrix`: every version against every other one. As soon as each pair has 20 deals, the history uses
these direct matches instead of adding up steps.
versions.json (next to this program, in git) is the history shown at the top: the versions of each game's AI, oldest first, and the
matches between them. Add an entry and its matches when a version is finished, and move "now" when the game's default changes.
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

from . import matrix

ACTIVE_S = 240      # a log that grew within this time belongs to a running training
HERE = Path(__file__).resolve().parent
CHART_RUNS = 6      # newest runs drawn per game; older ones stay in the table


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def solve(edges: List[tuple], anchor: str) -> tuple:
    """Least squares over matches (a, b, standard error).

    Returns the names linked to the anchor, the covariance of their strengths above it, and the matrix that turns the margins of the
    matches into those strengths.
    """
    linked, grown = {anchor}, True
    while grown:
        new = {n for a, b, _ in edges for n in (a, b) if a in linked or b in linked}
        grown, linked = not new <= linked, linked | new
    names = sorted(linked - {anchor})
    A, weight = np.zeros((len(edges), len(names))), np.zeros(len(edges))
    for k, (a, b, se) in enumerate(edges):
        if a in linked:
            weight[k] = 1 / se ** 2
            for n, sign in ((a, 1), (b, -1)):
                if n != anchor:
                    A[k, names.index(n)] = sign
    cov = np.linalg.pinv(A.T * weight @ A)
    return names, cov, cov @ A.T * weight


def rank(matches: Dict[tuple, dict], anchor: str) -> dict:
    """matches: (a, b) -> {"deals": {deal: margin of a}, "points": [(margin, deals)], "ms": {name: ms}}."""
    edges = [(a, b, m, np.array(list(m["deals"].values()))) for (a, b), m in matches.items() if len(m["deals"]) >= 40]
    names, cov, turn = solve([(a, b, max(float(x.std(ddof=1)) / len(x) ** 0.5, 1e-9)) for a, b, _, x in edges], anchor)
    if not names:
        return {"anchor": anchor, "rows": []}
    margin = turn @ [x.mean() for *_, x in edges]
    card_points = turn @ [sum(p * n for p, n in m["points"]) / sum(n for _, n in m["points"]) for _, _, m, _ in edges]
    rows = []
    for i, n in enumerate(names):
        mine = [(a, b, m) for a, b, m, _ in edges if n in (a, b)]
        rows.append({"name": n, "margin": float(margin[i]), "se": float(cov[i, i] ** 0.5), "points": float(card_points[i]),
                     "deals": sum(len(m["deals"]) for *_, m in mine), "direct": any(anchor in (a, b) for a, b, _ in mine), "ms": mine[-1][2]["ms"][n]})
    rows.sort(key=lambda r: (-round(r["margin"], 3), -r["points"]))
    return {"anchor": anchor, "rows": rows}


def version_path(game: dict, table: Optional[dict] = None) -> dict:
    """versions.json for one game, with what its matches say: how far each version is above the first one and above the one it grew from.

    With a table of `training.matrix` that has every step: the direct matches; a total without "deals" was never played (new versions skip
    the oldest ones) and follows from the whole table. Otherwise all matches count and the steps add up ("estimated"), which real margins
    need not do; a step between versions that never met has "met" 0.
    """
    versions, matches = game["versions"], game["matches"]
    cells = {(c["a"], c["b"]): c for c in (table or {"cells": []})["cells"] if c["deals"] >= 20}
    if all((v["name"], v["after"]) in cells for v in versions[1:]):
        rows, first = [dict(versions[0], total={"margin": 0.0, "se": 0.0})], versions[0]["name"]
        names, cov, turn = solve([(a, b, c["se"]) for (a, b), c in cells.items()], first)
        strength = turn @ [c["margin"] for c in cells.values()]
        for v in versions[1:]:
            i, step = names.index(v["name"]), cells[v["name"], v["after"]]
            rows.append(v | {"total": cells.get((v["name"], first)) or {"margin": float(strength[i]), "se": float(cov[i, i]) ** 0.5},
                             "step": step | {"met": step["deals"]}})
        return {"unit": game["unit"], "versions": rows, "matches": matches, "matrix": table, "estimated": False}
    names, cov, turn = solve([(m["a"], m["b"], m["se"]) for m in matches], versions[0]["name"])
    strength = turn @ [m["margin"] for m in matches]

    def above(name: str, other: str) -> dict:
        x = np.array([(n == name) - (n == other) for n in names], float)
        return {"margin": float(x @ strength), "se": float(x @ cov @ x) ** 0.5}

    rows = [v | {"total": above(v["name"], versions[0]["name"])} for v in versions]
    for v in rows:
        if "after" in v:
            v["step"] = above(v["name"], v["after"]) | {"met": sum(m["deals"] for m in matches if {m["a"], m["b"]} == {v["name"], v["after"]})}
    return {"unit": game["unit"], "versions": rows, "matches": matches, "matrix": table, "estimated": True}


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


def noted_jobs(folder: Path) -> List[dict]:
    """Other programs of this computer, each announced by a file {"pid", "started", "title", "game", "detail", "minutes"}."""
    jobs = []
    for f in sorted(folder.glob("*.json")):
        j = read_json(f, None)
        try:
            os.kill(j["pid"], 0)
        except (OSError, KeyError, TypeError):
            continue  # it has ended
        jobs.append({"where": "本机", "game": j.get("game"), "title": j["title"], "detail": j.get("detail", ""),
                     "elapsed": time.time() - j["started"], "limit": 60 * j["minutes"] if j.get("minutes") else None})
    return jobs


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
        self.a, self.counts, self.slots, self.labels = a, {}, {"dh": {}, "sj": {}}, {}
        self.versions = read_json(HERE / "versions.json", {})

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

    def side(self, r: dict, side: str) -> str:
        """The name of an AI in a result: "a_label" / "b_label" in the file (for a version that has changed since), its name in
        versions.json, or its spec. The time per play is left out if both sides have the same."""
        spec = r[side]
        if spec.startswith("@"):
            alias, _, options = spec[1:].partition("?")
            base = read_json(HERE / "agents.json", {}).get(alias, spec)
            spec = base + ("&" if "?" in base else "?") * bool(options) + options
        if self.sec(r):
            spec = re.sub(r"[?&]sec=[^&]*$", "", re.sub(r"(?<=[?&])sec=[^&]*&", "", spec))
        known = {s: v["name"] for v in self.versions.get(r.get("game"), {}).get("versions", []) for s in v["specs"]}
        for v in self.versions.get(r.get("game"), {}).get("versions", []):
            known |= v.get("traditional", {})  # the same version without the large network
        head, option = (re.match(r"(.*?)(?:[?&]((?:sec|worlds)=[\d.]+))?$", spec)).groups()
        name = known.get(spec) or known.get(head)
        if name and spec not in known:
            key, _, value = option.partition("=")
            name += f"（每步最多 {int(value):,} 副）" if key == "worlds" else f"（每步 {value} 秒）"
        return r.get(side + "_label") or name or self.label(short(spec))

    @staticmethod
    def sec(r: dict) -> Optional[float]:
        """The time per play that a test gave to both sides."""
        a, b = (re.search(r"[?&]sec=([\d.]+)", r[side]) for side in "ab")
        return float(a[1]) if a and b and float(a[1]) == float(b[1]) else None

    def results(self) -> List[dict]:
        rows, self.matches = [], {"dh": {}, "sj": {}}
        for root in self.a.results:
            for f in Path(root).glob("*.json"):
                r = read_json(f, {})
                if "margin" in r:
                    a, b = self.side(r, "a"), self.side(r, "b")
                    if a != b and r.get("ranked", True) and "auto" not in (r["a"], r["b"]):  # `auto` is too weak to compare the best with
                        m = self.matches[r["game"]].setdefault((a, b), {"deals": {}, "points": [], "ms": {}})
                        m["deals"].update({(self.sec(r), d["seed"]): float(np.mean(d["margins"])) for d in r.get("per_deal", [])})  # a repeated deal counts once
                        m["points"].append((r.get("points_margin") or 0.0, r["deals"]))
                        m["ms"] = {a: r["ms_a"]["mean"], b: r["ms_b"]["mean"]}
                    rows.append({k: r.get(k) for k in ("game", "deals", "margin", "se", "set", "illegal_a", "points_margin", "points_se")}
                                | {"a": a, "b": b, "sec": self.sec(r), "ms": r["ms_a"]["mean"], "time": f.stat().st_mtime})
        return sorted(rows, key=lambda r: -r["time"])

    def ranking(self) -> dict:
        """Strength above the game's AI (@dh_classic, @sj_classic), best first; equal levels in sj are ordered by card points.

        AIs that never met the game's AI are compared through common opponents: least squares over all matches, as in ratings.py.
        """
        return {game: rank(self.matches[game], self.side({"game": game, "a": f"@{game}_classic", "b": ""}, "a")) for game in ("dh", "sj")}

    # ---- commands
    def task(self, where: str, elapsed: float, argv: List[str], runs: List[dict], data: Dict[str, int]) -> Optional[dict]:
        text = " ".join(argv)
        opt = {argv[i][2:]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
        kind = next((k for k in ("train", "selfplay", "evaluate", "matrix", "ratings") if f"training.{k}" in argv), None)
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
            total = int(opt.get("deals", 400))
            t |= {"title": "测试牌力", "detail": f"{self.side(opt, 'a')} 对 {self.side(opt, 'b')}，{total} 副牌" + (f"，每步 {self.sec(opt):g} 秒" if self.sec(opt) else "")}
            name, done = Path(opt.get("out", "?")).name + ".progress", None  # written by evaluate.py after every deal
            if where != "本机":
                done = (data.get(f"{where}|{name}") or [None])[0]
            for f in [Path(root) / name for root in self.a.results] if where == "本机" else []:
                if f.exists() and f.stat().st_mtime > time.time() - elapsed - 60:
                    done = (read_json(f, None) or [0])[0]
            if done is not None:
                t |= {"done": done, "total": total, "detail": t["detail"] + f"，已打完 {done} 副，还剩 {total - done} 副",
                      "limit": elapsed * total / done if done else None}
        elif kind == "matrix":
            names = [v.partition("=")[0] for v in re.findall(r"--versions ((?:(?!--)\S+ ?)+)", text)[:1] for v in v.split()]
            n = len(names or matrix.newest(t["game"], self.versions.get(t["game"], {}).get("versions", []), int(opt["past"]) if "past" in opt else None))
            total = int(opt.get("deals", 100)) * n * (n - 1) // 2
            t |= {"title": "各版本两两对打", "detail": f"{n} 个版本，{n * (n - 1) // 2} 组，每组 {opt.get('deals', 100)} 副牌" + (f"，每步 {float(opt['sec']):g} 秒" if "sec" in opt else "")}
            name = f"{t['game']}_{opt.get('offset', 0)}.jsonl.progress"
            done = (data.get(f"{where}|{name}") or [None])[0] if where != "本机" else (read_json(Path(opt.get("out", self.a.matrix)) / name, None) or [None])[0]
            if done is not None:
                t |= {"done": done, "total": total, "detail": t["detail"] + f"，已打 {done} 场，还剩 {total - done} 场", "limit": elapsed * total / done if done else None}
        else:
            t |= {"title": "计算等级分"}
        return t

    def table(self, game: str) -> Optional[dict]:
        rows = matrix.read(Path(self.a.matrix), game)
        names = [v["name"] for v in self.versions[game]["versions"]]
        return matrix.table(rows, names + sorted({r["a"] for r in rows} - set(names)))

    def snapshot(self) -> dict:
        live = Path(self.a.live) if self.a.live else None
        self.versions = read_json(HERE / "versions.json", {})
        self.labels = read_json(live / "labels.json", {}) if live else {}
        runs, data = self.runs(), self.data()
        counts, tasks, remotes = {d.pop("path"): d["n"] for d in data}, [], []
        for elapsed, argv in local_commands():
            tasks.append(self.task("本机", elapsed, argv, runs, counts))
        if live and os.name != "nt":  # on Windows os.kill would end the program
            tasks += noted_jobs(live / "running")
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
            counts |= {f"{r['name']}|{f}": n for f, n in r.get("progress", {}).items()}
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
                "remotes": remotes, "runs": runs, "data": data, "results": self.results(), "best": self.ranking(),
                "path": {game: version_path(v, self.table(game)) for game, v in self.versions.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    p.add_argument("--runs", nargs="+", default=[str(here / "runs")])
    p.add_argument("--data", nargs="+", default=[str(here / "data")])
    p.add_argument("--results", nargs="+", default=[str(here / "results")])
    p.add_argument("--matrix", default=str(here / "matrix"))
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
