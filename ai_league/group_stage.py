"""Round-robin group-stage (小组赛) runner for all AIs on the winning chain."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dh_sim import SEATINGS, evaluate_detailed
from .registry import (
    LEAGUE_DIR,
    get_module_path,
    list_winning_chain,
    load_dh_params,
    load_module_from_path,
)

WEB_DIR = Path(__file__).resolve().parent.parent


def _play_one_module_game(args: Tuple[int, int, str, str, int]) -> Tuple[int, int, List[int], List[int]]:
    seed, seating_idx, p1_path, p2_path, num_worlds = args
    if str(WEB_DIR) not in sys.path:
        sys.path.insert(0, str(WEB_DIR))
    import game_engine as ge

    m1 = load_module_from_path(Path(p1_path), f"league_m1_{abs(hash(p1_path))}")
    m2 = load_module_from_path(Path(p2_path), f"league_m2_{abs(hash(p2_path))}")

    p2_seats = set(SEATINGS[seating_idx])
    mods = [m2 if i in p2_seats else m1 for i in range(4)]

    cfg = ge.GameConfig(num_decks=2, deal_card_delay=0.0)
    room = ge.DoubleHeartsRoom(cfg, random.Random(seed))
    for i in range(4):
        room.sit_down(i, f"p{i}", f"t{i}", f"A{i}", i)
    for i in range(4):
        room.set_ready(i)
    if room.phase == ge.GamePhase.TRADING:
        for i in range(4):
            ok, err, _ = room.submit_trade(i, mods[i].ai_dh_trade(room, i))
            if not ok:
                raise RuntimeError(f"trade failed seat={i}: {err}")
    for i in range(4):
        ok, err, _, _ = room.submit_exposure(i, mods[i].ai_dh_expose(room, i))
        if not ok:
            raise RuntimeError(f"expose failed seat={i}: {err}")
    if room.phase == ge.GamePhase.OPENING_PAUSE:
        room.begin_playing()
    while room.phase in (ge.GamePhase.PLAYING, ge.GamePhase.ROUND_END):
        if room.phase == ge.GamePhase.ROUND_END:
            room.resolve_trick()
            continue
        s = room.current_turn
        try:
            ids = mods[s].ai_dh_play(room, s, num_worlds=num_worlds)
        except TypeError:
            ids = mods[s].ai_dh_play(room, s)
        ok, err, _ = room.submit_play(s, ids)
        if not ok:
            raise RuntimeError(f"play failed seat={s}: {err}")
    scores = room.finish_frame()["frameScores"]
    s1 = [scores[i] for i in range(4) if i not in p2_seats]
    s2 = [scores[i] for i in range(4) if i in p2_seats]
    return seed, seating_idx, s1, s2


def evaluate_module_pair(
    a_id: str,
    b_id: str,
    a_path: Path,
    b_path: Path,
    num_games: int,
    num_worlds: int,
    seed_base: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    workers = min(10, os.cpu_count() or 4)
    tasks = [(seed_base + g, g % 6, str(a_path), str(b_path), num_worlds) for g in range(num_games)]
    s1_all: List[int] = []
    s2_all: List[int] = []
    wins_b = wins_a = ties = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _, _, s1, s2 in ex.map(_play_one_module_game, tasks, chunksize=1):
            s1_all.extend(s1)
            s2_all.extend(s2)
            a1 = (s1[0] + s1[1]) * 0.5
            a2 = (s2[0] + s2[1]) * 0.5
            if a2 > a1:
                wins_b += 1
            elif a1 > a2:
                wins_a += 1
            else:
                ties += 1
    m1 = statistics.mean(s1_all)
    m2 = statistics.mean(s2_all)
    diffs = [(s2_all[2 * i] + s2_all[2 * i + 1] - s1_all[2 * i] - s1_all[2 * i + 1]) * 0.5 for i in range(num_games)]
    md = statistics.mean(diffs)
    se = statistics.pstdev(diffs) / math.sqrt(num_games)
    t_stat = md / se if se > 1e-9 else 0.0
    dt = time.perf_counter() - t0
    print(f"[mod {b_id} vs {a_id}] {num_games} games (w={num_worlds}) in {dt:.1f}s | diff={md:+.2f} ± {1.96*se:.2f} (t={t_stat:+.2f})")
    return {
        "num_games": num_games,
        "num_worlds": num_worlds,
        "seed_base": seed_base,
        "seatings": len(SEATINGS),
        "p1_name": a_id,
        "p2_name": b_id,
        "p1_avg": round(m1, 2),
        "p2_avg": round(m2, 2),
        "diff": round(md, 2),
        "se": round(se, 2),
        "ci95": round(1.96 * se, 2),
        "t_stat": round(t_stat, 2),
        "wins_p2": wins_b,
        "wins_p1": wins_a,
        "ties": ties,
        "win_rate_p2": round(wins_b / max(1, num_games), 4),
        "elapsed_s": round(dt, 2),
        "engine": "module",
    }


def _load_participants(
    league_dir: Path,
    ids: Optional[List[str]],
    extra_params: List[Path],
    include_baselines: bool,
) -> List[Dict[str, Any]]:
    chain = list_winning_chain(league_dir)
    if ids:
        want = set(ids)
        parts = [dict(e, _source="winning_chain") for e in chain if e["id"] in want]
    else:
        parts = [dict(e, _source="winning_chain") for e in chain]

    for pj in extra_params:
        data = json.loads(pj.read_text(encoding="utf-8"))
        name = data.get("name", pj.stem)
        parts.append(
            {
                "id": f"extra_{name}",
                "name": name,
                "kind": "dh_params",
                "_params_json": str(pj.resolve()),
                "_source": "extra",
            }
        )

    if include_baselines:
        bdir = league_dir / "baselines"
        if bdir.is_dir():
            for py in sorted(bdir.glob("*.py")):
                parts.append(
                    {
                        "id": f"base_{py.stem}",
                        "name": py.stem,
                        "kind": "module",
                        "_module_path": str(py.resolve()),
                        "_source": "baseline",
                    }
                )
    return parts


def _run_pair(
    a: Dict[str, Any],
    b: Dict[str, Any],
    games: int,
    worlds: int,
    seed_base: int,
    league_dir: Path,
) -> Dict[str, Any]:
    if a["kind"] == "dh_params" and b["kind"] == "dh_params":
        from .dh_sim import DHParams

        pa = DHParams(**json.loads(Path(a["_params_json"]).read_text(encoding="utf-8"))) if "_params_json" in a else load_dh_params(a, league_dir)
        pb = DHParams(**json.loads(Path(b["_params_json"]).read_text(encoding="utf-8"))) if "_params_json" in b else load_dh_params(b, league_dir)
        res = evaluate_detailed(pa, pb, num_games=games, num_worlds=worlds, seed_base=seed_base)
        res["engine"] = "dh_sim"
        return res

    ma = Path(a["_module_path"]) if "_module_path" in a else get_module_path(a, league_dir)
    mb = Path(b["_module_path"]) if "_module_path" in b else get_module_path(b, league_dir)
    if ma is None or mb is None:
        raise RuntimeError(
            f"Mixed/module match ({a['id']} vs {b['id']}) requires module_snapshot.py on dh_params entries."
        )
    return evaluate_module_pair(a["id"], b["id"], ma, mb, games, worlds, seed_base)


def run_group_stage(
    participants: List[Dict[str, Any]],
    *,
    games: int = 1000,
    worlds: int = 8,
    seed_base: int = 40000,
    t_sig: float = 1.8,
    league_dir: Path = LEAGUE_DIR,
) -> Dict[str, Any]:
    if len(participants) < 2:
        raise ValueError(f"Need at least 2 participants for a group stage, got {len(participants)}")

    pair_results: List[Dict[str, Any]] = []
    stats: Dict[str, Dict[str, Any]] = {
        p["id"]: {
            "id": p["id"],
            "name": p["name"],
            "source": p.get("_source", "winning_chain"),
            "matches": 0,
            "raw_w": 0,
            "raw_l": 0,
            "raw_t": 0,
            "sig_w": 0,
            "sig_l": 0,
            "sig_t": 0,
            "pts": 0,
            "diffs": [],
            "avgs": [],
        }
        for p in participants
    }

    for a, b in combinations(participants, 2):
        res = _run_pair(a, b, games, worlds, seed_base, league_dir)
        rec = {"a_id": a["id"], "b_id": b["id"], **res}
        pair_results.append(rec)

        sa, sb = stats[a["id"]], stats[b["id"]]
        sa["matches"] += 1
        sb["matches"] += 1
        sa["diffs"].append(-res["diff"])
        sb["diffs"].append(res["diff"])
        sa["avgs"].append(res["p1_avg"])
        sb["avgs"].append(res["p2_avg"])

        if res["diff"] > 0:
            sb["raw_w"] += 1; sb["pts"] += 3; sa["raw_l"] += 1
        elif res["diff"] < 0:
            sa["raw_w"] += 1; sa["pts"] += 3; sb["raw_l"] += 1
        else:
            sa["raw_t"] += 1; sb["raw_t"] += 1; sa["pts"] += 1; sb["pts"] += 1

        if res["diff"] > 0 and res["t_stat"] >= t_sig:
            sb["sig_w"] += 1; sa["sig_l"] += 1
        elif res["diff"] < 0 and res["t_stat"] <= -t_sig:
            sa["sig_w"] += 1; sb["sig_l"] += 1
        else:
            sa["sig_t"] += 1; sb["sig_t"] += 1

    standings = []
    for s in stats.values():
        standings.append(
            {
                "id": s["id"],
                "name": s["name"],
                "source": s["source"],
                "matches": s["matches"],
                "pts": s["pts"],
                "raw_wlt": f"{s['raw_w']}/{s['raw_l']}/{s['raw_t']}",
                "sig_wlt": f"{s['sig_w']}/{s['sig_l']}/{s['sig_t']}",
                "avg_diff": round(statistics.mean(s["diffs"]), 2),
                "avg_score": round(statistics.mean(s["avgs"]), 2),
            }
        )
    standings.sort(key=lambda r: (r["pts"], r["avg_diff"], r["avg_score"]), reverse=True)
    for rank, row in enumerate(standings, 1):
        row["rank"] = rank

    ts = time.strftime("%Y%m%d_%H%M%S")
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "games_per_pair": games,
        "worlds": worlds,
        "seed_base": seed_base,
        "t_sig": t_sig,
        "participants": [p["id"] for p in participants],
        "standings": standings,
        "matches": pair_results,
    }
    tdir = league_dir / "tournaments"
    tdir.mkdir(parents=True, exist_ok=True)
    jpath = tdir / f"{ts}_group_stage.json"
    mpath = tdir / f"{ts}_group_stage.md"
    jpath.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# 拱猪 AI 小组赛报告 ({ts})",
        "",
        f"- 每组对局：`{games}` 局（6 种坐姿，`num_worlds={worlds}`，`seed_base={seed_base}`，显著阈值 `|t| >= {t_sig}`）",
        "",
        "## 积分榜",
        "",
        "| 排名 | AI ID | 来源 | 场次 | 积分 | 胜/负/平 | 显著胜/负/平 | 场均净胜 | 场均得分 |",
        "| ---: | --- | --- | ---: | ---: | :---: | :---: | ---: | ---: |",
    ]
    for r in standings:
        lines.append(
            f"| {r['rank']} | `{r['id']}` | {r['source']} | {r['matches']} | **{r['pts']}** | "
            f"{r['raw_wlt']} | {r['sig_wlt']} | {r['avg_diff']:+.2f} | {r['avg_score']:.2f} |"
        )
    lines.extend(["", "## 两两交锋（B - A）", "", "| A | B | 引擎 | `B - A` | `t` | B 胜/负/平 |", "| --- | --- | --- | ---: | ---: | :---: |"])
    for m in pair_results:
        lines.append(
            f"| `{m['a_id']}` | `{m['b_id']}` | {m.get('engine', '')} | "
            f"{m['diff']:+.2f} ± {m['ci95']:.2f} | {m['t_stat']:+.2f} | "
            f"{m['wins_p2']}/{m['wins_p1']}/{m['ties']} |"
        )
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report:\n  {jpath}\n  {mpath}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run round-robin group stage across DoubleHearts winning-chain AIs")
    ap.add_argument("--league-dir", type=Path, default=LEAGUE_DIR)
    ap.add_argument("--ids", nargs="*", help="Optional subset of winning-chain IDs")
    ap.add_argument("--include-baselines", action="store_true", help="Include historical reference bots in baselines/")
    ap.add_argument("--extra-params", nargs="*", type=Path, default=[], help="Extra DHParams JSON files")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=40000)
    ap.add_argument("--t-sig", type=float, default=1.8)
    args = ap.parse_args(argv)

    parts = _load_participants(args.league_dir, args.ids, args.extra_params, args.include_baselines)
    if len(parts) < 2:
        print(
            f"当前胜利链仅保留 {len(parts)} 个 AI（{[p['id'] for p in parts]}），至少需要 2 个才能开打小组赛。\n"
            f"提示：可等待后续迭代晋级新冠军，或加 --include-baselines 与历史参考 AI 进行表演小组赛。"
        )
        return 0
    run_group_stage(
        parts,
        games=args.games,
        worlds=args.worlds,
        seed_base=args.seed_base,
        t_sig=args.t_sig,
        league_dir=args.league_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
