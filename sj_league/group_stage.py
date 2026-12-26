"""Round-robin group-stage runner for Shengji winning-chain AIs (opposite partners, 2 seatings/deal)."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List

from .arena import evaluate_pair
from .registry import LEAGUE_DIR, list_winning_chain


def run_group_stage(
    participants: List[Dict[str, Any]],
    *,
    deals: int = 40,
    seed_base: int = 1000,
    seconds: float = 0.5,
    iterations: int | None = None,
    t_sig: float = 1.8,
    league_dir: Path = LEAGUE_DIR,
) -> Dict[str, Any]:
    if len(participants) < 2:
        raise ValueError(f"Need at least 2 participants, got {len(participants)}")
    stats = {
        p["id"]: {
            "id": p["id"],
            "name": p["name"],
            "matches": 0,
            "pts": 0,
            "raw_w": 0, "raw_l": 0, "raw_t": 0,
            "sig_w": 0, "sig_l": 0, "sig_t": 0,
            "levels": [],
            "pts_diffs": [],
        }
        for p in participants
    }
    matches = []
    for a, b in combinations(participants, 2):
        res = evaluate_pair(
            a["module_name"], b["module_name"],
            deals=deals, seed_base=seed_base, seconds=seconds, iterations=iterations,
        )
        matches.append({"a_id": a["id"], "b_id": b["id"], **res})
        sa, sb = stats[a["id"]], stats[b["id"]]
        sa["matches"] += 1; sb["matches"] += 1
        lv = res["net_levels_mean"]
        pd = res["net_pts_mean"]
        sa["levels"].append(-lv); sb["levels"].append(lv)
        sa["pts_diffs"].append(-pd); sb["pts_diffs"].append(pd)
        if lv > 0:
            sb["raw_w"] += 1; sb["pts"] += 3; sa["raw_l"] += 1
        elif lv < 0:
            sa["raw_w"] += 1; sa["pts"] += 3; sb["raw_l"] += 1
        else:
            sa["raw_t"] += 1; sb["raw_t"] += 1; sa["pts"] += 1; sb["pts"] += 1
        if lv > 0 and res["net_levels_t"] >= t_sig:
            sb["sig_w"] += 1; sa["sig_l"] += 1
        elif lv < 0 and res["net_levels_t"] <= -t_sig:
            sa["sig_w"] += 1; sb["sig_l"] += 1
        else:
            sa["sig_t"] += 1; sb["sig_t"] += 1

    standings = []
    for s in stats.values():
        standings.append({
            "id": s["id"],
            "name": s["name"],
            "matches": s["matches"],
            "pts": s["pts"],
            "raw_wlt": f"{s['raw_w']}/{s['raw_l']}/{s['raw_t']}",
            "sig_wlt": f"{s['sig_w']}/{s['sig_l']}/{s['sig_t']}",
            "avg_net_levels": round(statistics.mean(s["levels"]), 4),
            "avg_net_pts": round(statistics.mean(s["pts_diffs"]), 2),
        })
    standings.sort(key=lambda r: (r["pts"], r["avg_net_levels"], r["avg_net_pts"]), reverse=True)
    for i, row in enumerate(standings, 1):
        row["rank"] = i

    ts = time.strftime("%Y%m%d_%H%M%S")
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "deals_per_pair": deals,
        "hands_per_pair": deals * 2,
        "seatings_per_deal": 2,
        "seating_rule": "opposite_partners_(0,2)_vs_(1,3)",
        "seed_base": seed_base,
        "seconds": None if iterations is not None else seconds,
        "iterations": iterations,
        "standings": standings,
        "matches": matches,
    }
    tdir = league_dir / "tournaments"
    tdir.mkdir(parents=True, exist_ok=True)
    jpath = tdir / f"{ts}_sj_group_stage.json"
    mpath = tdir / f"{ts}_sj_group_stage.md"
    jpath.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# 升级 AI 小组赛报告 ({ts})",
        "",
        f"- 规则：同算法坐对家（`(0,2)` vs `(1,3)`），同一副牌仅 2 种坐法；每组 `{deals}` 副（`{deals*2}` 局），"
        f"`{'iters=' + str(iterations) if iterations is not None else 'sec=' + str(seconds)}`。",
        "",
        "| 排名 | AI ID | 场次 | 积分 | 胜/负/平 | 显著胜/负/平 | 场均净升级 | 场均净分 |",
        "| ---: | --- | ---: | ---: | :---: | :---: | ---: | ---: |",
    ]
    for r in standings:
        lines.append(
            f"| {r['rank']} | `{r['id']}` | {r['matches']} | **{r['pts']}** | {r['raw_wlt']} | "
            f"{r['sig_wlt']} | {r['avg_net_levels']:+.3f} | {r['avg_net_pts']:+.2f} |"
        )
    lines.extend(["", "## 两两交锋（B - A）", "", "| A | B | 净升级/局 | `t` | 净分/局 | 对局胜/负/平 |", "| --- | --- | ---: | ---: | ---: | :---: |"])
    for m in matches:
        lines.append(
            f"| `{m['a_id']}` | `{m['b_id']}` | {m['net_levels_mean']:+.3f} [{m['boot95_lo']:+.3f}, {m['boot95_hi']:+.3f}] | "
            f"{m['net_levels_t']:+.2f} | {m['net_pts_mean']:+.2f} | {m['pair_wins']}/{m['pair_losses']}/{m['pair_ties']} |"
        )
    mpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report:\n  {jpath}\n  {mpath}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Shengji winning-chain group stage (opposite partners, 2 seatings/deal)")
    ap.add_argument("--deals", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=1000)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--seconds", type=float, default=0.5)
    g.add_argument("--iterations", type=int)
    ap.add_argument("--t-sig", type=float, default=1.8)
    args = ap.parse_args(argv)
    chain = list_winning_chain()
    if len(chain) < 2:
        print(f"当前升级胜利链仅 {len(chain)} 个 AI，至少需要 2 个才能开打小组赛。")
        return 0
    run_group_stage(chain, deals=args.deals, seed_base=args.seed_base, seconds=args.seconds, iterations=args.iterations, t_sig=args.t_sig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
