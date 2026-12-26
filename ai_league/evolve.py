"""Evolution runner that preserves every AI on the winning chain for group-stage play."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .dh_sim import DHParams, evaluate_detailed
from .registry import (
    LEAGUE_DIR,
    get_active_champion,
    list_winning_chain,
    load_dh_params,
    record_attempt,
    register_champion,
    verify_chain,
)


def run_and_maybe_promote(
    cand_params: DHParams,
    *,
    num_games: int = 1000,
    num_worlds: int = 8,
    seed_base: int = 20000,
    t_threshold: float = 1.8,
    notes: str = "",
    module_snapshot_src: Optional[Path] = None,
    league_dir: Path = LEAGUE_DIR,
) -> Tuple_Dict_Bool:
    champ_entry = get_active_champion(league_dir)
    champ_params = load_dh_params(champ_entry, league_dir)
    res = evaluate_detailed(
        champ_params,
        cand_params,
        num_games=num_games,
        num_worlds=num_worlds,
        seed_base=seed_base,
    )
    promoted = bool(res["diff"] > 0 and res["t_stat"] >= t_threshold)
    hist_rec: Dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "champ_id": champ_entry["id"],
        "champ": champ_entry["name"],
        "cand": cand_params.name,
        "num_games": num_games,
        "num_worlds": num_worlds,
        "seed_base": seed_base,
        "champ_avg": res["p1_avg"],
        "cand_avg": res["p2_avg"],
        "diff": res["diff"],
        "se": res["se"],
        "t_stat": res["t_stat"],
        "wins_cand": res["wins_p2"],
        "wins_champ": res["wins_p1"],
        "ties": res["ties"],
        "promoted": promoted,
    }

    new_entry: Optional[Dict[str, Any]] = None
    if promoted:
        new_entry = register_champion(
            cand_params.name,
            "dh_params",
            params=cand_params,
            module_snapshot_src=module_snapshot_src,
            eval_vs_parent=res,
            notes=notes,
            league_dir=league_dir,
        )
        hist_rec["new_champion_id"] = new_entry["id"]
        print(
            f"  => PROMOTED {new_entry['id']} (gen {new_entry['generation']}, parent={champ_entry['id']}); "
            f"all predecessors preserved.",
            flush=True,
        )
    else:
        print(
            f"  => KEEP {champ_entry['id']} (diff={res['diff']:+.2f}, t={res['t_stat']:+.2f} < {t_threshold})",
            flush=True,
        )
    record_attempt(hist_rec, league_dir=league_dir)
    return new_entry if promoted else champ_entry, promoted, res


def promote_module_after_eval(
    name: str,
    agent_py: Path,
    *,
    weights_path: Optional[Path] = None,
    eval_summary: Optional[Dict[str, Any]] = None,
    notes: str = "",
    league_dir: Path = LEAGUE_DIR,
) -> Dict[str, Any]:
    """Archive a verified module-based AI (e.g., DMC/RL/hybrid) onto the winning chain."""
    parent = get_active_champion(league_dir)
    entry = register_champion(
        name,
        "module",
        agent_py_src=agent_py,
        weights_src=weights_path,
        eval_vs_parent=eval_summary,
        notes=notes,
        league_dir=league_dir,
    )
    record_attempt(
        {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "champ_id": parent["id"],
            "champ": parent["name"],
            "cand": name,
            "new_champion_id": entry["id"],
            "kind": "module",
            "eval_vs_parent": eval_summary,
            "promoted": True,
        },
        league_dir=league_dir,
    )
    print(f"  => PROMOTED module {entry['id']} (gen {entry['generation']}, parent={parent['id']})", flush=True)
    return entry


def _print_chain(league_dir: Path) -> None:
    chain = list_winning_chain(league_dir)
    ok, errs = verify_chain(league_dir)
    print(f"Winning Chain ({len(chain)} AI(s)) | integrity={'OK' if ok else 'BROKEN'}")
    for e in chain:
        ev = e.get("eval_vs_parent")
        ev_str = "root"
        if ev:
            ev_str = f"diff={ev.get('diff', 0):+.2f} t={ev.get('t_stat', 0):+.2f} n={ev.get('num_games', '?')}"
        print(
            f"  Gen {e['generation']:02d} | {e['id']:28s} | kind={e['kind']:9s} | "
            f"parent={str(e['parent_id']):22s} | {ev_str} | {e.get('promoted_at', '')}"
        )
    if not ok:
        for err in errs:
            print(f"  ERROR: {err}", file=sys.stderr)


Tuple_Dict_Bool = Any


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DoubleHearts AI winning-chain evolution & archive CLI")
    ap.add_argument("--league-dir", type=Path, default=LEAGUE_DIR)
    ap.add_argument("--list", action="store_true", help="List all AIs on the winning chain")
    ap.add_argument("--verify", action="store_true", help="Verify SHA-256 hashes & lineage links")
    ap.add_argument("--candidate-json", type=Path, help="DHParams JSON to evaluate vs current champion")
    ap.add_argument("--module-snapshot", type=Path, help="Optional .py snapshot to freeze alongside params")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=20000)
    ap.add_argument("--t-threshold", type=float, default=1.8)
    ap.add_argument("--notes", type=str, default="")
    ap.add_argument("--register-module", type=Path, help="Promote an external module AI onto the chain")
    ap.add_argument("--name", type=str, help="Display name when using --register-module")
    ap.add_argument("--weights", type=Path, help="Optional weights file for --register-module")
    ap.add_argument("--eval-json", type=Path, help="Optional eval_vs_parent JSON for --register-module")
    args = ap.parse_args(argv)

    if args.list:
        _print_chain(args.league_dir)
        return 0
    if args.verify:
        ok, errs = verify_chain(args.league_dir)
        if ok:
            print(f"VERIFY_OK: {len(list_winning_chain(args.league_dir))} champion(s) intact.")
            return 0
        for err in errs:
            print(f"VERIFY_ERR: {err}", file=sys.stderr)
        return 1
    if args.register_module:
        if not args.name:
            ap.error("--name is required with --register-module")
        ev = json.loads(args.eval_json.read_text(encoding="utf-8")) if args.eval_json else None
        promote_module_after_eval(
            args.name,
            args.register_module,
            weights_path=args.weights,
            eval_summary=ev,
            notes=args.notes,
            league_dir=args.league_dir,
        )
        return 0
    if args.candidate_json:
        cand = DHParams(**json.loads(args.candidate_json.read_text(encoding="utf-8")))
        run_and_maybe_promote(
            cand,
            num_games=args.games,
            num_worlds=args.worlds,
            seed_base=args.seed_base,
            t_threshold=args.t_threshold,
            notes=args.notes,
            module_snapshot_src=args.module_snapshot,
            league_dir=args.league_dir,
        )
        return 0

    _print_chain(args.league_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
