"""Immutable winning-chain archive for DoubleHearts AI evolution & group-stage tournaments.

Directory layout under ``web/ai_league/``:
  - ``lineage.json``: ordered winning chain from Generation 0 to ``active_champion_id``.
  - ``evo_history.jsonl``: append-only log of every head-to-head iteration (promoted & rejected).
  - ``champions/<id>/``: frozen snapshot of every AI that ever entered the winning chain:
      * ``kind == "dh_params"``: ``params.json`` (+ optional ``module_snapshot.py``) + ``manifest.json``.
      * ``kind == "module"``: ``agent.py`` (+ optional weights file) + ``manifest.json``.
  - ``baselines/``: historical pre-league reference snapshots (kept separate from the winning chain).
  - ``tournaments/``: saved round-robin group-stage JSON & Markdown reports.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dh_sim import DHParams

LEAGUE_DIR = Path(__file__).resolve().parent
LINEAGE_PATH = LEAGUE_DIR / "lineage.json"
HISTORY_PATH = LEAGUE_DIR / "evo_history.jsonl"
CHAMPIONS_DIR = LEAGUE_DIR / "champions"
BASELINES_DIR = LEAGUE_DIR / "baselines"
TOURNAMENTS_DIR = LEAGUE_DIR / "tournaments"
SCHEMA_VERSION = 1


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return s[:48] or "ai"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def load_lineage(league_dir: Path = LEAGUE_DIR) -> Dict[str, Any]:
    lpath = league_dir / "lineage.json"
    if not lpath.exists():
        return {
            "schema_version": SCHEMA_VERSION,
            "updated_at": _now_iso(),
            "active_champion_id": None,
            "chain": [],
        }
    with lpath.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def get_active_champion(league_dir: Path = LEAGUE_DIR) -> Dict[str, Any]:
    lineage = load_lineage(league_dir)
    chain = lineage.get("chain", [])
    if not chain:
        raise RuntimeError(f"Winning chain is empty in {league_dir / 'lineage.json'}")
    active_id = lineage.get("active_champion_id")
    for entry in chain:
        if entry["id"] == active_id:
            return entry
    return chain[-1]


def list_winning_chain(league_dir: Path = LEAGUE_DIR) -> List[Dict[str, Any]]:
    return list(load_lineage(league_dir).get("chain", []))


def record_attempt(record: Dict[str, Any], league_dir: Path = LEAGUE_DIR) -> None:
    hpath = league_dir / "evo_history.jsonl"
    hpath.parent.mkdir(parents=True, exist_ok=True)
    with hpath.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _next_champion_id(chain: List[Dict[str, Any]], name: str) -> str:
    gen = len(chain)
    return f"dh_{gen:03d}_{_slug(name)}"


def _freeze_params_snapshot(
    dest: Path,
    params: DHParams,
    module_snapshot_src: Optional[Path] = None,
) -> Dict[str, Any]:
    files: Dict[str, str] = {}
    params_path = dest / "params.json"
    _atomic_write_json(params_path, asdict(params))
    files["params.json"] = sha256_file(params_path)
    if module_snapshot_src is not None:
        mod_dst = dest / "module_snapshot.py"
        shutil.copy2(module_snapshot_src, mod_dst)
        files["module_snapshot.py"] = sha256_file(mod_dst)
    return files


def _freeze_module_snapshot(
    dest: Path,
    agent_py_src: Path,
    weights_src: Optional[Path] = None,
) -> Dict[str, Any]:
    files: Dict[str, str] = {}
    agent_dst = dest / "agent.py"
    shutil.copy2(agent_py_src, agent_dst)
    files["agent.py"] = sha256_file(agent_dst)
    if weights_src is not None:
        w_name = f"weights{weights_src.suffix}"
        w_dst = dest / w_name
        shutil.copy2(weights_src, w_dst)
        files[w_name] = sha256_file(w_dst)
    return files


def register_champion(
    name: str,
    kind: str,
    *,
    params: Optional[DHParams] = None,
    module_snapshot_src: Optional[Path] = None,
    agent_py_src: Optional[Path] = None,
    weights_src: Optional[Path] = None,
    eval_vs_parent: Optional[Dict[str, Any]] = None,
    notes: str = "",
    champ_id: Optional[str] = None,
    league_dir: Path = LEAGUE_DIR,
) -> Dict[str, Any]:
    """Immutably archive a promoted AI and append it to the winning chain."""
    if kind not in ("dh_params", "module"):
        raise ValueError(f"Unsupported champion kind: {kind!r}")
    if kind == "dh_params" and params is None:
        raise ValueError("params is required when kind='dh_params'")
    if kind == "module" and agent_py_src is None:
        raise ValueError("agent_py_src is required when kind='module'")

    lineage = load_lineage(league_dir)
    chain: List[Dict[str, Any]] = list(lineage.get("chain", []))
    parent_id = lineage.get("active_champion_id") if chain else None
    gen = len(chain)
    cid = champ_id or _next_champion_id(chain, name)
    if any(e["id"] == cid for e in chain):
        raise FileExistsError(f"Champion ID already exists in winning chain: {cid}")

    dest = league_dir / "champions" / cid
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing snapshot directory: {dest}")
    dest.mkdir(parents=True, exist_ok=False)

    try:
        if kind == "dh_params":
            assert params is not None
            files = _freeze_params_snapshot(dest, params, module_snapshot_src=module_snapshot_src)
        else:
            assert agent_py_src is not None
            files = _freeze_module_snapshot(dest, agent_py_src, weights_src=weights_src)

        promoted_at = _now_iso()
        entry: Dict[str, Any] = {
            "id": cid,
            "generation": gen,
            "name": name,
            "kind": kind,
            "parent_id": parent_id,
            "snapshot_dir": f"champions/{cid}",
            "files": files,
            "promoted_at": promoted_at,
            "eval_vs_parent": eval_vs_parent,
            "notes": notes,
        }
        _atomic_write_json(dest / "manifest.json", entry)
    except Exception:
        if dest.exists():
            shutil.rmtree(dest)
        raise

    chain.append(entry)
    new_lineage = {
        "schema_version": SCHEMA_VERSION,
        "updated_at": promoted_at,
        "active_champion_id": cid,
        "chain": chain,
    }
    _atomic_write_json(league_dir / "lineage.json", new_lineage)
    return entry


def verify_chain(league_dir: Path = LEAGUE_DIR) -> Tuple[bool, List[str]]:
    """Verify unbroken lineage pointers, monotonic generations, and SHA-256 digests."""
    errors: List[str] = []
    lineage = load_lineage(league_dir)
    chain = lineage.get("chain", [])
    if not chain:
        return False, ["lineage.json chain is empty"]

    expected_parent: Optional[str] = None
    seen_ids = set()
    for idx, entry in enumerate(chain):
        cid = entry.get("id")
        if not cid or cid in seen_ids:
            errors.append(f"invalid or duplicate id at index {idx}: {cid!r}")
            continue
        seen_ids.add(cid)
        if entry.get("generation") != idx:
            errors.append(f"{cid}: expected generation {idx}, got {entry.get('generation')}")
        if entry.get("parent_id") != expected_parent:
            errors.append(f"{cid}: expected parent_id {expected_parent!r}, got {entry.get('parent_id')!r}")
        expected_parent = cid

        sdir = league_dir / entry.get("snapshot_dir", "")
        if not sdir.is_dir():
            errors.append(f"{cid}: missing snapshot_dir {sdir}")
            continue
        files = entry.get("files", {})
        if not files:
            errors.append(f"{cid}: manifest lists zero files")
        for rel, digest in files.items():
            fpath = sdir / rel
            if not fpath.is_file():
                errors.append(f"{cid}: missing file {fpath}")
                continue
            actual = sha256_file(fpath)
            if actual != digest:
                errors.append(f"{cid}: sha256 mismatch on {rel} ({actual[:12]} != {digest[:12]})")
        mpath = sdir / "manifest.json"
        if not mpath.is_file():
            errors.append(f"{cid}: missing manifest.json")

    if lineage.get("active_champion_id") != expected_parent:
        errors.append(
            f"active_champion_id {lineage.get('active_champion_id')!r} != tail {expected_parent!r}"
        )
    return len(errors) == 0, errors


def load_dh_params(entry: Dict[str, Any], league_dir: Path = LEAGUE_DIR) -> DHParams:
    if entry.get("kind") != "dh_params":
        raise ValueError(f"Entry {entry.get('id')} has kind={entry.get('kind')!r}, not 'dh_params'")
    ppath = league_dir / entry["snapshot_dir"] / "params.json"
    with ppath.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return DHParams(**data)


def load_module_from_path(py_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_module_path(entry: Dict[str, Any], league_dir: Path = LEAGUE_DIR) -> Optional[Path]:
    sdir = league_dir / entry["snapshot_dir"]
    if entry.get("kind") == "module":
        p = sdir / "agent.py"
        return p if p.is_file() else None
    p = sdir / "module_snapshot.py"
    return p if p.is_file() else None
