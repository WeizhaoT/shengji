"""Immutable winning-chain archive for Shengji AI evolution & group-stage tournaments.

Directory layout under ``web/sj_league/``:
  - ``lineage.json``: ordered winning chain from Generation 0 to ``active_champion_id``.
  - ``evo_history.jsonl``: append-only log of paired opposite-partner matches (2 seatings/deal).
  - ``champions/<id>/``: frozen snapshot of every AI that enters the winning chain:
      * ``agent.py`` (or package dir copied under ``pkg/``) + ``manifest.json`` with SHA-256 digests.
  - ``tournaments/``: saved round-robin group-stage JSON & Markdown reports.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LEAGUE_DIR = Path(__file__).resolve().parent
SCHEMA_VERSION = 1


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return s[:48] or "sj"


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


def list_winning_chain(league_dir: Path = LEAGUE_DIR) -> List[Dict[str, Any]]:
    return list(load_lineage(league_dir).get("chain", []))


def get_active_champion(league_dir: Path = LEAGUE_DIR) -> Dict[str, Any]:
    lineage = load_lineage(league_dir)
    chain = lineage.get("chain", [])
    if not chain:
        raise RuntimeError(f"Shengji winning chain is empty in {league_dir / 'lineage.json'}")
    aid = lineage.get("active_champion_id")
    for e in chain:
        if e["id"] == aid:
            return e
    return chain[-1]


def record_attempt(record: Dict[str, Any], league_dir: Path = LEAGUE_DIR) -> None:
    hpath = league_dir / "evo_history.jsonl"
    hpath.parent.mkdir(parents=True, exist_ok=True)
    with hpath.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def register_champion(
    name: str,
    source_path: Path,
    *,
    module_name: str,
    eval_vs_parent: Optional[Dict[str, Any]] = None,
    notes: str = "",
    champ_id: Optional[str] = None,
    league_dir: Path = LEAGUE_DIR,
) -> Dict[str, Any]:
    """Immutably archive a Shengji AI file or package onto the winning chain."""
    lineage = load_lineage(league_dir)
    chain: List[Dict[str, Any]] = list(lineage.get("chain", []))
    parent_id = lineage.get("active_champion_id") if chain else None
    gen = len(chain)
    cid = champ_id or f"sj_{gen:03d}_{_slug(name)}"
    if any(e["id"] == cid for e in chain):
        raise FileExistsError(f"Champion ID already exists: {cid}")
    dest = league_dir / "champions" / cid
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite snapshot dir: {dest}")
    dest.mkdir(parents=True, exist_ok=False)

    files: Dict[str, str] = {}
    try:
        if source_path.is_dir():
            pkg_dst = dest / source_path.name
            shutil.copytree(
                source_path,
                pkg_dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            for f in sorted(pkg_dst.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(dest).as_posix()
                    files[rel] = sha256_file(f)
            kind = "package"
        else:
            dst = dest / source_path.name
            shutil.copy2(source_path, dst)
            files[source_path.name] = sha256_file(dst)
            kind = "module"

        promoted_at = _now_iso()
        entry: Dict[str, Any] = {
            "id": cid,
            "generation": gen,
            "name": name,
            "kind": kind,
            "module_name": module_name,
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
    _atomic_write_json(
        league_dir / "lineage.json",
        {
            "schema_version": SCHEMA_VERSION,
            "updated_at": promoted_at,
            "active_champion_id": cid,
            "chain": chain,
        },
    )
    return entry


def verify_chain(league_dir: Path = LEAGUE_DIR) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    lineage = load_lineage(league_dir)
    chain = lineage.get("chain", [])
    if not chain:
        return False, ["lineage.json chain is empty"]

    expected_parent: Optional[str] = None
    seen = set()
    for idx, entry in enumerate(chain):
        cid = entry.get("id")
        if not cid or cid in seen:
            errors.append(f"invalid/duplicate id at index {idx}: {cid!r}")
            continue
        seen.add(cid)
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
            errors.append(f"{cid}: manifest has zero files")
        for rel, digest in files.items():
            fpath = sdir / rel
            if not fpath.is_file():
                errors.append(f"{cid}: missing file {fpath}")
                continue
            actual = sha256_file(fpath)
            if actual != digest:
                errors.append(f"{cid}: sha256 mismatch on {rel}")
        if not (sdir / "manifest.json").is_file():
            errors.append(f"{cid}: missing manifest.json")
    if lineage.get("active_champion_id") != expected_parent:
        errors.append(f"active_champion_id mismatch: {lineage.get('active_champion_id')!r} != {expected_parent!r}")
    return len(errors) == 0, errors
