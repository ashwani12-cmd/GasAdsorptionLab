"""Structure store and provenance log for an agent run.

Every structure the agent creates gets an id, a parent, a content hash and
its check reports.  Every tool call, its input, a summary of its output and
any human decision is appended to ``provenance.jsonl`` in the run folder, so
a run can be audited and reproduced afterwards.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read, write


def structure_hash(atoms: Atoms) -> str:
    """Short content hash of species, positions (0.001 Å) and cell."""
    h = hashlib.sha1()
    h.update(np.asarray(atoms.numbers, dtype=np.int64).tobytes())
    h.update(np.round(atoms.positions, 3).astype(np.float64).tobytes())
    h.update(np.round(atoms.cell.array, 3).astype(np.float64).tobytes())
    return h.hexdigest()[:12]


@dataclass
class Record:
    sid: str
    atoms: Atoms
    kind: str                     # framework | site | site+adsorbate | mace_relaxed
    parent: str | None = None
    info: dict = field(default_factory=dict)
    checks: dict[str, dict] = field(default_factory=dict)  # structure hash -> report dict
    screen: dict | None = None

    @property
    def hash(self) -> str:
        return structure_hash(self.atoms)

    def current_check(self) -> dict | None:
        return self.checks.get(self.hash)

    def summary(self) -> dict:
        check = self.current_check()
        return {
            "id": self.sid,
            "kind": self.kind,
            "parent": self.parent,
            "formula": self.atoms.get_chemical_formula(),
            "natoms": len(self.atoms),
            "checks_passed": None if check is None else check["passed"],
            "mace": self.screen,
            "info": self.info,
        }


class Session:
    """Holds the structures of one run and writes its provenance."""

    def __init__(self, out_dir: str | Path, actor: str = "agent") -> None:
        self.out_dir = Path(out_dir)
        (self.out_dir / "structures").mkdir(parents=True, exist_ok=True)
        self.records: dict[str, Record] = {}
        self.actor = actor
        self._counter: dict[str, int] = {}
        self.log("session_start", {"python": platform.python_version(), "packages": _versions()})

    @classmethod
    def load(cls, out_dir: str | Path, actor: str = "script") -> "Session":
        """Reopen a finished run from its ``summary.json`` and ``structures/`` (new events are appended)."""
        out_dir = Path(out_dir)
        summary_path = out_dir / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"{summary_path} not found; is {out_dir} a run folder?")
        session = cls(out_dir, actor=actor)
        for entry in json.loads(summary_path.read_text()):
            sid = entry["id"]
            atoms = read(out_dir / "structures" / f"{sid}.extxyz")
            record = Record(sid, atoms, entry["kind"], entry.get("parent"), entry.get("info") or {})
            record.screen = entry.get("mace")
            session.records[sid] = record
            stem, _, number = sid.rpartition("_")
            if number.isdigit():
                session._counter[stem] = max(session._counter.get(stem, 0), int(number) + 1)
        session.log("session_loaded", {"from": str(out_dir), "n_structures": len(session.records)})
        return session

    # -- structures -------------------------------------------------------
    def new_id(self, stem: str) -> str:
        n = self._counter.get(stem, 0)
        self._counter[stem] = n + 1
        return f"{stem}_{n}"

    def add(self, stem: str, atoms: Atoms, kind: str, parent: str | None = None, info: dict | None = None) -> Record:
        sid = self.new_id(stem)
        record = Record(sid, atoms, kind, parent, info or {})
        self.records[sid] = record
        write(self.out_dir / "structures" / f"{sid}.extxyz", atoms)
        return record

    def get(self, sid: str) -> Record:
        try:
            return self.records[sid]
        except KeyError as exc:
            raise KeyError(f"unknown structure id {sid!r}; known: {sorted(self.records)}") from exc

    # -- provenance -------------------------------------------------------
    def log(self, event: str, data: dict[str, Any], actor: str | None = None) -> None:
        entry = {"time": datetime.now(timezone.utc).isoformat(), "actor": actor or self.actor, "event": event, **data}
        with open(self.out_dir / "provenance.jsonl", "a") as handle:
            handle.write(json.dumps(entry, default=_jsonable) + "\n")

    def write_summary(self) -> Path:
        path = self.out_dir / "summary.json"
        path.write_text(json.dumps([r.summary() for r in self.records.values()], indent=2, default=_jsonable) + "\n")
        return path


def _jsonable(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _versions() -> dict[str, str]:
    from importlib import metadata

    out = {}
    for package in ("gasadsorptionlab", "ase", "numpy", "mace-torch", "torch", "anthropic"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return out
