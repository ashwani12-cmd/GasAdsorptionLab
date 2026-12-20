"""Job-folder generation for Quantum ESPRESSO calculations."""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ase import Atoms

from .builder import QEInputBuilder
from .pseudopotentials import missing_pseudopotentials, pseudopotential_map
from .templates import render_slurm_script


class QEJobWriter:
    """Write isolated QE job folders containing input, metadata, and Slurm."""

    def __init__(self, builder: QEInputBuilder, jobs_dir: str | Path = "jobs", slurm: dict[str, Any] | None = None) -> None:
        self.builder = builder
        self.jobs_dir = Path(jobs_dir)
        self.slurm = slurm or {}

    def write_job(self, atoms: Atoms, name: str, metadata: dict[str, Any] | None = None,
                  calculation: str = "scf") -> Path:
        """Create ``name`` folder and write ``pw.in``, ``submit.sh``, metadata."""
        job_dir = self.jobs_dir / name
        suffix = 2
        while job_dir.exists():
            job_dir = self.jobs_dir / f"{name}_{suffix}"
            suffix += 1
        job_dir.mkdir(parents=True)
        prefix = job_dir.name
        self.builder.build(atoms, prefix=prefix, calculation=calculation).write(job_dir / "pw.in")
        (job_dir / "submit.sh").write_text(render_slurm_script(job_name=prefix, **self.slurm))
        data = {
            "surface": metadata.get("surface") if metadata else None,
            "adsorbate": metadata.get("adsorbate") if metadata else None,
            "site": metadata.get("site") if metadata else None,
            "orientation": metadata.get("orientation") if metadata else None,
            "height": metadata.get("height") if metadata else None,
            "formula": atoms.get_chemical_formula(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            data.update(metadata)
        mapping = pseudopotential_map(atoms.get_chemical_symbols(), self.builder.pseudopotentials)
        data["pseudopotentials"] = mapping
        missing = _missing_anywhere(mapping, self.builder.pseudo_dir, job_dir)
        if missing:
            data["missing_pseudopotentials"] = missing
            warnings.warn(f"{prefix}: pseudopotential files not found in {self.builder.pseudo_dir}: "
                          f"{sorted(missing.values())}; pw.x will stop. Pass the names you have as "
                          "pseudopotentials overrides.", stacklevel=2)
        (job_dir / "metadata.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        return job_dir


def _missing_anywhere(mapping: dict[str, str], pseudo_dir: str, job_dir: Path) -> dict[str, str]:
    """Missing files, checking ``pseudo_dir`` as given (absolute or from here) and relative to the job folder.

    Returns {} when the folder exists in neither place (e.g. it lives only on the cluster)."""
    for base in (Path(pseudo_dir).expanduser(), job_dir / pseudo_dir):
        if base.is_dir():
            return missing_pseudopotentials(mapping, base)
    return {}
