"""MACE-MP-0 pre-screening with a cheap two-model committee.

MACE-MP-0 is a foundation model trained on Materials Project relaxations.
It is fast enough to relax every candidate site, but open-shell Ni, charged
framework sites and bond-breaking steps lie partly outside its training data,
so its ranking is a *shortlist*, never a result.  To flag where it is
unsure, the same structures can be scored by two model sizes (``small`` and
``medium``); a large disagreement in a candidate's *relative* energy marks
it for DFT regardless of its rank.

Needs the optional ``mace-torch`` package (``pip install mace-torch``).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from ase import Atoms

_CALCULATORS: dict[tuple[str, str], object] = {}


def mace_calculator(model: str = "medium", device: str = "cpu", dtype: str = "float64"):
    """Return a cached MACE-MP-0 calculator (``model`` = small, medium or large)."""
    key = (model, device)
    if key not in _CALCULATORS:
        try:
            from mace.calculators import mace_mp
        except ImportError as exc:
            raise ImportError("MACE pre-screening needs: pip install mace-torch") from exc
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _CALCULATORS[key] = mace_mp(model=model, device=device, default_dtype=dtype)
    return _CALCULATORS[key]


@dataclass
class ScreenResult:
    structure_id: str
    energy_eV: float
    relaxed: Atoms
    steps: int
    converged: bool
    max_displacement_A: float
    committee_energy_eV: float | None = None


def relax(atoms: Atoms, calculator, fmax: float = 0.1, steps: int = 150, fix_framework: bool = False) -> tuple[Atoms, float, int, bool]:
    """Relax positions with BFGS; returns (relaxed atoms, energy, steps used, converged).

    Constraints already on ``atoms`` (e.g. the fixed bottom layers of a slab)
    are respected and kept on the result.  The returned atoms carry their
    own energy and forces (a ``SinglePointCalculator``), not the shared,
    cached MACE calculator, whose results change with every later structure
    it evaluates.
    """
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixAtoms
    from ase.optimize import BFGS

    work = atoms.copy()
    if fix_framework:
        framework = [i for i, s in enumerate(work.get_chemical_symbols()) if s in ("Si", "Al")]
        work.set_constraint([*work.constraints, FixAtoms(framework)])
    work.calc = calculator
    optimizer = BFGS(work, logfile=None)
    converged = bool(optimizer.run(fmax=fmax, steps=steps))
    energy = float(work.get_potential_energy())
    forces = work.get_forces(apply_constraint=False).copy()
    relaxed = work.copy()
    relaxed.set_constraint([c.copy() for c in atoms.constraints])
    relaxed.calc = SinglePointCalculator(relaxed, energy=energy, forces=forces)
    return relaxed, energy, int(optimizer.nsteps), converged


def screen(structures: dict[str, Atoms], model: str = "medium", committee_model: str | None = "small",
           relax_steps: int = 150, fmax: float = 0.1, device: str = "cpu",
           progress: Callable[[dict], None] | None = None) -> list[ScreenResult]:
    """Relax each structure with MACE-MP-0 and (optionally) re-score with a second model.

    ``progress`` is called with a small dict before and after each structure
    (``event`` = ``"start"`` or ``"done"``), e.g. to print progress.
    """
    calc = mace_calculator(model, device)
    second = mace_calculator(committee_model, device) if committee_model else None
    results = []
    total = len(structures)
    for n, (sid, atoms) in enumerate(structures.items(), start=1):
        started = time.perf_counter()
        if progress:
            progress({"event": "start", "index": n, "total": total, "structure_id": sid, "natoms": len(atoms)})
        relaxed, energy, nsteps, converged = relax(atoms, calc, fmax=fmax, steps=relax_steps)
        shift = relaxed.positions - atoms.positions
        shift -= np.round(shift @ np.linalg.inv(atoms.cell.array)) @ atoms.cell.array
        result = ScreenResult(sid, energy, relaxed, nsteps, converged, float(np.linalg.norm(shift, axis=1).max()))
        if second is not None:
            probe = relaxed.copy()
            probe.calc = second
            result.committee_energy_eV = float(probe.get_potential_energy())
        results.append(result)
        if progress:
            progress({"event": "done", "index": n, "total": total, "structure_id": sid, "steps": nsteps,
                      "converged": converged, "seconds": round(time.perf_counter() - started, 1)})
    return results


def rank(results: list[ScreenResult], compositions: dict[str, str], disagreement_eV: float = 0.10) -> list[dict]:
    """Rank candidates within each composition by relaxed energy.

    Only structures with the same composition are compared.  ``committee_spread``
    is the difference between the two models' relative energies; above
    ``disagreement_eV`` the candidate is flagged for DFT whatever its rank.
    """
    table = []
    for formula in sorted(set(compositions.values())):
        group = [r for r in results if compositions[r.structure_id] == formula]
        e0 = min(r.energy_eV for r in group)
        c0 = min((r.committee_energy_eV for r in group if r.committee_energy_eV is not None), default=None)
        for r in sorted(group, key=lambda r: r.energy_eV):
            rel = r.energy_eV - e0
            spread = None if c0 is None or r.committee_energy_eV is None else abs((r.committee_energy_eV - c0) - rel)
            table.append({
                "structure_id": r.structure_id,
                "formula": formula,
                "relative_energy_eV": round(rel, 4),
                "energy_eV": round(r.energy_eV, 4),
                "committee_spread_eV": None if spread is None else round(spread, 4),
                "uncertain": bool(spread is not None and spread > disagreement_eV),
                "relax_converged": r.converged,
                "relax_steps": r.steps,
                "max_displacement_A": round(r.max_displacement_A, 3),
            })
    return table
