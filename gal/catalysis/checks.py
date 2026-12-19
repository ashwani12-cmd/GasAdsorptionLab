"""Physics checks that gate every step of the catalysis workflow.

A structure only moves on (to MACE screening or to DFT input writing) when
these checks pass.  They catch the mistakes an automated builder, or an
LLM driving it, can make: overlapping atoms, an unanchored cation, a broken
charge balance, Al-O-Al linkages, or a molecule that drifted off the metal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import covalent_radii

from .exchange import lowenstein_ok
from .geometry import framework_oxygens, local_vectors

CLASH_FACTOR = 0.70  # flag pairs closer than 0.70 x (sum of covalent radii)


@dataclass
class CheckReport:
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "errors": self.errors, "warnings": self.warnings, "metrics": self.metrics}


def _distance_matrix(atoms: Atoms) -> np.ndarray:
    return atoms.get_all_distances(mic=True)


def check_clashes(atoms: Atoms, factor: float = CLASH_FACTOR) -> list[str]:
    d = _distance_matrix(atoms)
    radii = covalent_radii[atoms.numbers]
    limit = factor * (radii[:, None] + radii[None, :])
    np.fill_diagonal(d, np.inf)
    bad = np.argwhere(np.triu(d < limit, 1))
    symbols = atoms.get_chemical_symbols()
    return [f"atoms {i}({symbols[i]}) and {j}({symbols[j]}) are {d[i, j]:.2f} Å apart (clash)" for i, j in bad[:10]]


def formal_charge_balance(atoms: Atoms) -> tuple[int, int, dict]:
    """Return (positive charge of extra-framework species, number of Al, details).

    Counted: Ni (+2), OH bound to Ni (-1), H on a framework O (Brønsted, +1).
    """
    symbols = np.array(atoms.get_chemical_symbols())
    n_al = int((symbols == "Al").sum())
    fw_o = framework_oxygens(atoms)
    d = _distance_matrix(atoms)
    ni = np.where(symbols == "Ni")[0]
    hydroxide = 0
    bronsted = 0
    for o in np.where(symbols == "O")[0]:
        has_h = bool(((symbols == "H") & (d[o] < 1.15)).any())
        if not has_h:
            continue
        if o in fw_o:
            bronsted += 1
        elif ni.size and (d[o, ni] < 2.2).any():
            hydroxide += 1
    charge = 2 * len(ni) - hydroxide + bronsted
    return charge, n_al, {"Ni": int(len(ni)), "Ni_bound_OH": hydroxide, "bronsted_H": bronsted}


def check_structure(atoms: Atoms, expect_ni: bool | None = None, adsorbate_indices: list[int] | None = None) -> CheckReport:
    """Run all checks; ``passed`` is False if any error is found."""
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict = {}

    if atoms.cell.volume <= 1.0:
        errors.append("cell volume is zero or negative")
    errors += check_clashes(atoms)

    symbols = atoms.get_chemical_symbols()
    if "Al" in symbols and not lowenstein_ok(atoms):
        errors.append("Löwenstein's rule broken: an O bridges two Al")

    charge, n_al, details = formal_charge_balance(atoms)
    metrics["charge_balance"] = {**details, "extra_framework_charge": charge, "n_Al": n_al}
    if n_al and charge != n_al:
        errors.append(f"charge balance off: extra-framework charge +{charge} vs {n_al} Al")

    fw_o = framework_oxygens(atoms)
    ni_indices = [i for i, s in enumerate(symbols) if s == "Ni"]
    if expect_ni and not ni_indices:
        errors.append("no Ni atom found")
    for ni in ni_indices:
        vectors = local_vectors(atoms, atoms.positions[ni])
        dist = np.linalg.norm(vectors, axis=1)
        o_fw = sorted(float(dist[o]) for o in fw_o if dist[o] < 2.6)
        metrics[f"Ni{ni}_framework_O_contacts_A"] = [round(x, 3) for x in o_fw]
        if len(o_fw) < 2:
            errors.append(f"Ni {ni} has {len(o_fw)} framework-O contacts below 2.6 Å; it is not anchored")
        elif len(o_fw) > 5:
            warnings.append(f"Ni {ni} has {len(o_fw)} framework-O contacts; unusually high")
        if o_fw and o_fw[0] < 1.75:
            errors.append(f"Ni {ni}-O distance {o_fw[0]:.2f} Å is unphysically short")

    if adsorbate_indices:
        ads = list(adsorbate_indices)
        rest = [i for i in range(len(atoms)) if i not in ads]
        d = _distance_matrix(atoms)
        nearest = float(d[np.ix_(ads, rest)].min())
        metrics["adsorbate_nearest_contact_A"] = round(nearest, 3)
        if nearest > 3.5:
            warnings.append(f"adsorbate is {nearest:.2f} Å from everything else; it is not bound")
        carbons = [i for i in ads if symbols[i] == "C"]
        if ni_indices and carbons:
            ni_c = float(d[np.ix_(ni_indices, carbons)].min())
            metrics["Ni_C_min_A"] = round(ni_c, 3)
            if ni_c > 2.6:
                warnings.append(f"closest Ni-C is {ni_c:.2f} Å; the olefin is not π-bound")

    return CheckReport(passed=not errors, errors=errors, warnings=warnings, metrics=metrics)
