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
    """Run all checks; ``passed`` is False if any error is found.

    Oxide slabs (``atoms.info["gal_host"] == "oxide"``) get the oxide checks
    in :func:`check_oxide_structure`; everything else the zeolite checks.
    """
    from .oxides import is_oxide_host

    if is_oxide_host(atoms):
        return check_oxide_structure(atoms, expect_ni=expect_ni, adsorbate_indices=adsorbate_indices)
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
        non_metal = [i for i in rest if i not in ni_indices]
        if non_metal:
            pair = np.unravel_index(np.argmin(d[np.ix_(ads, non_metal)]), (len(ads), len(non_metal)))
            close = float(d[ads[pair[0]], non_metal[pair[1]]])
            metrics["adsorbate_nearest_nonmetal_A"] = round(close, 3)
            a_i, b_i = ads[pair[0]], non_metal[pair[1]]
            if close < 1.25:
                errors.append(f"adsorbate atom {a_i}({symbols[a_i]}) is bonded to atom {b_i}({symbols[b_i]}) "
                              f"({close:.2f} Å): a bond formed during relaxation (e.g. C-H activation or proton "
                              "transfer); this is no longer the intended adsorption complex")
            elif close < 1.6:
                errors.append(f"adsorbate atom {a_i}({symbols[a_i]}) is {close:.2f} Å from atom "
                              f"{b_i}({symbols[b_i]}); too close")
        carbons = [i for i in ads if symbols[i] == "C"]
        if ni_indices and carbons:
            ni_c = float(d[np.ix_(ni_indices, carbons)].min())
            metrics["Ni_C_min_A"] = round(ni_c, 3)
            if ni_c > 2.6:
                warnings.append(f"closest Ni-C is {ni_c:.2f} Å; the olefin is not π-bound")

    return CheckReport(passed=not errors, errors=errors, warnings=warnings, metrics=metrics)


def oxide_charge_balance(atoms: Atoms) -> tuple[float, dict]:
    """Net formal charge of the species added to an oxide slab (should be 0).

    Counted by tag: grafted Ni (tag 1) +2, OH on the Ni (tag 2) -1,
    compensating OH on a surface cation (tag 3) -1, H on a lattice O +1.
    """
    from .oxides import TAG_COMPENSATING_OH, TAG_HOST, TAG_LIGAND, TAG_METAL

    symbols = np.array(atoms.get_chemical_symbols())
    tags = atoms.get_tags()
    d = _distance_matrix(atoms)
    n_ni = int(((symbols == "Ni") & (tags == TAG_METAL)).sum())
    ligand_oh = comp_oh = lattice_h = 0
    for o in np.where(symbols == "O")[0]:
        if not ((symbols == "H") & (d[o] < 1.15)).any():
            continue
        if tags[o] == TAG_LIGAND:
            ligand_oh += 1
        elif tags[o] == TAG_COMPENSATING_OH:
            comp_oh += 1
        elif tags[o] == TAG_HOST:
            lattice_h += 1
    charge = 2 * n_ni - ligand_oh - comp_oh + lattice_h
    return float(charge), {"grafted_Ni": n_ni, "Ni_bound_OH": ligand_oh, "compensating_OH": comp_oh,
                           "H_on_lattice_O": lattice_h}


def check_oxide_structure(atoms: Atoms, expect_ni: bool | None = None,
                          adsorbate_indices: list[int] | None = None) -> CheckReport:
    """Checks for oxide slabs and grafted Ni sites on them."""
    from .oxides import TAG_COMPENSATING_OH, TAG_HOST, TAG_METAL, slab_metrics

    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict = {}
    if atoms.cell.volume <= 1.0:
        errors.append("cell volume is zero or negative")
    errors += check_clashes(atoms)

    slab = slab_metrics(atoms)
    metrics["slab"] = slab
    if not slab["stoichiometric"]:
        errors.append(f"host slab is not stoichiometric: {slab['host_composition']}")
    if not atoms.info.get("gal_symmetric", True):
        # relaxing only the top of a symmetric slab always shifts the formal-charge dipole, so only a slab
        # that was built polar is flagged
        warnings.append(f"the slab termination is polar (no mirror-symmetric stoichiometric stack; formal-charge "
                        f"dipole {slab['host_dipole_e_per_A']} e/Å); use dipole correction")
    if slab["vacuum_gap_A"] < 8.0:
        errors.append(f"vacuum gap {slab['vacuum_gap_A']:.1f} Å is too small (slab interacts with its image)")
    elif slab["vacuum_gap_A"] < 10.0:
        warnings.append(f"vacuum gap {slab['vacuum_gap_A']:.1f} Å is small; 10-15 Å is safer")
    if slab["n_fixed"] == 0:
        warnings.append("no atoms are fixed; the slab bottom will relax away from bulk")

    symbols = np.array(atoms.get_chemical_symbols())
    tags = atoms.get_tags()
    charge, details = oxide_charge_balance(atoms)
    metrics["charge_balance"] = {**details, "net_formal_charge": charge}
    compensation = atoms.info.get("gal_compensation", "hydroxyl")
    if charge != 0:
        if compensation == "none":
            warnings.append(f"net formal charge of the added species is {charge:+.0f}: the Ni oxidation state is "
                            "set by electron transfer to the support; check magnetisation in DFT")
        else:
            errors.append(f"charge balance off: added species carry {charge:+.0f} (Ni +2, each OH -1)")

    d = _distance_matrix(atoms)
    ni_indices = [int(i) for i in np.where((symbols == "Ni") & (tags == TAG_METAL))[0]]
    if expect_ni and not ni_indices:
        errors.append("no grafted Ni (tag 1) found")
    lattice_o = np.where((symbols == "O") & (tags == TAG_HOST))[0]
    host = np.where(tags == TAG_HOST)[0]
    z_top = float(atoms.positions[host, 2].max())
    cations = np.where((symbols != "O") & (tags == TAG_HOST))[0]
    for ni in ni_indices:
        contacts = sorted(float(x) for x in d[ni, lattice_o] if x < 2.6)
        metrics[f"Ni{ni}_surface_O_contacts_A"] = [round(x, 3) for x in contacts]
        metrics[f"Ni{ni}_nearest_cation_A"] = round(float(d[ni, cations].min()), 3)
        metrics[f"Ni{ni}_height_above_surface_A"] = round(float(atoms.positions[ni, 2]) - z_top, 3)
        if not contacts:
            errors.append(f"Ni {ni} has no surface-O contact below 2.6 Å; it is not anchored")
        elif len(contacts) == 1:
            warnings.append(f"Ni {ni} is bound to a single surface O ({contacts[0]:.2f} Å, atop site): weakly "
                            "anchored; confirm the binding mode with DFT")
        if contacts and contacts[0] < 1.75:
            errors.append(f"Ni {ni}-O distance {contacts[0]:.2f} Å is unphysically short")
        if atoms.positions[ni, 2] < z_top - 1.0:
            errors.append(f"Ni {ni} sits {z_top - atoms.positions[ni, 2]:.2f} Å below the top surface")
        if d[ni, cations].min() < 2.2:
            warnings.append(f"Ni {ni} is {d[ni, cations].min():.2f} Å from a host cation; strongly repulsive")

    for o in np.where((symbols == "O") & (tags == TAG_COMPENSATING_OH))[0]:
        m = float(d[o, cations].min())
        if m > 2.5:
            warnings.append(f"compensating OH (O {o}) is {m:.2f} Å from the nearest surface cation; it has detached")

    if adsorbate_indices:
        ads = list(adsorbate_indices)
        rest = [i for i in range(len(atoms)) if i not in ads]
        nearest = float(d[np.ix_(ads, rest)].min())
        metrics["adsorbate_nearest_contact_A"] = round(nearest, 3)
        if nearest > 3.5:
            warnings.append(f"adsorbate is {nearest:.2f} Å from everything else; it is not bound")
        non_metal = [i for i in rest if i not in ni_indices]
        if non_metal:
            pair = np.unravel_index(np.argmin(d[np.ix_(ads, non_metal)]), (len(ads), len(non_metal)))
            close = float(d[ads[pair[0]], non_metal[pair[1]]])
            metrics["adsorbate_nearest_nonmetal_A"] = round(close, 3)
            a_i, b_i = ads[pair[0]], non_metal[pair[1]]
            if close < 1.25:
                errors.append(f"adsorbate atom {a_i}({symbols[a_i]}) is bonded to atom {b_i}({symbols[b_i]}) "
                              f"({close:.2f} Å): a bond formed during relaxation (e.g. C-H activation or proton "
                              "transfer); this is no longer the intended adsorption complex")
            elif close < 1.6:
                errors.append(f"adsorbate atom {a_i}({symbols[a_i]}) is {close:.2f} Å from atom "
                              f"{b_i}({symbols[b_i]}); too close")
        carbons = [i for i in ads if symbols[i] == "C"]
        if ni_indices and carbons:
            ni_c = float(d[np.ix_(ni_indices, carbons)].min())
            metrics["Ni_C_min_A"] = round(ni_c, 3)
            if ni_c > 2.6:
                warnings.append(f"closest Ni-C is {ni_c:.2f} Å; the olefin is not π-bound")
    return CheckReport(passed=not errors, errors=errors, warnings=warnings, metrics=metrics)
