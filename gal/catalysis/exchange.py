"""Ni²⁺ and [NiOH]⁺ exchange sites in aluminosilicate zeolites.

Charge balance decides the site model:

* ``"Ni"``   bare Ni²⁺ needs two framework Al (an Al pair);
* ``"NiOH"`` [Ni(OH)]⁺ needs one framework Al.

Al is placed by Si→Al substitution under Löwenstein's rule (no Al-O-Al).
The cation is placed by a grid search near the Al for the point with the
most framework O at bonding distance and no clashes.  These are *starting*
geometries: relax them (MACE-MP-0 pre-screen, then DFT) before drawing any
conclusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atom, Atoms

from .geometry import (
    any_perpendicular,
    local_vectors,
    mic_distance,
    open_direction,
    t_o_neighbors,
    t_site_indices,
    unit,
)

NI_O_WINDOW = (1.85, 2.60)  # Å, window for counting Ni-O(framework) contacts in a starting geometry
NI_OH_O = 1.80              # Å, Ni-O(H) bond length
O_H = 0.97                  # Å
NI_O_H_ANGLE = 120.0        # degrees


@dataclass
class SiteCandidate:
    """A generated exchange-site structure and how it was built."""

    atoms: Atoms
    species: str                  # "Ni2+" or "NiOH+"
    al_indices: list[int]
    ni_index: int
    coordinating_o: list[int]
    ni_o_distances: list[float]
    al_al_distance: float | None = None
    notes: list[str] = field(default_factory=list)

    def info(self) -> dict:
        return {
            "species": self.species,
            "al_indices": self.al_indices,
            "al_al_distance_A": None if self.al_al_distance is None else round(self.al_al_distance, 3),
            "ni_index": self.ni_index,
            "n_framework_O_coordination": len(self.coordinating_o),
            "ni_O_distances_A": [round(d, 3) for d in self.ni_o_distances],
            "formula": self.atoms.get_chemical_formula(),
            "notes": self.notes,
        }


def unique_t_sites(atoms: Atoms, symprec: float = 0.05) -> dict[int, list[int]]:
    """Group T atoms into symmetry-equivalent sets (needs spglib; else one set per atom)."""
    t_sites = t_site_indices(atoms)
    try:
        import spglib
    except ImportError:
        return {t: [t] for t in t_sites}
    cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
    dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if dataset is None:
        return {t: [t] for t in t_sites}
    equivalent = getattr(dataset, "equivalent_atoms", None)
    if equivalent is None:
        equivalent = dataset["equivalent_atoms"]
    groups: dict[int, list[int]] = {}
    for t in t_sites:
        groups.setdefault(int(equivalent[t]), []).append(t)
    return groups


def lowenstein_ok(atoms: Atoms, al_indices: list[int] | None = None) -> bool:
    """True if no O atom bridges two Al (Löwenstein's rule)."""
    symbols = atoms.get_chemical_symbols()
    if al_indices is None:
        al_indices = [i for i, s in enumerate(symbols) if s == "Al"]
    neighbors = t_o_neighbors(atoms)
    seen: set[int] = set()
    for al in al_indices:
        oxygens = set(neighbors.get(al, []))
        if oxygens & seen:
            return False
        seen |= oxygens
    return True


def substitute_al(atoms: Atoms, t_indices: list[int]) -> Atoms:
    """Return a copy with the given Si T-sites replaced by Al."""
    new = atoms.copy()
    for t in t_indices:
        if new[t].symbol != "Si":
            raise ValueError(f"atom {t} is {new[t].symbol}, not Si")
        new[t].symbol = "Al"
    if not lowenstein_ok(new):
        raise ValueError(f"Al at {t_indices} breaks Löwenstein's rule (Al-O-Al)")
    return new


def al_pairs(atoms: Atoms, dmin: float = 4.0, dmax: float = 6.5, max_pairs: int = 8) -> list[tuple[int, int, float]]:
    """Distinct Löwenstein-allowed T-site pairs for a paired-Al (Ni²⁺) site.

    The first T is taken from each symmetry-unique set, the second from all T
    atoms with ``dmin <= d(T-T) <= dmax``.  Pairs with the same first-site
    class and T-T distance (to 0.05 Å) are treated as duplicates.
    """
    neighbors = t_o_neighbors(atoms)
    t_all = t_site_indices(atoms)
    pairs: list[tuple[int, int, float]] = []
    seen: set[tuple[int, float]] = set()
    for representative in unique_t_sites(atoms):
        for t in t_all:
            if t == representative:
                continue
            if set(neighbors[t]) & set(neighbors[representative]):
                continue  # shares an O: Al-O-Al
            d = mic_distance(atoms, representative, t)
            if not dmin <= d <= dmax:
                continue
            key = (representative, round(d / 0.05) * 0.05)
            if key in seen:
                continue
            seen.add(key)
            pairs.append((representative, t, d))
    pairs.sort(key=lambda p: p[2])
    return pairs[:max_pairs]


def find_cation_position(atoms: Atoms, center: np.ndarray, radius: float, anchor_sets: list[set[int]],
                         spacing: float = 0.2, window: tuple[float, float] = NI_O_WINDOW,
                         min_o: int = 2) -> tuple[np.ndarray, list[int], list[float]]:
    """Grid-search a cation position near ``center``.

    The point must keep ≥1.85 Å from every O, ≥2.6 Å from every T atom, and
    have at least ``min_o`` framework O inside ``window``, including at least
    one O from each set in ``anchor_sets`` (the O atoms bonded to each Al).
    Among valid points, the one with most O contacts and Ni-O closest to
    2.05 Å wins.
    """
    symbols = np.array(atoms.get_chemical_symbols())
    vectors = local_vectors(atoms, center)
    is_o = symbols == "O"
    is_t = np.isin(symbols, ["Si", "Al"])
    other = ~(is_o | is_t)
    steps = np.arange(-radius, radius + 1e-9, spacing)
    grid = np.array(np.meshgrid(steps, steps, steps, indexing="ij")).reshape(3, -1).T
    grid = grid[np.linalg.norm(grid, axis=1) <= radius]
    dist = np.linalg.norm(vectors[None, :, :] - grid[:, None, :], axis=2)  # (n_grid, n_atoms)
    ok = dist[:, is_o].min(axis=1) >= window[0]
    ok &= dist[:, is_t].min(axis=1) >= 2.6
    if other.any():
        ok &= dist[:, other].min(axis=1) >= 2.0
    o_idx = np.where(is_o)[0]
    in_window = (dist[:, is_o] >= window[0]) & (dist[:, is_o] <= window[1])
    count = in_window.sum(axis=1)
    ok &= count >= min_o
    for anchors in anchor_sets:
        cols = np.isin(o_idx, list(anchors))
        ok &= (in_window[:, cols]).any(axis=1)
    if not ok.any():
        raise ValueError("no clash-free cation position with enough framework-O contacts near this site")
    deviation = np.where(in_window, np.abs(dist[:, is_o] - 2.05), 0.0).sum(axis=1)
    score = np.where(ok, count * 10.0 - deviation, -np.inf)
    best = int(np.argmax(score))
    position = np.asarray(center) + grid[best]
    contacts = o_idx[in_window[best]]
    return position, [int(i) for i in contacts], [float(d) for d in dist[best, contacts]]


def place_ni2(framework: Atoms, pair: tuple[int, int]) -> SiteCandidate:
    """Build a bare Ni²⁺ site compensated by an Al pair."""
    atoms = substitute_al(framework, list(pair))
    neighbors = t_o_neighbors(atoms)
    a, b = pair
    mid = atoms.positions[a] + 0.5 * local_vectors(atoms, atoms.positions[a])[b]
    d_ab = mic_distance(atoms, a, b)
    radius = min(0.5 * d_ab + 0.5, 3.6)
    notes: list[str] = []
    try:
        pos, contacts, dists = find_cation_position(atoms, mid, radius, [set(neighbors[a]), set(neighbors[b])])
    except ValueError:
        pos, contacts, dists = find_cation_position(atoms, mid, radius, [set(neighbors[a]) | set(neighbors[b])])
        notes.append("Ni touches O of only one Al; the pair may be too far apart to bridge")
    atoms.append(Atom("Ni", pos))
    atoms.wrap()
    return SiteCandidate(atoms, "Ni2+", [a, b], len(atoms) - 1, contacts, dists, d_ab, notes)


def place_nioh(framework: Atoms, al: int) -> SiteCandidate:
    """Build an [Ni(OH)]⁺ site compensated by a single Al."""
    atoms = substitute_al(framework, [al])
    neighbors = t_o_neighbors(atoms)
    pos, contacts, dists = find_cation_position(atoms, atoms.positions[al], 4.0, [set(neighbors[al])])
    atoms.append(Atom("Ni", pos))
    ni = len(atoms) - 1
    vectors = local_vectors(atoms, pos)
    away = -vectors[contacts].mean(axis=0)
    direction, _ = open_direction(atoms, ni, probe_lengths=(NI_OH_O, NI_OH_O + O_H), prefer=away)
    o_pos = pos + NI_OH_O * direction
    tilt = np.radians(180.0 - NI_O_H_ANGLE)
    h_dir = np.cos(tilt) * direction + np.sin(tilt) * any_perpendicular(direction)
    atoms.append(Atom("O", o_pos))
    atoms.append(Atom("H", o_pos + O_H * unit(h_dir)))
    atoms.wrap()
    return SiteCandidate(atoms, "NiOH+", [al], ni, contacts, dists, None, [])


def generate_ni_sites(framework: Atoms, species: str = "Ni", max_candidates: int = 4,
                      pair_window: tuple[float, float] = (4.0, 6.5)) -> list[SiteCandidate]:
    """Generate distinct Ni²⁺ (``species="Ni"``) or [NiOH]⁺ (``"NiOH"``) starting sites."""
    if "Al" in framework.get_chemical_symbols():
        raise ValueError("pass the all-silica framework; Al is placed by this function")
    candidates: list[SiteCandidate] = []
    errors: list[str] = []
    if species == "Ni":
        for a, b, _ in al_pairs(framework, *pair_window, max_pairs=4 * max_candidates):
            try:
                candidates.append(place_ni2(framework, (a, b)))
            except ValueError as exc:
                errors.append(f"pair {a}-{b}: {exc}")
            if len(candidates) >= max_candidates:
                break
    elif species == "NiOH":
        for representative in unique_t_sites(framework):
            try:
                candidates.append(place_nioh(framework, representative))
            except ValueError as exc:
                errors.append(f"T{representative}: {exc}")
            if len(candidates) >= max_candidates:
                break
    else:
        raise ValueError("species must be 'Ni' (Ni2+) or 'NiOH' ([NiOH]+)")
    if not candidates:
        raise ValueError("no site could be built: " + "; ".join(errors[:5]))
    return candidates
