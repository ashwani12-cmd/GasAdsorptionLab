"""Periodic geometry helpers shared by the catalysis tools."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

T_ELEMENTS = ("Si", "Al")
T_O_BOND_CUTOFF = 1.95  # Å, Si/Al-O bonds in zeolites are about 1.6-1.75 Å


def local_vectors(atoms: Atoms, origin: np.ndarray) -> np.ndarray:
    """Minimum-image vectors from ``origin`` to every atom (shape N x 3)."""
    vectors = atoms.positions - np.asarray(origin, dtype=float)
    if atoms.pbc.any():
        vectors, _ = find_mic(vectors, atoms.cell, atoms.pbc)
    return vectors


def mic_distance(atoms: Atoms, i: int, j: int) -> float:
    """Minimum-image distance between atoms ``i`` and ``j``."""
    return float(atoms.get_distance(i, j, mic=True))


def t_site_indices(atoms: Atoms) -> list[int]:
    """Indices of tetrahedral (Si or Al) framework atoms."""
    return [i for i, s in enumerate(atoms.get_chemical_symbols()) if s in T_ELEMENTS]


def t_o_neighbors(atoms: Atoms, cutoff: float = T_O_BOND_CUTOFF) -> dict[int, list[int]]:
    """Map each T atom to the framework O atoms bonded to it."""
    symbols = atoms.get_chemical_symbols()
    oxygens = np.array([i for i, s in enumerate(symbols) if s == "O"], dtype=int)
    neighbors: dict[int, list[int]] = {}
    for t in t_site_indices(atoms):
        if oxygens.size == 0:
            neighbors[t] = []
            continue
        d = np.linalg.norm(local_vectors(atoms, atoms.positions[t])[oxygens], axis=1)
        neighbors[t] = [int(o) for o in oxygens[d < cutoff]]
    return neighbors


def framework_oxygens(atoms: Atoms, cutoff: float = T_O_BOND_CUTOFF) -> set[int]:
    """O atoms bonded to at least one T atom (as opposed to OH or adsorbate O)."""
    bonded: set[int] = set()
    for oxygens in t_o_neighbors(atoms, cutoff).values():
        bonded.update(oxygens)
    return bonded


def unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("zero-length vector")
    return vector / norm


def any_perpendicular(vector: np.ndarray) -> np.ndarray:
    v = unit(vector)
    trial = np.array([1.0, 0.0, 0.0]) if abs(v[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return unit(np.cross(v, trial))


def fibonacci_sphere(n: int) -> np.ndarray:
    """Roughly uniform unit vectors on a sphere."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def open_direction(atoms: Atoms, origin_index: int, probe_lengths=(2.0, 3.0), prefer: np.ndarray | None = None,
                   exclude: set[int] | None = None, n_directions: int = 400,
                   cone: tuple[np.ndarray, float] | None = None) -> tuple[np.ndarray, float]:
    """Direction from atom ``origin_index`` that points into the most open space.

    For each trial direction, probe points are placed at ``probe_lengths`` from
    the origin and scored by their distance to the nearest other atom.  The
    direction with the largest worst-case clearance wins; ``prefer`` adds a
    small bias so that ties are broken towards a chemically sensible side.
    ``cone=(axis, min_cos)`` only allows directions within that cone (e.g. the
    vacuum side of a slab); ``cone=(axis, min_cos, max_cos)`` a band of tilts.  Returns the unit direction and its clearance in Å.
    """
    exclude = set(exclude or ()) | {origin_index}
    origin = atoms.positions[origin_index]
    vectors = local_vectors(atoms, origin)
    keep = np.array([i for i in range(len(atoms)) if i not in exclude], dtype=int)
    others = vectors[keep]
    best_dir, best_score, best_clear = None, -np.inf, 0.0
    directions = fibonacci_sphere(n_directions)
    if cone is not None:
        cosines = directions @ unit(np.asarray(cone[0], dtype=float))
        keep = cosines >= cone[1]
        if len(cone) > 2:
            keep &= cosines <= cone[2]
        directions = directions[keep]
    for direction in directions:
        clearance = min(float(np.min(np.linalg.norm(others - length * direction, axis=1))) for length in probe_lengths)
        score = clearance + (0.3 * float(np.dot(direction, unit(prefer))) if prefer is not None else 0.0)
        if score > best_score:
            best_dir, best_score, best_clear = direction, score, clearance
    return best_dir, best_clear
