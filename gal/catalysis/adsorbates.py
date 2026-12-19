"""Place molecules on a metal cation inside a pore (e.g. ethylene π-bonded to Ni)."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from ..gas import Gas
from .geometry import any_perpendicular, local_vectors, open_direction, unit

# Distance from the metal to the C=C midpoint for an η² olefin π-complex (gives Ni-C ≈ 2.05 Å).
ETA2_MIDPOINT = 1.95


def _molecule(formula: str) -> Atoms:
    molecule = Gas(formula).atoms.copy()
    molecule.positions -= molecule.get_center_of_mass()
    return molecule


def place_olefin_eta2(atoms: Atoms, metal_index: int, formula: str = "C2H4",
                      midpoint_distance: float = ETA2_MIDPOINT, n_rotations: int = 24) -> tuple[Atoms, dict]:
    """Add an olefin η²-bonded to ``metal_index``, pointing into the most open space.

    The C=C axis is placed perpendicular to the metal→midpoint vector and the
    molecular plane perpendicular to it as well (Dewar-Chatt-Duncanson
    geometry).  The rotation about the metal→midpoint axis is chosen to keep
    the molecule as far as possible from the framework.
    """
    molecule = _molecule(formula)
    carbons = [i for i, s in enumerate(molecule.get_chemical_symbols()) if s == "C"]
    if len(carbons) < 2:
        raise ValueError(f"{formula} has no C=C bond to bind η²")
    axis_local = unit(molecule.positions[carbons[1]] - molecule.positions[carbons[0]])
    normal_local = None
    for i in range(len(molecule)):
        candidate = np.cross(axis_local, molecule.positions[i])
        if np.linalg.norm(candidate) > 1e-6:
            normal_local = unit(candidate)
            break
    if normal_local is None:
        normal_local = any_perpendicular(axis_local)
    inplane_local = np.cross(normal_local, axis_local)
    local_basis = np.stack([normal_local, inplane_local, axis_local], axis=1)  # columns

    metal = atoms.positions[metal_index]
    vectors = local_vectors(atoms, metal)
    neighbours = [i for i in range(len(atoms)) if i != metal_index and np.linalg.norm(vectors[i]) < 2.5]
    away = -vectors[neighbours].mean(axis=0) if neighbours else None
    direction, clearance = open_direction(atoms, metal_index, probe_lengths=(midpoint_distance, midpoint_distance + 1.0), prefer=away)
    center = midpoint_distance * direction  # relative to the metal
    others = np.array([i for i in range(len(atoms)) if i != metal_index], dtype=int)

    best = None
    first_axis = any_perpendicular(direction)
    for k in range(n_rotations):
        angle = np.pi * k / n_rotations
        axis = np.cos(angle) * first_axis + np.sin(angle) * np.cross(direction, first_axis)
        target_basis = np.stack([direction, np.cross(axis, direction), axis], axis=1)
        rotation = target_basis @ local_basis.T
        positions = center + molecule.positions @ rotation.T
        gaps = np.linalg.norm(vectors[others][None, :, :] - positions[:, None, :], axis=2)
        score = float(gaps.min())
        if best is None or score > best[0]:
            best = (score, positions)
    score, positions = best
    combined = atoms.copy()
    start = len(combined)
    combined += Atoms(molecule.get_chemical_symbols(), positions=metal + positions)
    combined.wrap()
    ni_c = [float(combined.get_distance(metal_index, start + c, mic=True)) for c in carbons]
    info = {
        "adsorbate": formula,
        "binding_mode": "eta2 pi-complex",
        "metal_index": metal_index,
        "adsorbate_indices": list(range(start, len(combined))),
        "metal_C_distances_A": [round(d, 3) for d in ni_c],
        "closest_framework_contact_A": round(score, 3),
        "open_space_clearance_A": round(float(clearance), 3),
    }
    return combined, info
