"""Place molecules on a metal cation inside a pore (e.g. ethylene π-bonded to Ni)."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from ..gas import Gas
from .geometry import any_perpendicular, fibonacci_sphere, local_vectors, unit

TAG_ADSORBATE = 4  # same value as gal.catalysis.oxides.TAG_ADSORBATE

# Distance from the metal to the C=C midpoint for an η² olefin π-complex (gives Ni-C ≈ 2.05 Å).
ETA2_MIDPOINT = 1.95


def _molecule(formula: str) -> Atoms:
    molecule = Gas(formula).atoms.copy()
    molecule.positions -= molecule.get_center_of_mass()
    return molecule


def place_olefin_eta2(atoms: Atoms, metal_index: int, formula: str = "C2H4",
                      midpoint_distance: float = ETA2_MIDPOINT, n_rotations: int = 12,
                      n_directions: int = 300, pose: int = 0) -> tuple[Atoms, dict]:
    """Add an olefin η²-bonded to ``metal_index``, pointing into the most open space.

    The C=C axis is placed perpendicular to the metal→midpoint vector and the
    molecular plane perpendicular to it as well (Dewar-Chatt-Duncanson
    geometry).  The direction from the metal and the rotation about it are
    chosen together, by placing the whole molecule, to keep it as far as
    possible from every other atom; on an oxide slab only directions towards
    the vacuum side are tried.

    ``pose`` = 0 gives that best pose; ``pose`` = k gives the k-th best pose
    whose direction is at least 60 degrees from every better one, so a pose
    that turns out strained or unbound can be replaced by a genuinely
    different one.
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
    away = unit(-vectors[neighbours].mean(axis=0)) if neighbours else None
    others = np.array([i for i in range(len(atoms)) if i != metal_index], dtype=int)
    near = others[np.linalg.norm(vectors[others], axis=1) < midpoint_distance + 6.0]
    environment = vectors[near]

    # Try every direction (on a slab: only towards the vacuum side) and every rotation of the
    # C=C axis about it; keep the pose whose closest atom-atom gap is largest, with a small bias
    # away from the metal's own ligands.
    directions = fibonacci_sphere(n_directions)
    if atoms.info.get("gal_host") == "oxide":
        directions = directions[directions[:, 2] >= 0.2]
    per_direction = []
    for direction in directions:
        center = midpoint_distance * direction
        first_axis = any_perpendicular(direction)
        best = None
        for k in range(n_rotations):
            angle = np.pi * k / n_rotations
            axis = np.cos(angle) * first_axis + np.sin(angle) * np.cross(direction, first_axis)
            target_basis = np.stack([direction, np.cross(axis, direction), axis], axis=1)
            positions = center + molecule.positions @ (target_basis @ local_basis.T).T
            gap = float(np.linalg.norm(environment[None, :, :] - positions[:, None, :], axis=2).min()) \
                if len(environment) else 9.9
            score = gap + (0.3 * float(direction @ away) if away is not None else 0.0)
            if best is None or score > best[0]:
                best = (score, gap, positions, direction)
        per_direction.append(best)
    per_direction.sort(key=lambda item: -item[0])
    chosen = []
    for candidate in per_direction:
        if all(float(candidate[3] @ other[3]) <= 0.5 for other in chosen):
            chosen.append(candidate)
            if len(chosen) > pose:
                break
    if len(chosen) <= pose:
        raise ValueError(f"only {len(chosen)} distinct pose(s) exist around this metal (pose {pose} requested)")
    score, gap, positions, direction = chosen[pose]
    clearance = gap
    combined = atoms.copy()
    start = len(combined)
    combined += Atoms(molecule.get_chemical_symbols(), positions=metal + positions,
                      tags=[TAG_ADSORBATE] * len(molecule))
    combined.wrap()
    ni_c = [float(combined.get_distance(metal_index, start + c, mic=True)) for c in carbons]
    info = {
        "adsorbate": formula,
        "binding_mode": "eta2 pi-complex",
        "metal_index": metal_index,
        "adsorbate_indices": list(range(start, len(combined))),
        "metal_C_distances_A": [round(d, 3) for d in ni_c],
        "closest_framework_contact_A": round(gap, 3),
        "open_space_clearance_A": round(float(clearance), 3),
        "pose": pose,
    }
    return combined, info
