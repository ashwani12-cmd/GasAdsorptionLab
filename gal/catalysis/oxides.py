"""Oxide surfaces for single-site Ni catalysis: bulk crystals, slabs and grafted Ni sites.

Built-in oxides (``OXIDES``), each with its usual low-energy surface:

=========  =========  ==========  ======================================
name       structure  surface     termination chosen by the slab rule
=========  =========  ==========  ======================================
MgO        rocksalt   (100)       mixed Mg/O layer (neutral layers)
NiO        rocksalt   (100)       mixed Ni/O layer, antiferromagnetic
CeO2       fluorite   (111)       O-Ce-O trilayer, O on top
ZrO2       fluorite   (111)       cubic ZrO2, O-Zr-O trilayer
TiO2       rutile     (110)       bridging-O rows on top
Al2O3      corundum   (0001)      single Al layer on top
=========  =========  ==========  ======================================

**Slab rule.**  The bulk is cut along the requested Miller plane into atomic
layers.  Of all contiguous stacks of layers, the thinnest one that is
stoichiometric and mirror-symmetric in layer composition (so it carries no
dipole, Tasker type 1 or 2) and at least ``min_thickness`` thick is kept.
That picks the standard terminations above without hard-coding them, and it
works the same way for a bulk CIF you supply.  The bottom half of the slab
is fixed (bulk-like), counted in whole stoichiometric repeat units (e.g. whole
O-Ce-O trilayers) so the frozen region never cuts a unit in half; vacuum is
added along z.

**Grafted Ni sites.**  ``species="Ni"`` places a Ni²⁺ bonded to surface O,
charge-balanced by two OH⁻ on nearby surface cations; ``species="NiOH"``
places [Ni(OH)]⁺ with one compensating OH⁻.  This is the usual model for an
isolated cation grafted on a partly hydroxylated oxide,
(≡M-O)₂Ni + 2 ≡M-OH, and parallels the zeolite rule where framework Al
supplies the negative charge.  ``compensation="none"`` instead leaves a bare
Ni adatom, whose oxidation state is then set by the support (a reducible
oxide such as CeO₂ or TiO₂ can take the electrons).

Lattice constants are experimental; for production DFT, pass your own
(e.g. PBE+U-optimised) values through ``a``/``c`` so the slab is not strained.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atom, Atoms
from ase.build import bulk as ase_bulk
from ase.build import surface
from ase.constraints import FixAtoms
from ase.spacegroup import crystal

from .geometry import any_perpendicular, open_direction, unit

# Per-atom tags used by the oxide tools (host atoms keep tag 0).
TAG_HOST, TAG_METAL, TAG_LIGAND, TAG_COMPENSATING_OH, TAG_ADSORBATE = 0, 1, 2, 3, 4

OXIDES: dict[str, dict] = {
    "MgO": {"kind": "rocksalt", "a": 4.212, "miller": (1, 0, 0), "min_thickness": 6.0},
    "NiO": {"kind": "rocksalt", "a": 4.177, "miller": (1, 0, 0), "min_thickness": 6.0, "afm": True},
    "CeO2": {"kind": "fluorite", "a": 5.411, "miller": (1, 1, 1), "min_thickness": 7.0},
    "ZrO2": {"kind": "fluorite", "a": 5.07, "miller": (1, 1, 1), "min_thickness": 7.0},
    "TiO2": {"kind": "rutile", "a": 4.594, "c": 2.959, "u": 0.3048, "miller": (1, 1, 0), "min_thickness": 8.0},
    "Al2O3": {"kind": "corundum", "a": 4.759, "c": 12.991, "z_al": 0.3523, "x_o": 0.3064, "miller": (0, 0, 1),
              "min_thickness": 6.0},
}

# Formal charges, used only when a bulk has more than one cation species
# (for a binary oxide the cation charge follows from the stoichiometry).
FORMAL_CHARGE = {
    "O": -2, "H": 1, "Li": 1, "Na": 1, "K": 1, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Ni": 2, "Co": 2,
    "Cu": 2, "Mn": 2, "Fe": 3, "Al": 3, "Ga": 3, "In": 3, "Sc": 3, "Y": 3, "La": 3, "Cr": 3, "Ti": 4, "Zr": 4,
    "Hf": 4, "Ce": 4, "Si": 4, "Sn": 4, "Ge": 4, "V": 5, "Nb": 5, "Ta": 5, "Mo": 6, "W": 6,
}

# Metal-O(H) bond lengths for terminal hydroxyls on surface cations (Å).
M_OH_BOND = {"Mg": 2.00, "Ni": 1.95, "Co": 1.95, "Zn": 1.95, "Ce": 2.20, "Zr": 2.05, "Hf": 2.05, "Ti": 1.85,
             "Al": 1.78, "Ga": 1.85, "Si": 1.65, "Fe": 1.90, "Cu": 1.95, "Ca": 2.25, "Sr": 2.40, "La": 2.30}
NI_O_WINDOW_OXIDE = (1.85, 2.45)  # Å, Ni-O(surface) contacts counted when placing a grafted Ni
NI_OH_O = 1.80
O_H = 0.97
PLANE_TOL = 0.25                  # Å, atoms closer than this in z belong to one layer


@dataclass
class OxideSlab:
    atoms: Atoms
    name: str
    miller: tuple[int, int, int]
    layers: list[dict]
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        info = self.atoms.info
        return {
            "name": self.name,
            "formula": self.atoms.get_chemical_formula(),
            "natoms": len(self.atoms),
            "miller": list(self.miller),
            "n_layers": len(self.layers),
            "layers_bottom_to_top": [layer["composition"] for layer in self.layers],
            "termination_top": self.layers[-1]["composition"],
            "thickness_A": info.get("gal_thickness"),
            "vacuum_A": info.get("gal_vacuum"),
            "surface_cell_A": [round(float(x), 3) for x in self.atoms.cell.lengths()[:2]],
            "n_fixed": len(fixed_indices(self.atoms)),
            "antiferromagnetic": bool(info.get("gal_afm", False)),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# bulk crystals
# ---------------------------------------------------------------------------
def oxide_bulk(name: str, a: float | None = None, c: float | None = None) -> Atoms:
    """Bulk crystal of a built-in oxide (primitive cell where that keeps surface cells small)."""
    if name not in OXIDES:
        raise ValueError(f"unknown oxide {name!r}; built in: {sorted(OXIDES)} (or pass a bulk CIF path)")
    spec = OXIDES[name]
    a = a or spec["a"]
    cation = name.replace("O2", "").replace("2O3", "").replace("O", "")
    if spec["kind"] == "rocksalt":
        return ase_bulk(f"{cation}O", "rocksalt", a=a)
    if spec["kind"] == "fluorite":
        return ase_bulk(f"{cation}O2", "fluorite", a=a)
    if spec["kind"] == "rutile":
        c = c or spec["c"]
        return crystal([cation, "O"], basis=[(0, 0, 0), (spec["u"], spec["u"], 0)], spacegroup=136,
                       cellpar=[a, a, c, 90, 90, 90])
    if spec["kind"] == "corundum":
        c = c or spec["c"]
        return crystal([cation, "O"], basis=[(0, 0, spec["z_al"]), (spec["x_o"], 0, 0.25)], spacegroup=167,
                       cellpar=[a, a, c, 90, 90, 120])
    raise ValueError(f"no builder for structure type {spec['kind']}")


def _miller_for_bulk(name: str, miller: tuple[int, int, int]) -> tuple[int, int, int]:
    """Convert conventional (cubic) Miller indices to the primitive-cell basis ASE builds for fcc oxides."""
    if OXIDES.get(name, {}).get("kind") not in ("rocksalt", "fluorite"):
        return tuple(miller)
    h, k, l = miller
    # primitive fcc vectors a1=(0,1/2,1/2), a2=(1/2,0,1/2), a3=(1/2,1/2,0): h_i = a_i . n (times 2)
    p = (k + l, h + l, h + k)
    g = math.gcd(math.gcd(abs(p[0]), abs(p[1])), abs(p[2])) or 1
    return tuple(x // g for x in p)


def formal_charges(atoms: Atoms) -> np.ndarray:
    """Formal charge per atom: from stoichiometry for a binary oxide, else from ``FORMAL_CHARGE``."""
    symbols = atoms.get_chemical_symbols()
    cations = sorted(set(symbols) - {"O"})
    table = dict(FORMAL_CHARGE)
    if len(cations) == 1 and "O" in symbols:
        n_o = symbols.count("O")
        n_c = symbols.count(cations[0])
        table[cations[0]] = 2 * n_o / n_c
    missing = [s for s in set(symbols) if s not in table]
    if missing:
        raise ValueError(f"no formal charge known for {missing}")
    return np.array([table[s] for s in symbols], dtype=float)


# ---------------------------------------------------------------------------
# slabs
# ---------------------------------------------------------------------------
def atomic_layers(atoms: Atoms, tol: float = PLANE_TOL) -> list[list[int]]:
    """Group atoms into layers along z (sorted bottom to top)."""
    z = atoms.positions[:, 2]
    layers: list[list[int]] = []
    for i in np.argsort(z):
        if layers and z[i] - z[layers[-1][-1]] < tol:
            layers[-1].append(int(i))
        else:
            layers.append([int(i)])
    return layers


def _composition(symbols: list[str], indices: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in indices:
        out[symbols[i]] = out.get(symbols[i], 0) + 1
    return dict(sorted(out.items()))


def _is_stoichiometric(counts: dict[str, int], ratio: dict[str, int]) -> bool:
    if set(counts) != set(ratio):
        return False
    first = next(iter(ratio))
    scale = counts[first] / ratio[first]
    return all(abs(counts[s] - scale * ratio[s]) < 1e-9 for s in ratio) and scale > 0


def _reduced_ratio(symbols: list[str]) -> dict[str, int]:
    counts = _composition(symbols, list(range(len(symbols))))
    g = 0
    for n in counts.values():
        g = math.gcd(g, n)
    return {s: n // g for s, n in counts.items()}


def _choose_window(layers: list[list[int]], symbols: list[str], z: np.ndarray, charges: np.ndarray,
                   ratio: dict[str, int], min_thickness: float) -> tuple[int, int, bool]:
    """Pick (first, last, symmetric) layer indices of the thinnest stoichiometric nonpolar stack."""
    comps = [_composition(symbols, layer) for layer in layers]
    zs = [float(np.mean(z[layer])) for layer in layers]
    qs = [float(charges[layer].sum()) for layer in layers]
    best = None
    fallback = None
    for i in range(len(layers)):
        total: dict[str, int] = {}
        for j in range(i, len(layers)):
            for s, n in comps[j].items():
                total[s] = total.get(s, 0) + n
            thickness = zs[j] - zs[i]
            if thickness < min_thickness - 1e-6 or not _is_stoichiometric(total, ratio):
                continue
            mid = 0.5 * (zs[i] + zs[j])
            dipole = abs(sum(q * (zz - mid) for q, zz in zip(qs[i:j + 1], zs[i:j + 1])))
            symmetric = comps[i:j + 1] == comps[i:j + 1][::-1] and dipole < 1e-6
            if symmetric:
                key = (round(thickness, 3), i)
                if best is None or key < best[0]:
                    best = (key, i, j)
            elif fallback is None or (dipole, thickness) < fallback[0]:
                fallback = ((dipole, thickness), i, j)
            break  # the thinnest stoichiometric stack starting at layer i has been seen
    if best is not None:
        return best[1], best[2], True
    if fallback is not None:
        return fallback[1], fallback[2], False
    raise ValueError("no stoichiometric stack of layers found; give a larger min_thickness or another surface")


def build_oxide_slab(oxide: str | Path, miller: tuple[int, int, int] | None = None,
                     min_thickness: float | None = None, vacuum: float = 15.0, supercell: tuple[int, int] | None = None,
                     min_surface_length: float = 10.0, fix_fraction: float = 0.5, a: float | None = None,
                     c: float | None = None) -> OxideSlab:
    """Build a stoichiometric, nonpolar oxide slab with vacuum along z.

    ``oxide`` is a built-in name (``OXIDES``) or the path of a bulk structure
    file (then ``miller`` is in that cell's basis).  ``supercell`` repeats the
    surface cell; by default each in-plane length reaches ``min_surface_length``.
    Atoms in the bottom ``fix_fraction`` of the stoichiometric repeat units
    (whole trilayers on fluorite (111)) are fixed.
    """
    notes: list[str] = []
    if isinstance(oxide, Path) or (isinstance(oxide, str) and oxide not in OXIDES):
        from ase.io import read

        path = Path(oxide)
        if not path.exists():
            raise ValueError(f"{oxide!r} is neither a built-in oxide ({sorted(OXIDES)}) nor an existing file")
        bulk_atoms = read(path)
        name = path.stem
        if miller is None:
            raise ValueError("give miller indices for a bulk read from a file")
        bulk_miller = tuple(miller)
        spec: dict = {}
    else:
        name = str(oxide)
        spec = OXIDES[name]
        bulk_atoms = oxide_bulk(name, a=a, c=c)
        miller = tuple(miller or spec["miller"])
        bulk_miller = _miller_for_bulk(name, miller)
    min_thickness = float(min_thickness if min_thickness is not None else spec.get("min_thickness", 7.0))
    ratio = _reduced_ratio(bulk_atoms.get_chemical_symbols())

    # cut a thick slab, then keep the thinnest stoichiometric, nonpolar window of layers
    for n_layers in range(3, 40):
        thick = surface(bulk_atoms, bulk_miller, layers=n_layers, vacuum=None, periodic=False)
        if np.ptp(thick.positions[:, 2]) >= min_thickness + 8.0:
            break
    charges = formal_charges(bulk_atoms)
    charge_of = dict(zip(bulk_atoms.get_chemical_symbols(), charges))
    symbols = thick.get_chemical_symbols()
    q = np.array([charge_of[s] for s in symbols])
    layers = atomic_layers(thick)
    first, last, symmetric = _choose_window(layers, symbols, thick.positions[:, 2], q, ratio, min_thickness)
    if not symmetric:
        notes.append("no mirror-symmetric stoichiometric stack exists for this surface: the slab is polar; "
                     "use dipole correction and treat surface energies with care")
    keep = sorted(i for layer in layers[first:last + 1] for i in layer)
    slab = thick[keep]

    # vacuum along z, surface vectors in the xy plane
    zmin, zmax = slab.positions[:, 2].min(), slab.positions[:, 2].max()
    thickness = float(zmax - zmin)
    cell = slab.cell.array.copy()
    cell[2] = [0.0, 0.0, thickness + vacuum]
    slab.set_cell(cell, scale_atoms=False)
    slab.positions[:, 2] += vacuum / 2.0 - zmin
    slab.pbc = (True, True, True)

    afm = bool(spec.get("afm"))
    if supercell is None:
        lengths = slab.cell.lengths()[:2]
        reps = [max(1, math.ceil(min_surface_length / L - 1e-9)) for L in lengths]
        if afm:
            reps = [r + (r % 2) for r in reps]  # AFM order needs an even repeat of the primitive surface cell
        supercell = tuple(reps)
    slab = slab.repeat((supercell[0], supercell[1], 1))
    slab.wrap()
    slab.set_tags(np.zeros(len(slab), dtype=int))

    if afm:
        _set_afm_111(slab, a or spec["a"])

    layers_final = atomic_layers(slab)
    units = stoichiometric_units(layers_final, slab.get_chemical_symbols(), ratio)
    if units is None:  # no clean repeat unit (unusual cut): fall back to counting atomic layers
        units = [[k] for k in range(len(layers_final))]
        notes.append("slab has no stoichiometric repeat unit; the fixed region is counted in atomic layers")
    n_fix = int(math.floor(fix_fraction * len(units)))
    fixed = sorted(i for unit_ in units[:n_fix] for k in unit_ for i in layers_final[k])
    if fixed:
        slab.set_constraint(FixAtoms(indices=fixed))

    layer_info = []
    final_symbols = slab.get_chemical_symbols()
    for layer in layers_final:
        layer_info.append({"z_A": round(float(np.mean(slab.positions[layer, 2])), 3),
                           "composition": _composition(final_symbols, layer)})
    slab.info.update({
        "gal_host": "oxide", "gal_oxide": name, "gal_miller": " ".join(str(x) for x in miller),
        "gal_ratio": " ".join(f"{s}{n}" for s, n in ratio.items()), "gal_thickness": round(thickness, 3),
        "gal_vacuum": round(float(vacuum), 3), "gal_afm": afm, "gal_symmetric": symmetric,
    })
    return OxideSlab(slab, name, tuple(miller), layer_info, notes)


def stoichiometric_units(layers: list[list[int]], symbols: list[str],
                         ratio: dict[str, int]) -> list[list[int]] | None:
    """Split layers (bottom to top) into the smallest consecutive stoichiometric groups.

    These are the slab's repeat units: one O-Ce-O trilayer on fluorite (111),
    one O / Ti2O2 / O trilayer on rutile (110), one mixed layer on rocksalt
    (100).  Fixing whole units keeps a frozen bulk region that is itself
    neutral and stoichiometric.  Returns None if the layers cannot be split
    this way.
    """
    units: list[list[int]] = []
    current: list[int] = []
    total: dict[str, int] = {}
    for k, layer in enumerate(layers):
        current.append(k)
        for i in layer:
            total[symbols[i]] = total.get(symbols[i], 0) + 1
        if _is_stoichiometric(total, ratio):
            units.append(current)
            current, total = [], {}
    if current or not units:
        return None
    return units


def _set_afm_111(slab: Atoms, a: float) -> None:
    """Antiferromagnetic AFM-II order of rocksalt (NiO): ferromagnetic {111} planes, alternating in sign.

    The cubic axes are read from the Ni-O bonds (in rocksalt they point along
    <100>), so this works whatever surface the slab was cut along.  Every
    next-nearest Ni pair (Ni-O-Ni at 180 degrees) ends up antiparallel.
    """
    from ase.geometry import find_mic

    symbols = np.array(slab.get_chemical_symbols())
    metal = np.where(symbols != "O")[0]
    oxygen = np.where(symbols == "O")[0]
    half = a / 2.0
    axes = None
    for m in metal:  # a fully coordinated metal (not in a surface layer) gives three bond axes
        vectors, lengths = find_mic(slab.positions[oxygen] - slab.positions[m], slab.cell, slab.pbc)
        bonds = vectors[np.abs(lengths - half) < 0.25 * half]
        if len(bonds) == 6:
            e1 = bonds[0] / np.linalg.norm(bonds[0])
            e2 = next(b / np.linalg.norm(b) for b in bonds if abs(np.dot(b, e1)) < 0.2 * half)
            axes = np.array([e1, e2, np.cross(e1, e2)])
            break
    if axes is None:
        raise ValueError("cannot find the cubic axes of the rocksalt slab (no six-coordinated metal)")
    ref = slab.positions[metal[0]]
    vectors, _ = find_mic(slab.positions[metal] - ref, slab.cell, slab.pbc)
    steps = np.rint(vectors @ axes.T / half).astype(int)  # simple-cubic lattice coordinates, sum is even
    plane = steps.sum(axis=1) // 2                          # index of the {111} plane
    moments = np.zeros(len(slab))
    moments[metal] = np.where(plane % 2 == 0, 2.0, -2.0)
    slab.set_initial_magnetic_moments(moments)


def fixed_indices(atoms: Atoms) -> list[int]:
    """Indices fixed by FixAtoms constraints."""
    out: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            out.update(int(i) for i in constraint.get_indices())
    return sorted(out)


def is_oxide_host(atoms: Atoms) -> bool:
    return atoms.info.get("gal_host") == "oxide"


def host_indices(atoms: Atoms) -> list[int]:
    tags = atoms.get_tags()
    return [i for i in range(len(atoms)) if tags[i] == TAG_HOST]


def slab_metrics(atoms: Atoms) -> dict:
    """Stoichiometry, dipole and vacuum of the host slab (atoms with tag 0)."""
    host = host_indices(atoms)
    symbols = atoms.get_chemical_symbols()
    host_symbols = [symbols[i] for i in host]
    ratio_text = atoms.info.get("gal_ratio", "")
    ratio = {}
    for token in str(ratio_text).split():
        element = "".join(ch for ch in token if ch.isalpha())
        ratio[element] = int("".join(ch for ch in token if ch.isdigit()) or 1)
    counts = _composition(host_symbols, list(range(len(host_symbols))))
    z = atoms.positions[:, 2]
    zh = z[host]
    q = formal_charges(Atoms(host_symbols))
    area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    dipole = float(np.sum(q * (zh - 0.5 * (zh.min() + zh.max())))) / area
    extent = float(z.max() - z.min())
    return {
        "host_composition": counts,
        "stoichiometric": bool(ratio) and _is_stoichiometric(counts, ratio),
        "host_dipole_e_per_A": round(dipole, 4),
        "vacuum_gap_A": round(float(atoms.cell.lengths()[2]) - extent, 3),
        "z_top_host_A": round(float(zh.max()), 3),
        "z_bottom_host_A": round(float(zh.min()), 3),
        "n_fixed": len(fixed_indices(atoms)),
    }


# ---------------------------------------------------------------------------
# grafted Ni sites
# ---------------------------------------------------------------------------
@dataclass
class OxideSiteCandidate:
    atoms: Atoms
    species: str                       # "Ni2+" | "NiOH+" | "Ni adatom"
    ni_index: int
    coordinating_o: list[int]
    ni_o_distances: list[float]
    compensating_oh_on: list[int]      # host cation indices carrying an OH
    site_label: str
    notes: list[str] = field(default_factory=list)

    def info(self) -> dict:
        return {
            "species": self.species,
            "host": "oxide",
            "site": self.site_label,
            "ni_index": self.ni_index,
            "n_surface_O_coordination": len(self.coordinating_o),
            "ni_O_distances_A": [round(d, 3) for d in self.ni_o_distances],
            "compensating_OH_on_cations": self.compensating_oh_on,
            "formula": self.atoms.get_chemical_formula(),
            "notes": self.notes,
        }


def _surface_grid(atoms: Atoms, spacing: float, heights: np.ndarray, z_top: float) -> np.ndarray:
    cell = atoms.cell.array
    n1 = max(1, int(np.ceil(np.linalg.norm(cell[0]) / spacing)))
    n2 = max(1, int(np.ceil(np.linalg.norm(cell[1]) / spacing)))
    f1, f2 = np.meshgrid(np.arange(n1) / n1, np.arange(n2) / n2, indexing="ij")
    xy = f1.reshape(-1, 1) * cell[0] + f2.reshape(-1, 1) * cell[1]
    points = np.concatenate([np.column_stack([xy[:, 0], xy[:, 1], np.full(len(xy), z_top + h)]) for h in heights])
    return points


def _images(atoms: Atoms, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Positions of ``indices`` replicated over the 3x3 in-plane neighbourhood, with their atom index."""
    cell = atoms.cell.array
    positions, owners = [], []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shift = i * cell[0] + j * cell[1]
            positions.append(atoms.positions[indices] + shift)
            owners.append(np.asarray(indices))
    return np.concatenate(positions), np.concatenate(owners)


def find_grafting_sites(atoms: Atoms, max_sites: int = 4, spacing: float = 0.2, min_o: int = 2,
                        window: tuple[float, float] = NI_O_WINDOW_OXIDE, cation_min: float = 2.4) -> list[dict]:
    """Distinct positions above the top surface where a Ni can bind ``min_o`` or more surface O.

    Each site keeps ≥ ``window[0]`` from every O, ≥ ``cation_min`` from every
    host cation and ≥ 2.0 Å from anything else.  Points are scored by the
    number of O in ``window`` and how close those bonds are to 2.0 Å, then
    grouped by their local environment so each distinct site type is
    returned once (best point first).
    """
    symbols = np.array(atoms.get_chemical_symbols())
    tags = atoms.get_tags()
    host = np.array(host_indices(atoms))
    z_top = float(atoms.positions[host, 2].max())
    near_top = [int(i) for i in range(len(atoms)) if atoms.positions[i, 2] > z_top - 4.0]
    pos, owner = _images(atoms, near_top)
    is_o = (symbols[owner] == "O") & (tags[owner] == TAG_HOST)
    is_cation = (symbols[owner] != "O") & (tags[owner] == TAG_HOST)
    is_other = tags[owner] != TAG_HOST
    grid = _surface_grid(atoms, spacing, np.arange(0.3, 2.61, 0.1), z_top)
    sites: dict[tuple, dict] = {}
    for chunk in np.array_split(grid, max(1, len(grid) // 4000)):
        d = np.linalg.norm(chunk[:, None, :] - pos[None, :, :], axis=2)
        ok = d[:, is_o].min(axis=1) >= window[0]
        ok &= d[:, is_cation].min(axis=1) >= cation_min
        if is_other.any():
            ok &= d[:, is_other].min(axis=1) >= 2.0
        in_window = (d[:, is_o] >= window[0]) & (d[:, is_o] <= window[1])
        count = in_window.sum(axis=1)
        ok &= count >= min_o
        for k in np.where(ok)[0]:
            dist_o = np.sort(d[k, is_o][in_window[k]])
            cation_d = d[k, is_cation]
            # more O at ~2.0 Å is better; a host cation closer than 2.8 Å (cation-cation repulsion) is worse
            score = count[k] * 10.0 - float(np.abs(dist_o - 2.0).sum()) - 4.0 * max(0.0, 2.8 - float(cation_d.min()))
            nearest_cation = int(owner[is_cation][np.argmin(cation_d)])
            key = (int(count[k]), tuple(np.round(dist_o, 1)), round(float(cation_d.min()), 1),
                   symbols[nearest_cation])
            if key not in sites or score > sites[key]["score"]:
                contacts = owner[is_o][in_window[k]]
                sites[key] = {"position": chunk[k].copy(), "score": score, "n_O": int(count[k]),
                              "O": [int(i) for i in contacts], "O_distances": [float(x) for x in dist_o],
                              "nearest_cation": symbols[nearest_cation],
                              "nearest_cation_A": float(cation_d.min())}
    # merge site types that differ only by grid noise: keep the best per (n_O, nearest cation species)
    ranked = sorted(sites.values(), key=lambda s: -s["score"])
    chosen: list[dict] = []
    for site in ranked:
        if any(site["n_O"] == c["n_O"] and site["nearest_cation"] == c["nearest_cation"]
               and abs(site["nearest_cation_A"] - c["nearest_cation_A"]) < 0.25
               and abs(np.mean(site["O_distances"]) - np.mean(c["O_distances"])) < 0.1 for c in chosen):
            continue
        chosen.append(site)
        if len(chosen) >= max_sites:
            break
    for site in chosen:
        site["label"] = f"{site['n_O']}-fold O, nearest {site['nearest_cation']} {site['nearest_cation_A']:.2f} A"
    return chosen


def _place_compensating_oh(atoms: Atoms, n: int, near: np.ndarray) -> list[int]:
    """Put ``n`` OH⁻ atop surface cations 3-7.5 Å from ``near``, at least 3 Å apart; returns cation indices.

    Each OH sits straight above its cation (M-O from ``M_OH_BOND``, O-H up);
    cations whose OH would come within 2.2 Å of another atom are skipped.
    """
    if n == 0:
        return []
    symbols = atoms.get_chemical_symbols()
    host = host_indices(atoms)
    z_top = float(atoms.positions[host, 2].max())
    cations = [i for i in host if symbols[i] != "O" and atoms.positions[i, 2] > z_top - 1.6]
    if not cations:
        raise ValueError("no surface cation can carry a compensating OH")

    def oh_positions(cation: int) -> tuple[np.ndarray, np.ndarray]:
        bond = M_OH_BOND.get(symbols[cation], 1.95)
        o = atoms.positions[cation] + np.array([0.0, 0.0, bond])
        return o, o + np.array([0.0, 0.0, O_H])

    cell = atoms.cell.array

    def mic_xy(v: np.ndarray) -> np.ndarray:
        frac = np.linalg.solve(cell.T, v)
        frac[:2] -= np.round(frac[:2])
        return cell.T @ frac

    candidates = []
    for cation in cations:
        o, h = oh_positions(cation)
        d_near = float(np.linalg.norm(mic_xy(o - near)))
        if not 3.0 <= d_near <= 7.5:
            continue
        clear = min(float(np.linalg.norm(mic_xy(atoms.positions[j] - o)))
                    for j in range(len(atoms)) if j != cation)
        if clear < 2.2:
            continue
        candidates.append((cation, o, h, d_near, clear))
    if len(candidates) < n:
        raise ValueError(f"only {len(candidates)} surface cations can take a compensating OH near this site")
    best = None
    from itertools import combinations

    for combo in combinations(candidates, n):
        sep = min((float(np.linalg.norm(mic_xy(a[1] - b[1]))) for a, b in combinations(combo, 2)), default=9.9)
        if sep < 3.0:
            continue
        score = -sum(abs(c[3] - 4.5) for c in combo) + 0.5 * min(sep, 6.0) + 0.2 * sum(min(c[4], 3.5) for c in combo)
        if best is None or score > best[0]:
            best = (score, combo)
    if best is None:
        raise ValueError("compensating OH groups would sit closer than 3 Å to each other")
    used = []
    for cation, o, h, _, _ in best[1]:
        atoms.append(Atom("O", o, tag=TAG_COMPENSATING_OH))
        atoms.append(Atom("H", h, tag=TAG_COMPENSATING_OH))
        used.append(int(cation))
    return used


def generate_oxide_ni_sites(slab: Atoms, species: str = "Ni", max_candidates: int = 3,
                            compensation: str = "hydroxyl") -> list[OxideSiteCandidate]:
    """Grafted Ni²⁺ (``"Ni"``) or [Ni(OH)]⁺ (``"NiOH"``) sites on the top surface of an oxide slab."""
    if not is_oxide_host(slab):
        raise ValueError("expected an oxide slab built by build_oxide_slab")
    if species not in ("Ni", "NiOH"):
        raise ValueError("species must be 'Ni' (Ni2+) or 'NiOH' ([NiOH]+)")
    if compensation not in ("hydroxyl", "none"):
        raise ValueError("compensation must be 'hydroxyl' or 'none'")
    if (slab.get_tags() != TAG_HOST).any():
        raise ValueError("pass the bare slab; Ni and compensating OH are placed by this function")
    sites = find_grafting_sites(slab, max_sites=max_candidates)
    loose = False
    if not sites:
        # e.g. rocksalt (100): the only two-O site is the hollow, as close to two cations as to two O
        sites = find_grafting_sites(slab, max_sites=1, window=(1.85, 2.60), cation_min=2.2)
        loose = True
    if not sites:
        raise ValueError("no position above the surface binds a Ni to two surface O without clashing")
    out: list[OxideSiteCandidate] = []
    errors: list[str] = []
    for site in sites:
        atoms = slab.copy()
        has_moments = bool(np.any(atoms.get_initial_magnetic_moments()))
        atoms.append(Atom("Ni", site["position"], tag=TAG_METAL, magmom=2.0 if has_moments else 0.0))
        ni = len(atoms) - 1
        notes: list[str] = []
        label = "Ni2+" if species == "Ni" else "NiOH+"
        try:
            if species == "NiOH":
                # tilt the OH 40-60 degrees off the normal so a molecule can bind cis to it
                direction, _ = open_direction(atoms, ni, probe_lengths=(NI_OH_O, NI_OH_O + O_H),
                                              cone=(np.array([0.0, 0.0, 1.0]), 0.5, 0.77))
                o_pos = atoms.positions[ni] + NI_OH_O * direction
                tilt = np.radians(60.0)
                side = any_perpendicular(direction)
                h_dir = unit(np.cos(tilt) * direction + np.sin(tilt) * side)
                if h_dir[2] < 0:
                    h_dir = unit(np.cos(tilt) * direction - np.sin(tilt) * side)
                atoms.append(Atom("O", o_pos, tag=TAG_LIGAND))
                atoms.append(Atom("H", o_pos + O_H * h_dir, tag=TAG_LIGAND))
            n_oh = (2 if species == "Ni" else 1) if compensation == "hydroxyl" else 0
            used = _place_compensating_oh(atoms, n_oh, atoms.positions[ni])
        except ValueError as exc:
            errors.append(f"{site['label']}: {exc}")
            continue
        if loose:
            notes.append("no site binds two surface O at normal distances without crowding a surface cation; "
                         "this starting geometry is a compromise (Ni-O and Ni-cation both ~2.3 A) and relaxation "
                         "may move the Ni a long way; on this surface a substitutional Ni site may be more realistic")
        if compensation == "none":
            label = "Ni adatom" if species == "Ni" else "NiOH adatom"
            notes.append("no compensating OH: the Ni oxidation state is set by the support (check magnetisation)")
        atoms.info["gal_compensation"] = compensation
        atoms.wrap()
        out.append(OxideSiteCandidate(atoms, label, ni, site["O"], site["O_distances"], used, site["label"], notes))
    if not out:
        raise ValueError("no site could be built: " + "; ".join(errors[:4]))
    return out
