"""High-level builder for QE pw.x calculations."""

from __future__ import annotations

import warnings
from typing import Any

import math

import numpy as np
from ase import Atoms

from .hubbard import HUBBARD_MANIFOLD, element_of, species_labels
from .input import QEInput
from .pseudopotentials import pseudopotential_map


class QEInputBuilder:
    """Build QE input decks from atoms and concise calculation settings."""

    def __init__(
        self,
        pseudo_dir: str = "./pseudo",
        ecutwfc: float = 60,
        ecutrho: float = 480,
        kpts: tuple[int, int, int] = (6, 6, 1),
        xc: str = "PBE",
        pseudopotentials: dict[str, str] | None = None,
        occupations: str = "smearing",
        conv_thr: float = 1.0e-8,
        smearing: str = "mv",
        degauss: float = 0.01,
        vdw_corr: str | None = "grimme-d3",
        nspin: int = 1,
        starting_magnetization: dict[str, float] | None = None,
        tot_charge: float | None = None,
        tot_magnetization: float | None = None,
        hubbard_u: dict[str, float] | None = None,
        hubbard_projector: str = "ortho-atomic",
        dipole_correction: bool = False,
        fix_constrained_atoms: bool = False,
        slab_k_density: float | None = None,
    ) -> None:
        """Settings shared by every deck this builder writes.

        ``tot_magnetization`` (nspin=2 only) fixes the cell's net spin,
        N_up - N_down: 0 for a singlet, 2 for a triplet Ni2+ (d8).
        ``hubbard_u`` (element -> U in eV) adds a ``HUBBARD`` card (QE >= 7.1).
        ``dipole_correction`` adds a sawtooth dipole correction along z, placed
        in the middle of the vacuum.  ``fix_constrained_atoms`` writes
        ``0 0 0`` for atoms fixed by ASE ``FixAtoms``.  ``slab_k_density``
        (Å) sets the in-plane k-mesh to ``ceil(slab_k_density / |a_i|)`` and
        one point along z, instead of ``kpts``.  Elements whose initial
        magnetic moments have both signs are split into two species
        (``Ni1``/``Ni2``) with opposite starting magnetisation.
        """
        self.pseudo_dir = pseudo_dir
        self.ecutwfc = ecutwfc
        self.ecutrho = ecutrho
        self.kpts = tuple(kpts)
        self.xc = xc
        self.pseudopotentials = pseudopotentials or {}
        self.occupations = occupations
        self.conv_thr = conv_thr
        self.smearing = smearing
        self.degauss = degauss
        self.vdw_corr = vdw_corr
        self.nspin = nspin
        self.starting_magnetization = dict(starting_magnetization or {})
        self.tot_charge = tot_charge
        self.tot_magnetization = tot_magnetization
        self.hubbard_u = dict(hubbard_u or {})
        self.hubbard_projector = hubbard_projector
        self.dipole_correction = dipole_correction
        self.fix_constrained_atoms = fix_constrained_atoms
        self.slab_k_density = slab_k_density
        if self.nspin == 2 and not self.starting_magnetization:
            warnings.warn("nspin=2 without starting_magnetization: pw.x will stop unless you set it, e.g. {'Ni': 0.5}", stacklevel=2)

    def configuration(self, atoms: Atoms, prefix: str, calculation: str = "scf") -> dict[str, Any]:
        """Return the canonical configuration dictionary for an input deck."""
        qe: dict[str, Any] = {
            "prefix": prefix,
            "calculation": calculation,
            "pseudo_dir": self.pseudo_dir,
            "ecutwfc": self.ecutwfc,
            "ecutrho": self.ecutrho,
            "occupations": self.occupations,
            "conv_thr": self.conv_thr,
            "smearing": self.smearing,
            "degauss": self.degauss,
            "nspin": self.nspin,
        }
        if self.vdw_corr is not None:
            qe["vdw_corr"] = self.vdw_corr
        labels = species_labels(atoms)
        if labels != atoms.get_chemical_symbols():
            qe["species_labels"] = labels
        if self.nspin == 2:
            moments = atoms.get_initial_magnetic_moments() if atoms.has("initial_magmoms") else np.zeros(len(atoms))
            magnetization = {}
            for label in sorted(set(labels)):
                base = self.starting_magnetization.get(element_of(label), self.starting_magnetization.get(label))
                if base is None:
                    continue
                negative = any(moments[i] < 0 for i, x in enumerate(labels) if x == label)
                magnetization[label] = -abs(base) if negative else base
            qe["starting_magnetization"] = magnetization
        if self.tot_charge is not None:
            qe["tot_charge"] = self.tot_charge
        if self.tot_magnetization is not None and self.nspin == 2:
            qe["tot_magnetization"] = self.tot_magnetization
        if self.fix_constrained_atoms:
            from ase.constraints import FixAtoms

            fixed = sorted({int(i) for c in atoms.constraints if isinstance(c, FixAtoms) for i in c.get_indices()})
            if fixed:
                qe["fixed_atoms"] = fixed
        if self.dipole_correction:
            qe.update({"tefield": True, "dipfield": True, "edir": 3, "eamp": 0.0, "eopreg": 0.05,
                       "emaxpos": round(_vacuum_middle(atoms), 4)})
        kpts = list(self.kpts)
        if self.slab_k_density:
            lengths = atoms.cell.lengths()
            kpts = [max(1, math.ceil(self.slab_k_density / lengths[0] - 1e-9)),
                    max(1, math.ceil(self.slab_k_density / lengths[1] - 1e-9)), 1]
        config = {
            "qe": qe,
            "kpoints": {"scf": kpts},
            "pseudopotentials": pseudopotential_map(atoms.get_chemical_symbols(), self.pseudopotentials),
            "xc": self.xc,
        }
        if self.hubbard_u:
            u_values = {}
            for label in sorted(set(labels)):
                element = element_of(label)
                if element in self.hubbard_u and element in HUBBARD_MANIFOLD:
                    u_values[f"{label}-{HUBBARD_MANIFOLD[element]}"] = self.hubbard_u[element]
            if u_values:
                config["hubbard"] = {"projector": self.hubbard_projector, "U": u_values}
        return config

    def build(self, atoms: Atoms, prefix: str = "adsorption", calculation: str = "scf") -> QEInput:
        """Build a serializable pw.x input object."""
        return QEInput(self.configuration(atoms, prefix, calculation), atoms=atoms)


def _vacuum_middle(atoms: Atoms) -> float:
    """Fractional z of the middle of the largest empty gap along z (for the dipole sawtooth)."""
    c = float(atoms.cell.lengths()[2])
    z = np.sort(np.mod(atoms.get_scaled_positions(wrap=False)[:, 2], 1.0)) * c
    gaps = np.diff(np.concatenate([z, [z[0] + c]]))
    k = int(np.argmax(gaps))
    return float(((z[k] + 0.5 * gaps[k]) % c) / c)
