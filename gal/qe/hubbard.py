"""DFT+U defaults and spin-labelled species for Quantum ESPRESSO.

``MP_U`` are the Materials Project GGA+U values (MPRelaxSet; applied to oxides
and fluorides), the same convention as the data MACE-MP-0 was trained on.
Materials Project applies no U to Ce or Ti; ``LITERATURE_U`` holds common
choices for those (Ce 4f, Ti 3d).  U values are not strictly transferable
between codes and projector choices (Materials Project used VASP PAW
projectors; QE's default here is ``ortho-atomic``), so treat them as a
starting point and keep them consistent within one study.

The ``HUBBARD`` card syntax used here needs Quantum ESPRESSO 7.1 or newer.
"""

from __future__ import annotations

import re

import numpy as np
from ase import Atoms

MP_U = {"Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9, "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2}
LITERATURE_U = {"Ce": 4.5, "Ti": 4.2}
DEFAULT_OXIDE_U = {**MP_U, **LITERATURE_U}

HUBBARD_MANIFOLD = {
    "Ti": "3d", "V": "3d", "Cr": "3d", "Mn": "3d", "Fe": "3d", "Co": "3d", "Ni": "3d", "Cu": "3d", "Zn": "3d",
    "Mo": "4d", "W": "5d", "Ce": "4f",
}


def element_of(label: str) -> str:
    """'Ni2' -> 'Ni'."""
    return re.sub(r"\d+$", "", label)


def species_labels(atoms: Atoms) -> list[str]:
    """Per-atom QE species labels.

    An element whose initial magnetic moments have both signs (e.g. Ni in
    antiferromagnetic NiO) is split into ``<El>1`` (moment ≥ 0) and ``<El>2``
    (moment < 0); every other atom keeps its element symbol.
    """
    symbols = atoms.get_chemical_symbols()
    moments = atoms.get_initial_magnetic_moments() if atoms.has("initial_magmoms") else np.zeros(len(atoms))
    split = {s for s in set(symbols)
             if (moments[[i for i, x in enumerate(symbols) if x == s]] < 0).any()
             and (moments[[i for i, x in enumerate(symbols) if x == s]] > 0).any()}
    return [f"{s}{1 if moments[i] >= 0 else 2}" if s in split else s for i, s in enumerate(symbols)]
