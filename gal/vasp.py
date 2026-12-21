"""VASP inputs that mirror the Quantum ESPRESSO settings of the same structure.

``write_vasp_job`` takes the QE configuration that :class:`gal.qe.QEInputBuilder`
produces for a structure and translates it, so both codes describe the same
calculation:

==========================  =============================================
QE                          VASP
==========================  =============================================
nspin = 2 / 1               ISPIN = 2 / 1
tot_magnetization           NUPDOWN
starting magnetisation      MAGMOM (per atom; ±2 μB for AFM Ni, 2 μB for Ni)
HUBBARD U (ortho-atomic)    LDAU, LDAUTYPE = 2, LDAUL/LDAUU/LDAUJ (Dudarev)
vdw_corr = grimme-d3        IVDW = 11 (D3, zero damping, as in QE)
dipole correction (z)       LDIPOL = .TRUE., IDIPOL = 3
fixed atoms (0 0 0)         Selective dynamics, F F F
k-point mesh                KPOINTS, Gamma-centred, same mesh
==========================  =============================================

The plane-wave cutoff is VASP's own (ENCUT, default 520 eV), not a conversion of
the QE cutoffs.  POTCAR files are licensed and not shipped: set ``VASP_PP_PATH``
(folder containing ``potpaw_PBE``) and POTCAR is assembled from
``POTCAR_CHOICE``; otherwise ``POTCAR.spec`` lists the files to concatenate.
Materials Project's U values were fitted with these VASP PAW potentials, so on
the VASP side they are used as intended.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import write

from .qe.hubbard import element_of

# VASP-recommended PBE PAW potentials (as used by Materials Project for these elements)
POTCAR_CHOICE = {
    "H": "H", "C": "C", "N": "N", "O": "O", "F": "F", "Mg": "Mg_pv", "Al": "Al", "Si": "Si", "P": "P", "S": "S",
    "Ca": "Ca_sv", "Ti": "Ti_pv", "V": "V_pv", "Cr": "Cr_pv", "Mn": "Mn_pv", "Fe": "Fe_pv", "Co": "Co", "Ni": "Ni_pv",
    "Cu": "Cu_pv", "Zn": "Zn", "Ga": "Ga_d", "Zr": "Zr_sv", "Mo": "Mo_pv", "Ce": "Ce", "W": "W_pv", "La": "La",
}
LDAUL = {"3d": 2, "4d": 2, "5d": 2, "4f": 3}

DEFAULT_INCAR = {
    "PREC": "Accurate", "ENCUT": 520, "GGA": "PE", "IVDW": 11, "ISMEAR": 0, "SIGMA": 0.05, "EDIFF": 1e-6,
    "EDIFFG": -0.03, "NELM": 200, "IBRION": 2, "NSW": 300, "ISIF": 2, "LREAL": "Auto", "LWAVE": ".FALSE.",
    "LCHARG": ".FALSE.",
}


def _format(value: Any) -> str:
    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    return str(value)


def _compress(values: list[float]) -> str:
    """'4*0.0 2*2.0' style run-length encoding for INCAR lists."""
    out, run, last = [], 0, None
    for v in values:
        if last is not None and abs(v - last) < 1e-9:
            run += 1
            continue
        if last is not None:
            out.append(f"{run}*{last:g}")
        last, run = v, 1
    if last is not None:
        out.append(f"{run}*{last:g}")
    return " ".join(out)


def vasp_incar(atoms: Atoms, qe_config: dict, overrides: dict | None = None) -> dict:
    """INCAR tags for ``atoms`` (already in POSCAR order) from a QE builder configuration."""
    qe = qe_config.get("qe", {})
    incar = dict(DEFAULT_INCAR)
    symbols = atoms.get_chemical_symbols()
    species = list(dict.fromkeys(symbols))
    spin = int(qe.get("nspin", 1)) == 2
    incar["ISPIN"] = 2 if spin else 1
    if spin:
        moments = atoms.get_initial_magnetic_moments() if atoms.has("initial_magmoms") else np.zeros(len(atoms))
        if not np.any(moments):
            moments = np.array([2.0 if s == "Ni" else 0.0 for s in symbols])
        incar["MAGMOM"] = _compress([float(m) for m in moments])
        if qe.get("tot_magnetization") is not None:
            incar["NUPDOWN"] = qe["tot_magnetization"]
    hubbard = (qe_config.get("hubbard") or {}).get("U") or {}
    if hubbard:
        u_by_element: dict[str, tuple[int, float]] = {}
        for label_manifold, value in hubbard.items():
            label, manifold = label_manifold.rsplit("-", 1)
            u_by_element[element_of(label)] = (LDAUL.get(manifold, 2), float(value))
        incar.update({
            "LDAU": True, "LDAUTYPE": 2,
            "LDAUL": " ".join(str(u_by_element.get(s, (-1, 0.0))[0]) for s in species),
            "LDAUU": " ".join(f"{u_by_element.get(s, (-1, 0.0))[1]:g}" for s in species),
            "LDAUJ": " ".join("0" for _ in species),
            "LMAXMIX": 6 if any(l == 3 for l, _ in u_by_element.values()) else 4,
            "LASPH": True,
        })
    if qe.get("dipfield") or qe.get("tefield"):
        incar.update({"LDIPOL": True, "IDIPOL": 3})
    if qe.get("vdw_corr") is None:
        incar.pop("IVDW")
    if overrides:
        incar.update(overrides)
    return incar


def write_vasp_job(atoms: Atoms, job_dir: str | Path, qe_config: dict, metadata: dict | None = None,
                   slurm: dict | None = None, incar_overrides: dict | None = None,
                   executable: str = "vasp_std") -> Path:
    """Write POSCAR, INCAR, KPOINTS, POTCAR (or POTCAR.spec), submit.sh and metadata.json; returns the folder."""
    job_dir = Path(job_dir)
    base, suffix = job_dir, 2
    while job_dir.exists():
        job_dir = base.with_name(f"{base.name}_{suffix}")
        suffix += 1
    job_dir.mkdir(parents=True)

    order = np.argsort(atoms.get_chemical_symbols(), kind="stable")  # VASP needs species in blocks
    ordered = atoms[order]
    ordered.calc = None
    write(job_dir / "POSCAR", ordered, format="vasp", direct=True, sort=False)
    incar = vasp_incar(ordered, qe_config, incar_overrides)
    incar = {"SYSTEM": job_dir.name, **incar}
    (job_dir / "INCAR").write_text("".join(f"{k} = {_format(v)}\n" for k, v in incar.items()))
    k1, k2, k3 = (qe_config.get("kpoints") or {}).get("scf", [1, 1, 1])
    (job_dir / "KPOINTS").write_text(f"Gamma-centred mesh\n0\nGamma\n{k1} {k2} {k3}\n0 0 0\n")

    species = list(dict.fromkeys(ordered.get_chemical_symbols()))
    titles = [POTCAR_CHOICE.get(s, s) for s in species]
    root = os.environ.get("VASP_PP_PATH")
    potcar_note = None
    if root and all((Path(root) / "potpaw_PBE" / t / "POTCAR").exists() for t in titles):
        (job_dir / "POTCAR").write_text("".join((Path(root) / "potpaw_PBE" / t / "POTCAR").read_text()
                                                for t in titles))
    else:
        potcar_note = "POTCAR not assembled: set VASP_PP_PATH or concatenate the files in POTCAR.spec"
        (job_dir / "POTCAR.spec").write_text(
            "Concatenate these PBE PAW POTCARs, in this order, into POTCAR:\n" + "\n".join(titles) + "\n")

    slurm = slurm or {}
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job_dir.name}", f"#SBATCH --ntasks={slurm.get('cores', 16)}",
             f"#SBATCH --time={slurm.get('walltime', '24:00:00')}", "#SBATCH --output=vasp.out"]
    if slurm.get("partition"):
        lines.append(f"#SBATCH --partition={slurm['partition']}")
    if slurm.get("account"):
        lines.append(f"#SBATCH --account={slurm['account']}")
    lines += ["", *(f"module load {m}" for m in slurm.get("modules", ())), "", f"srun {executable} > vasp.out"]
    (job_dir / "submit.sh").write_text("\n".join(lines) + "\n")

    data = {"code": "vasp", "formula": atoms.get_chemical_formula(), "potcar": titles, "atom_order": order.tolist(),
            "generated_at": datetime.now(timezone.utc).isoformat(), **(metadata or {})}
    if potcar_note:
        data["potcar_note"] = potcar_note
    (job_dir / "metadata.json").write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    return job_dir
