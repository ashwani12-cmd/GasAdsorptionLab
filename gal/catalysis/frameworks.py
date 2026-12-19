"""Retrieve and load porous framework structures (zeolites and MOFs).

Zeolite frameworks come from the IZA-SC Database of Zeolite Structures
(public domain; cite Baerlocher and McCusker when you use them).  The
official site is tried first; a GitHub mirror of the same IZA CIF files is
used as a fallback for clusters that cannot reach iza-structure.org.
Downloaded files are cached so a framework is fetched only once.

MOFs are loaded from a local CIF (for example a CoRE MOF entry) or from a
URL you supply, because there is no single stable public endpoint for them.
"""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ase import Atoms
from ase.io import read

IZA_URLS = (
    "https://europe.iza-structure.org/IZA-SC/cif/{code}.cif",
    "https://www.iza-structure.org/IZA-SC/cif/{code}.cif",
    # Mirror of the IZA CIF files (Avogadro crystal library).
    "https://raw.githubusercontent.com/OpenChemistry/crystals/master/zeolites/{code}.cif",
)

_CODE = re.compile(r"^-?[A-Z]{3}$")


def default_cache_dir() -> Path:
    """Return the structure cache directory (``$GAL_CACHE`` or ``~/.cache/gal``)."""
    return Path(os.environ.get("GAL_CACHE", Path.home() / ".cache" / "gal")) / "frameworks"


@dataclass
class Framework:
    """A loaded framework structure and where it came from."""

    name: str
    atoms: Atoms
    kind: str  # "zeolite" or "mof"
    source: str
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        symbols = self.atoms.get_chemical_symbols()
        return {
            "name": self.name,
            "kind": self.kind,
            "formula": self.atoms.get_chemical_formula(),
            "natoms": len(self.atoms),
            "n_T_sites": sum(1 for s in symbols if s in ("Si", "Al")),
            "cell_lengths_A": [round(float(x), 3) for x in self.atoms.cell.lengths()],
            "cell_angles_deg": [round(float(x), 2) for x in self.atoms.cell.angles()],
            "source": self.source,
            "notes": self.notes,
        }


def _download(url: str, target: Path, timeout: float) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "GasAdsorptionLab"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URLs
        data = response.read()
    if b"_cell_length_a" not in data:
        raise ValueError(f"{url} did not return a CIF file")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def fetch_zeolite(code: str, cache_dir: str | Path | None = None, timeout: float = 30.0,
                  urls: tuple[str, ...] = IZA_URLS) -> Framework:
    """Return an IZA zeolite framework by its three-letter code (e.g. ``"CHA"``).

    The all-silica framework is returned with its full conventional cell.
    """
    code = code.strip().upper()
    if not _CODE.match(code):
        raise ValueError(f"{code!r} is not an IZA framework type code such as 'CHA' or 'MFI'")
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    target = cache / f"{code}.cif"
    source = f"cache:{target}"
    if not target.exists():
        errors = []
        for template in urls:
            url = template.format(code=code)
            try:
                _download(url, target, timeout)
                source = url
                break
            except (urllib.error.URLError, OSError, ValueError) as exc:
                errors.append(f"{url}: {exc}")
        else:
            raise RuntimeError(
                f"Could not download framework {code}. Tried:\n  " + "\n  ".join(errors)
                + f"\nPlace the CIF at {target} or use load_framework(path)."
            )
    atoms = read(target)
    atoms.pbc = True
    return Framework(name=code, atoms=atoms, kind="zeolite", source=source,
                     notes=["IZA-SC Database of Zeolite Structures (Baerlocher & McCusker)"])


def load_framework(path: str | Path, kind: str | None = None, name: str | None = None) -> Framework:
    """Load a framework from a local structure file (CIF, POSCAR, extxyz, ...)."""
    path = Path(path)
    atoms = read(path)
    atoms.pbc = True
    symbols = set(atoms.get_chemical_symbols())
    if kind is None:
        kind = "zeolite" if symbols <= {"Si", "Al", "O", "H", "P", "Ge", "B", "Ti", "Sn", "Zr"} else "mof"
    return Framework(name=name or path.stem, atoms=atoms, kind=kind, source=str(path))


def fetch_mof(source: str | Path, cache_dir: str | Path | None = None, timeout: float = 60.0) -> Framework:
    """Load a MOF from a local CIF path or download it from an https URL."""
    text = str(source)
    if text.startswith("https://"):
        cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        target = cache / "mof" / Path(text.split("?")[0]).name
        if not target.exists():
            _download(text, target, timeout)
        framework = load_framework(target, kind="mof")
        framework.source = text
        return framework
    return load_framework(text, kind="mof")


def fetch_materials_project(material_id: str, api_key: str | None = None) -> Framework:
    """Fetch a structure from the Materials Project (needs ``mp-api`` and an API key)."""
    try:
        from mp_api.client import MPRester
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install the optional extra: pip install 'gasadsorptionlab[materials-project]'") from exc
    key = api_key or os.environ.get("MP_API_KEY")
    if not key:
        raise RuntimeError("Set MP_API_KEY to use the Materials Project")
    with MPRester(key) as mpr:  # pragma: no cover - network
        structure = mpr.get_structure_by_material_id(material_id, conventional_unit_cell=True)
    atoms = AseAtomsAdaptor.get_atoms(structure)
    return Framework(name=material_id, atoms=atoms, kind="crystal", source=f"materialsproject:{material_id}")
