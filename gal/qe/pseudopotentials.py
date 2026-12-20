"""Pseudopotential filename defaults and user override support.

Defaults are the PAW files of pslibrary 1.0.0 (Dal Corso), one per element,
named exactly as ``paw_ps_high.job`` writes them (e.g. ``H.pbe-kjpaw_psl.1.0.0.UPF``,
``Ce.pbe-spdfn-kjpaw_psl.1.0.0.UPF``, ``Ni.pbe-spn-kjpaw_psl.1.0.0.UPF``).
If you use another library (SSSP, GBRV, ...), pass your file names through
``pseudopotentials`` overrides; :func:`missing_pseudopotentials` lists the
files a ``pseudo_dir`` does not contain.
"""

from __future__ import annotations

from pathlib import Path

PSLIBRARY_PAW = {
    "Ac": "Ac.pbe-spfn-kjpaw_psl.1.0.0.UPF", "Ag": "Ag.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Al": "Al.pbe-n-kjpaw_psl.1.0.0.UPF", "Am": "Am.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ar": "Ar.pbe-n-kjpaw_psl.1.0.0.UPF", "As": "As.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "At": "At.pbe-dn-kjpaw_psl.1.0.0.UPF", "Au": "Au.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "B": "B.pbe-n-kjpaw_psl.1.0.0.UPF", "Ba": "Ba.pbe-spn-kjpaw_psl.1.0.0.UPF", "Be": "Be.pbe-s-kjpaw_psl.1.0.0.UPF",
    "Bi": "Bi.pbe-dn-kjpaw_psl.1.0.0.UPF", "Br": "Br.pbe-dn-kjpaw_psl.1.0.0.UPF", "C": "C.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Ca": "Ca.pbe-spn-kjpaw_psl.1.0.0.UPF", "Cd": "Cd.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ce": "Ce.pbe-spdfn-kjpaw_psl.1.0.0.UPF", "Cl": "Cl.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Co": "Co.pbe-spn-kjpaw_psl.1.0.0.UPF", "Cr": "Cr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Cs": "Cs.pbe-spn-kjpaw_psl.1.0.0.UPF", "Cu": "Cu.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Dy": "Dy.pbe-spdfn-kjpaw_psl.1.0.0.UPF", "Er": "Er.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Eu": "Eu.pbe-spdfn-kjpaw_psl.1.0.0.UPF", "F": "F.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Fe": "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "Fr": "Fr.pbe-spdn-kjpaw_psl.1.0.0.UPF",
    "Ga": "Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", "Gd": "Gd.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Ge": "Ge.pbe-dn-kjpaw_psl.1.0.0.UPF", "H": "H.pbe-kjpaw_psl.1.0.0.UPF", "He": "He.pbe-kjpaw_psl.1.0.0.UPF",
    "Hf": "Hf.pbe-spdfn-kjpaw_psl.1.0.0.UPF", "Hg": "Hg.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ho": "Ho.pbe-spdfn-kjpaw_psl.1.0.0.UPF", "I": "I.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "In": "In.pbe-dn-kjpaw_psl.1.0.0.UPF", "Ir": "Ir.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "K": "K.pbe-spn-kjpaw_psl.1.0.0.UPF", "Kr": "Kr.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "La": "La.pbe-spdfn-kjpaw_psl.1.0.0.UPF", "Li": "Li.pbe-s-kjpaw_psl.1.0.0.UPF",
    "Lu": "Lu.pbe-spdfn-kjpaw_psl.1.0.0.UPF", "Mg": "Mg.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Mn": "Mn.pbe-spn-kjpaw_psl.1.0.0.UPF", "Mo": "Mo.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF", "Na": "Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Nb": "Nb.pbe-spn-kjpaw_psl.1.0.0.UPF", "Nd": "Nd.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Ne": "Ne.pbe-n-kjpaw_psl.1.0.0.UPF", "Ni": "Ni.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Np": "Np.pbe-spfn-kjpaw_psl.1.0.0.UPF", "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Os": "Os.pbe-spfn-kjpaw_psl.1.0.0.UPF", "P": "P.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Pa": "Pa.pbe-spfn-kjpaw_psl.1.0.0.UPF", "Pb": "Pb.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Pd": "Pd.pbe-spn-kjpaw_psl.1.0.0.UPF", "Pm": "Pm.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Po": "Po.pbe-dn-kjpaw_psl.1.0.0.UPF", "Pr": "Pr.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Pt": "Pt.pbe-spfn-kjpaw_psl.1.0.0.UPF", "Pu": "Pu.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ra": "Ra.pbe-spdn-kjpaw_psl.1.0.0.UPF", "Rb": "Rb.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Re": "Re.pbe-spfn-kjpaw_psl.1.0.0.UPF", "Rh": "Rh.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Rn": "Rn.pbe-dn-kjpaw_psl.1.0.0.UPF", "Ru": "Ru.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "S": "S.pbe-n-kjpaw_psl.1.0.0.UPF", "Sb": "Sb.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Sc": "Sc.pbe-spn-kjpaw_psl.1.0.0.UPF", "Se": "Se.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF", "Sm": "Sm.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Sn": "Sn.pbe-dn-kjpaw_psl.1.0.0.UPF", "Sr": "Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ta": "Ta.pbe-spfn-kjpaw_psl.1.0.0.UPF", "Tb": "Tb.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Tc": "Tc.pbe-spn-kjpaw_psl.1.0.0.UPF", "Te": "Te.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Th": "Th.pbe-spfn-kjpaw_psl.1.0.0.UPF", "Ti": "Ti.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Tl": "Tl.pbe-dn-kjpaw_psl.1.0.0.UPF", "Tm": "Tm.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "U": "U.pbe-spfn-kjpaw_psl.1.0.0.UPF", "V": "V.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "W": "W.pbe-spfn-kjpaw_psl.1.0.0.UPF", "Xe": "Xe.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Y": "Y.pbe-spn-kjpaw_psl.1.0.0.UPF", "Yb": "Yb.pbe-spdfn-kjpaw_psl.1.0.0.UPF",
    "Zn": "Zn.pbe-spn-kjpaw_psl.1.0.0.UPF", "Zr": "Zr.pbe-spn-kjpaw_psl.1.0.0.UPF",
}
DEFAULT_PSEUDOPOTENTIALS = dict(PSLIBRARY_PAW)


def pseudopotential_for(symbol: str, overrides: dict[str, str] | None = None) -> str:
    """Return a PBE pseudopotential filename, applying user overrides first."""
    if overrides and symbol in overrides:
        return overrides[symbol]
    return DEFAULT_PSEUDOPOTENTIALS.get(symbol, f"{symbol}.pbe-n-kjpaw_psl.1.0.0.UPF")


def pseudopotential_map(symbols: list[str] | set[str], overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Return pseudopotential filenames for a collection of elements."""
    return {symbol: pseudopotential_for(symbol, overrides) for symbol in sorted(set(symbols))}


def missing_pseudopotentials(mapping: dict[str, str], pseudo_dir: str | Path) -> dict[str, str]:
    """The entries of ``mapping`` whose file is not in ``pseudo_dir`` (empty if the folder does not exist here)."""
    folder = Path(pseudo_dir).expanduser()
    if not folder.is_dir():
        return {}
    return {el: name for el, name in mapping.items() if not (folder / name).is_file()}
