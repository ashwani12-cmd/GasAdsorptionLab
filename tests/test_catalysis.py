from pathlib import Path

import numpy as np
import pytest
from ase import Atom
from ase.io import read

from gal.catalysis import (
    check_structure,
    generate_ni_sites,
    load_framework,
    lowenstein_ok,
    place_olefin_eta2,
    substitute_al,
)
from gal.catalysis.exchange import al_pairs
from gal.catalysis.geometry import t_o_neighbors
from gal.qe import QEInputBuilder

CHA = Path(__file__).parent / "data" / "CHA.cif"


@pytest.fixture(scope="module")
def cha():
    return read(CHA)


def test_load_framework_detects_zeolite():
    framework = load_framework(CHA)
    summary = framework.summary()
    assert framework.kind == "zeolite"
    assert summary["n_T_sites"] == 36
    assert summary["formula"] == "O72Si36"


def test_lowenstein_rejects_al_o_al(cha):
    neighbors = t_o_neighbors(cha)
    first = 0 if cha[0].symbol == "Si" else next(i for i, a in enumerate(cha) if a.symbol == "Si")
    shared_o = neighbors[first][0]
    partner = next(t for t, oxygens in neighbors.items() if t != first and shared_o in oxygens)
    with pytest.raises(ValueError, match="Löwenstein"):
        substitute_al(cha, [first, partner])


def test_al_pairs_respect_window_and_lowenstein(cha):
    pairs = al_pairs(cha, 4.0, 6.5)
    assert pairs
    for a, b, d in pairs:
        assert 4.0 <= d <= 6.5
        assert lowenstein_ok(substitute_al(cha, [a, b]))


@pytest.mark.parametrize("species,charge,n_al", [("Ni", 2, 2), ("NiOH", 1, 1)])
def test_ni_sites_are_charge_balanced_and_anchored(cha, species, charge, n_al):
    candidates = generate_ni_sites(cha, species, max_candidates=2)
    assert candidates
    for candidate in candidates:
        report = check_structure(candidate.atoms, expect_ni=True)
        assert report.passed, report.errors
        balance = report.metrics["charge_balance"]
        assert balance["n_Al"] == n_al
        assert balance["extra_framework_charge"] == charge
        assert len(candidate.coordinating_o) >= 2


def test_ethylene_is_eta2_bound(cha):
    site = generate_ni_sites(cha, "Ni", max_candidates=1)[0]
    atoms, info = place_olefin_eta2(site.atoms, site.ni_index)
    assert all(1.9 < d < 2.2 for d in info["metal_C_distances_A"])
    report = check_structure(atoms, expect_ni=True, adsorbate_indices=info["adsorbate_indices"])
    assert report.passed, report.errors
    assert not report.warnings


def test_checks_catch_clash_and_charge(cha):
    site = generate_ni_sites(cha, "Ni", max_candidates=1)[0]
    broken = site.atoms.copy()
    broken.append(Atom("H", broken.positions[site.ni_index] + np.array([0.3, 0.0, 0.0])))
    report = check_structure(broken, expect_ni=True)
    assert not report.passed
    assert any("clash" in e for e in report.errors)

    no_ni = site.atoms.copy()
    del no_ni[site.ni_index]
    report = check_structure(no_ni)
    assert any("charge balance" in e for e in report.errors)


def test_qe_spin_and_ions_blocks(cha):
    site = generate_ni_sites(cha, "Ni", max_candidates=1)[0]
    builder = QEInputBuilder(kpts=(1, 1, 1), nspin=2, starting_magnetization={"Ni": 0.5})
    text = builder.build(site.atoms, prefix="ni", calculation="relax").render()
    species = sorted(set(site.atoms.get_chemical_symbols()))
    assert f"starting_magnetization({species.index('Ni') + 1}) = 0.5" in text
    assert "&IONS" in text
    assert "nspin = 2" in text


def test_relaxed_structures_keep_their_own_results(tmp_path):
    """A shared calculator must not leak one structure's forces into another's file."""
    from ase import Atoms
    from ase.calculators.lj import LennardJones
    from ase.io import write

    from gal.catalysis.mlip import relax

    calc = LennardJones(sigma=3.4, epsilon=0.01, rc=8.0)
    small = Atoms("Ar2", positions=[[0, 0, 0], [3.9, 0, 0]], cell=[20, 20, 20], pbc=True)
    large = Atoms("Ar3", positions=[[0, 0, 0], [3.9, 0, 0], [0, 3.9, 0]], cell=[20, 20, 20], pbc=True)
    first, e1, _, _ = relax(small, calc, steps=3)
    relax(large, calc, steps=3)  # the shared calculator now holds 3-atom results
    write(tmp_path / "first.extxyz", first)
    back = read(tmp_path / "first.extxyz")
    assert len(back) == 2
    assert back.get_forces().shape == (2, 3)
    assert back.get_potential_energy() == pytest.approx(e1)
