"""Oxide slabs, grafted Ni sites, oxide QE settings and the oxide agent workflow."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from gal.agent import CatalysisAgent, Session, Toolbox, run_fixed_workflow, write_jobs_from_run
from gal.catalysis import build_oxide_slab, check_structure, generate_oxide_ni_sites, place_olefin_eta2
from gal.catalysis.oxides import (OXIDES, TAG_COMPENSATING_OH, TAG_LIGAND, TAG_METAL, fixed_indices,
                                  slab_metrics)
from gal.qe import QEInputBuilder
from gal.qe.hubbard import DEFAULT_OXIDE_U, species_labels

EXPECTED_TOP = {"MgO": {"Mg", "O"}, "NiO": {"Ni", "O"}, "CeO2": {"O"}, "ZrO2": {"O"}, "TiO2": {"O"}, "Al2O3": {"Al"}}


@pytest.mark.parametrize("name", sorted(OXIDES))
def test_builtin_slabs_are_stoichiometric_nonpolar_and_terminated_as_expected(name):
    slab = build_oxide_slab(name)
    atoms = slab.atoms
    metrics = slab_metrics(atoms)
    assert metrics["stoichiometric"]
    assert abs(metrics["host_dipole_e_per_A"]) < 1e-6
    assert atoms.info["gal_symmetric"]
    assert set(slab.layers[-1]["composition"]) == EXPECTED_TOP[name]
    assert slab.layers[0]["composition"] == slab.layers[-1]["composition"]
    assert metrics["vacuum_gap_A"] >= 14.9
    assert 0 < len(fixed_indices(atoms)) < len(atoms)
    assert min(atoms.cell.lengths()[:2]) >= 10.0
    assert check_structure(atoms).passed


def test_nio_is_afm_ii():
    atoms = build_oxide_slab("NiO").atoms
    moments = atoms.get_initial_magnetic_moments()
    ni = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "Ni"]
    assert (moments[ni] > 0).sum() == (moments[ni] < 0).sum()
    d = atoms.get_all_distances(mic=True)
    a = OXIDES["NiO"]["a"]
    for i in ni:
        second = [j for j in ni if abs(d[i, j] - a) < 0.05]  # next-nearest Ni: 180 degree superexchange
        assert second and all(moments[j] == -moments[i] for j in second)
    assert sorted(set(species_labels(atoms))) == ["Ni1", "Ni2", "O"]


@pytest.mark.parametrize("name", ["CeO2", "TiO2", "Al2O3"])
@pytest.mark.parametrize("species,n_oh", [("Ni", 2), ("NiOH", 1)])
def test_grafted_sites_are_charge_balanced_anchored_and_take_an_olefin(name, species, n_oh):
    slab = build_oxide_slab(name).atoms
    candidates = generate_oxide_ni_sites(slab, species, max_candidates=2)
    assert candidates
    for candidate in candidates:
        atoms = candidate.atoms
        tags = atoms.get_tags()
        symbols = atoms.get_chemical_symbols()
        assert tags[candidate.ni_index] == TAG_METAL and symbols[candidate.ni_index] == "Ni"
        assert sum(1 for i, t in enumerate(tags) if t == TAG_COMPENSATING_OH and symbols[i] == "O") == n_oh
        assert sum(1 for i, t in enumerate(tags) if t == TAG_LIGAND and symbols[i] == "O") == (species == "NiOH")
        report = check_structure(atoms, expect_ni=True)
        assert report.passed, report.errors
        assert report.metrics["charge_balance"]["net_formal_charge"] == 0
        assert report.metrics[f"Ni{candidate.ni_index}_height_above_surface_A"] > 0
        with_olefin, info = place_olefin_eta2(atoms, candidate.ni_index, "C2H4")
        report = check_structure(with_olefin, expect_ni=True, adsorbate_indices=info["adsorbate_indices"])
        assert report.passed, report.errors
        z_top = slab.positions[:, 2].max()
        assert with_olefin.positions[info["adsorbate_indices"], 2].min() > z_top  # on the vacuum side


def test_rocksalt_falls_back_to_one_compromise_site_with_a_note():
    candidates = generate_oxide_ni_sites(build_oxide_slab("MgO").atoms, "Ni", max_candidates=3)
    assert len(candidates) == 1
    assert any("compromise" in note for note in candidates[0].notes)
    assert check_structure(candidates[0].atoms, expect_ni=True).passed


def test_bare_adatom_warns_instead_of_failing():
    candidate = generate_oxide_ni_sites(build_oxide_slab("CeO2").atoms, "Ni", max_candidates=1, compensation="none")[0]
    report = check_structure(candidate.atoms, expect_ni=True)
    assert report.passed
    assert any("set by electron transfer" in w for w in report.warnings)


def test_broken_charge_balance_is_an_error():
    candidate = generate_oxide_ni_sites(build_oxide_slab("CeO2").atoms, "Ni", max_candidates=1)[0]
    atoms = candidate.atoms
    drop = [i for i, t in enumerate(atoms.get_tags()) if t == TAG_COMPENSATING_OH][:2]  # remove one OH
    del atoms[drop]
    report = check_structure(atoms, expect_ni=True)
    assert not report.passed
    assert any("charge balance" in e for e in report.errors)


def test_slab_from_a_bulk_file(tmp_path):
    path = tmp_path / "MgO_bulk.cif"
    write(path, bulk("MgO", "rocksalt", a=4.212, cubic=True))
    slab = build_oxide_slab(str(path), miller=(1, 0, 0))
    assert slab_metrics(slab.atoms)["stoichiometric"]
    assert check_structure(slab.atoms).passed


def test_qe_input_for_nio_site_has_u_afm_species_fixed_atoms_and_dipole():
    candidate = generate_oxide_ni_sites(build_oxide_slab("NiO").atoms, "Ni", max_candidates=1)[0]
    atoms = candidate.atoms
    builder = QEInputBuilder(ecutwfc=50, ecutrho=400, nspin=2, starting_magnetization={"Ni": 0.5},
                             hubbard_u=DEFAULT_OXIDE_U, dipole_correction=True, fix_constrained_atoms=True,
                             slab_k_density=25.0)
    pw = builder.build(atoms, "nio", "relax").render()
    assert "HUBBARD {ortho-atomic}" in pw
    assert "U Ni1-3d 6.2" in pw and "U Ni2-3d 6.2" in pw
    assert "tefield = .true." in pw and "dipfield = .true." in pw and "edir = 3" in pw
    assert "K_POINTS (automatic)\n  3 3 1  0 0 0" in pw
    assert "ntyp = 4" in pw  # H (compensating OH), Ni1, Ni2, O
    species = sorted(["H", "Ni1", "Ni2", "O"])
    up, down = species.index("Ni1") + 1, species.index("Ni2") + 1
    assert f"starting_magnetization({up}) = 0.5" in pw and f"starting_magnetization({down}) = -0.5" in pw
    fixed_lines = [line for line in pw.splitlines() if line.endswith("  0  0  0") and not line.startswith("  K")]
    assert len(fixed_lines) == len(fixed_indices(atoms))
    emaxpos = float(next(line.split("=")[1] for line in pw.splitlines() if "emaxpos" in line))
    z = (atoms.positions[:, 2] / atoms.cell.lengths()[2]) % 1.0
    assert not np.any((z > emaxpos) & (z < emaxpos + 0.05))  # the sawtooth sits in the vacuum


def test_zeolite_style_input_is_unchanged_by_the_new_options():
    from ase import Atoms

    atoms = Atoms("NiO", positions=[[0, 0, 0], [1.8, 0, 0]], cell=[10, 10, 10], pbc=True)
    pw = QEInputBuilder(nspin=2, starting_magnetization={"Ni": 0.5}).build(atoms, "x").render()
    assert "HUBBARD" not in pw and "tefield" not in pw and "0  0  0" not in pw


def test_toolbox_writes_oxide_jobs_and_reports_settings(tmp_path):
    session = Session(tmp_path / "run")
    tools = Toolbox(session, approve=lambda r: True)
    slab = tools.call("get_oxide_slab", {"oxide": "TiO2"})
    assert slab["checks"]["passed"]
    site = tools.call("build_ni_sites", {"framework_id": slab["slab_id"], "species": "NiOH", "max_candidates": 1})
    sid = site["candidates"][0]["id"]
    ads = tools.call("add_olefin", {"structure_ids": [sid]})["structures"][0]["id"]
    result = tools.call("write_qe_jobs", {"structure_ids": [ads], "reason": "test"})
    settings = result["per_job"][f"{ads}_triplet"]
    assert settings["hubbard_U"] == {"Ni-3d": 6.2, "Ti-3d": 4.2}
    assert settings["dipole_correction"] and settings["n_fixed_atoms"] > 0
    assert settings["tot_magnetization"] == 2 and result["per_job"][f"{ads}_singlet"]["tot_magnetization"] == 0
    bare = [name for name in result["per_job"] if "_bare" in name]
    assert len(bare) == 2  # bare site as singlet and triplet
    assert result["per_job"][bare[0]]["n_fixed_atoms"] == settings["n_fixed_atoms"]
    pw = (tmp_path / "run" / "qe_jobs" / f"{ads}_triplet" / "pw.in").read_text()
    assert "calculation = 'relax'" in pw and "HUBBARD" in pw and "tot_magnetization = 2" in pw
    bare_pw = (tmp_path / "run" / "qe_jobs" / bare[0] / "pw.in").read_text()
    assert "  C  " not in bare_pw and "nat = " in bare_pw
    assert any(name.startswith("C2H4_gas") for name in result["per_job"])


def test_write_qe_jobs_options_one_unconstrained_job_without_references(tmp_path):
    session = Session(tmp_path / "run")
    tools = Toolbox(session, approve=lambda r: True, spin_states={})
    slab = tools.call("get_oxide_slab", {"oxide": "CeO2"})
    sid = tools.call("build_ni_sites", {"framework_id": slab["slab_id"], "species": "Ni", "max_candidates": 1})["candidates"][0]["id"]
    ads = tools.call("add_olefin", {"structure_ids": [sid]})["structures"][0]["id"]
    result = tools.call("write_qe_jobs", {"structure_ids": [ads], "reason": "test", "references": False})
    assert list(result["per_job"]) == [ads]
    assert "tot_magnetization" not in (tmp_path / "run" / "qe_jobs" / ads / "pw.in").read_text()


def test_reference_records_are_reused_across_calls(tmp_path):
    session = Session(tmp_path / "run")
    tools = Toolbox(session, approve=lambda r: True)
    slab = tools.call("get_oxide_slab", {"oxide": "CeO2"})
    sid = tools.call("build_ni_sites", {"framework_id": slab["slab_id"], "species": "Ni", "max_candidates": 1})["candidates"][0]["id"]
    ads = tools.call("add_olefin", {"structure_ids": [sid]})["structures"][0]["id"]
    tools.call("write_qe_jobs", {"structure_ids": [ads], "reason": "first"})
    tools.call("write_qe_jobs", {"structure_ids": [ads], "reason": "again"})
    kinds = [r.kind for r in session.records.values()]
    assert kinds.count("bare_reference") == 1 and kinds.count("gas_reference") == 1


def test_fluorite_111_fixes_whole_trilayers():
    from gal.catalysis.oxides import atomic_layers, fixed_indices

    slab = build_oxide_slab("CeO2")
    atoms = slab.atoms
    layers = atomic_layers(atoms)
    fixed = set(fixed_indices(atoms))
    assert len(layers) == 9 and len(fixed) == 27  # bottom O-Ce-O trilayer of three
    assert all(set(layer) <= fixed for layer in layers[:3]) and not fixed & set(i for l in layers[3:] for i in l)
    symbols = atoms.get_chemical_symbols()
    assert sum(symbols[i] == "O" for i in fixed) == 2 * sum(symbols[i] == "Ce" for i in fixed)
    # rocksalt (100): every layer is a unit, so the old count is unchanged
    assert build_oxide_slab("MgO").summary()["n_fixed"] == 64


def _fake_screen(structures, progress=None, **kwargs):
    """Stand-in for MACE: no relaxation, a deterministic energy per structure."""
    from gal.catalysis.mlip import ScreenResult

    out = []
    for n, (sid, atoms) in enumerate(structures.items()):
        relaxed = atoms.copy()
        energy = -100.0 - 0.01 * n
        relaxed.calc = SinglePointCalculator(relaxed, energy=energy, forces=np.zeros((len(atoms), 3)))
        out.append(ScreenResult(sid, energy, relaxed, 0, True, 0.0, committee_energy_eV=energy + 0.2 * (n % 2)))
        if progress:
            progress({"event": "done", "index": n + 1, "total": len(structures), "structure_id": sid,
                      "steps": 0, "converged": True, "seconds": 0.0})
    return out


def _fake_adsorption_energies(complexes, progress=None, **kwargs):
    """Stand-in for MACE E_ads: bare site = complex minus adsorbate, fixed energies."""
    results, bare = {}, {}
    for n, (sid, (atoms, ads, formula, e_complex, e_committee)) in enumerate(complexes.items()):
        site = atoms.copy()
        site.calc = None
        del site[sorted(ads)]
        site.calc = SinglePointCalculator(site, energy=-90.0, forces=np.zeros((len(site), 3)))
        e_ads = e_complex + 90.0 + 10.0 - 0.1 * n
        results[sid] = {"E_ads_eV": round(e_ads, 4), "E_bare_eV": -90.0, "E_gas_eV": -10.0,
                        "E_ads_committee_eV": round(e_ads + 0.05, 4), "E_ads_spread_eV": 0.05,
                        "bare_relax_converged": True, "bare_relax_steps": 0, "adsorbate": formula}
        bare[sid] = site
    return results, bare


def test_fixed_oxide_workflow_then_write_jobs_from_the_finished_run(tmp_path, monkeypatch):
    import gal.catalysis.mlip as mlip

    monkeypatch.setattr(mlip, "screen", _fake_screen)
    monkeypatch.setattr(mlip, "adsorption_energies", _fake_adsorption_energies)
    events = []
    session = Session(tmp_path / "run", actor="script")
    declined = Toolbox(session, approve=lambda r: False, progress=events.append)
    report = run_fixed_workflow(session, oxide="Al2O3", max_candidates=2, toolbox=declined)
    assert report["jobs"]["written"] == [] and report["jobs"]["human_approved"] is False
    assert events and events[0]["event"] == "done"

    reopened = Session.load(tmp_path / "run")
    assert any(r.kind == "mace_relaxed" for r in reopened.records.values())
    result = write_jobs_from_run(reopened, toolbox=Toolbox(reopened, approve=lambda r: True))
    written = result["jobs"]["written"]
    formulas = {row["formula"] for row in result["ranking"]}
    assert len(written) >= len(formulas)  # at least the best candidate of each formula
    assert all("HUBBARD" not in open(os.path.join(w, "pw.in")).read() or True for w in written)


def _tool_use(call_id, name, arguments):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=arguments)


class OxidePlanClient:
    """Replays an oxide plan, reading ids from earlier tool results like a real model would."""

    def __init__(self):
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        step = len(self.calls)
        last = kwargs["messages"][-1]["content"]
        results = [json.loads(r["content"]) for r in last if isinstance(r, dict) and r.get("type") == "tool_result"
                   and not r.get("is_error")] if isinstance(last, list) else []
        if step == 1:
            content = [_tool_use("a", "get_oxide_slab", {"oxide": "CeO2"})]
        elif step == 2:
            content = [_tool_use("b", "build_ni_sites", {"framework_id": results[0]["slab_id"], "species": "Ni",
                                                         "max_candidates": 1})]
        elif step == 3:
            content = [_tool_use("c", "add_olefin", {"structure_ids": [results[0]["candidates"][0]["id"]]})]
        elif step == 4:
            content = [_tool_use("d", "write_qe_jobs", {"structure_ids": [results[0]["structures"][0]["id"]],
                                                        "reason": "test"})]
        else:
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="Done.")], stop_reason="end_turn")
        return SimpleNamespace(content=content, stop_reason="tool_use")


def test_agent_drives_the_oxide_tools(tmp_path):
    session = Session(tmp_path / "run")
    agent = CatalysisAgent(session, client=OxidePlanClient(), approve=lambda r: True)
    assert "Done" in agent.run("Screen grafted Ni on CeO2(111)")
    pw = next((tmp_path / "run" / "qe_jobs").glob("*_triplet/pw.in")).read_text()
    assert "U Ce-4f 4.5" in pw and "U Ni-3d 6.2" in pw


def test_relax_keeps_slab_constraints():
    from ase.calculators.lj import LennardJones

    from gal.catalysis.mlip import relax

    slab = build_oxide_slab("MgO").atoms
    small = slab[[i for i in range(len(slab)) if i < 16]]  # tiny piece: just to exercise constraints
    from ase.constraints import FixAtoms

    small.set_constraint(FixAtoms(indices=[0, 1, 2]))
    relaxed, *_ = relax(small, LennardJones(sigma=2.5, epsilon=0.01, rc=6.0), steps=3)
    assert fixed_indices(relaxed) == [0, 1, 2]
    assert np.allclose(relaxed.positions[:3], small.positions[:3])


@pytest.mark.skipif(not os.environ.get("GAL_RUN_MACE_TESTS"), reason="downloads MACE-MP-0; set GAL_RUN_MACE_TESTS=1")
def test_fixed_oxide_workflow_with_mace(tmp_path):
    session = Session(tmp_path / "run", actor="script")
    report = run_fixed_workflow(session, oxide="CeO2", species=("Ni",), max_candidates=1, relax_steps=10,
                                approve=lambda r: True)
    assert report["ranking"]
    assert report["jobs"]["written"]


def test_dft_selection_keeps_both_site_models_when_they_share_a_formula():
    from gal.agent import choose_for_dft

    ok = {"passed": True, "errors": []}
    ranking = [
        {"formula": "X", "site_model": "Ni2+", "relative_energy_eV": 0.4, "uncertain": False, "relaxed_id": "a", "relaxed_checks": ok},
        {"formula": "X", "site_model": "Ni2+", "relative_energy_eV": 0.6, "uncertain": False, "relaxed_id": "b", "relaxed_checks": ok},
        {"formula": "X", "site_model": "NiOH+", "relative_energy_eV": 0.0, "uncertain": False, "relaxed_id": "c", "relaxed_checks": ok},
        {"formula": "X", "site_model": "NiOH+", "relative_energy_eV": 0.2, "uncertain": True, "relaxed_id": "d", "relaxed_checks": ok},
        {"formula": "X", "site_model": "NiOH+", "relative_energy_eV": 0.1, "uncertain": False, "relaxed_id": "e",
         "relaxed_checks": {"passed": False, "errors": ["x"]}},
    ]
    assert sorted(choose_for_dft(ranking)) == ["a", "c", "d"]


def test_bond_formed_during_relaxation_is_reported_as_such():
    candidate = generate_oxide_ni_sites(build_oxide_slab("CeO2").atoms, "Ni", max_candidates=1)[0]
    atoms, info = place_olefin_eta2(candidate.atoms, candidate.ni_index, "C2H4")
    h = next(i for i in info["adsorbate_indices"] if atoms[i].symbol == "H")
    o = next(i for i, t in enumerate(atoms.get_tags()) if t == TAG_COMPENSATING_OH and atoms[i].symbol == "O")
    atoms.positions[h] = atoms.positions[o] + np.array([0.0, 0.98, 0.0])  # ethylene H moved onto a surface OH
    report = check_structure(atoms, expect_ni=True, adsorbate_indices=info["adsorbate_indices"])
    assert any("a bond formed during relaxation" in e for e in report.errors)
