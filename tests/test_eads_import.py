"""MACE adsorption energies, VASP inputs, DFT import (active-learning hook) and the run report."""

import json

import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from gal.agent import Session, Toolbox, import_dft_results, run_fixed_workflow, write_report
from gal.catalysis import build_oxide_slab, generate_oxide_ni_sites, place_olefin_eta2
from gal.catalysis.oxides import fixed_indices
from gal.qe import QEInputBuilder
from gal.qe.hubbard import DEFAULT_OXIDE_U
from gal.vasp import write_vasp_job
from test_oxides import _fake_adsorption_energies, _fake_screen


@pytest.fixture
def fake_mace(monkeypatch):
    import gal.catalysis.mlip as mlip

    monkeypatch.setattr(mlip, "screen", _fake_screen)
    monkeypatch.setattr(mlip, "adsorption_energies", _fake_adsorption_energies)


@pytest.fixture
def screened_run(tmp_path, fake_mace):
    """A finished fixed-workflow run on CeO2 with QE jobs written (fake MACE)."""
    session = Session(tmp_path / "run", actor="script")
    tools = Toolbox(session, approve=lambda r: True)
    report = run_fixed_workflow(session, oxide="CeO2", max_candidates=1, toolbox=tools)
    return session, tools, report


def test_prescreen_reports_adsorption_energies_and_keeps_relaxed_bare_sites(screened_run):
    session, tools, report = screened_run
    rows = report["ranking"]
    assert rows and all("E_ads_eV" in row and "E_ads_spread_eV" in row and row.get("bare_id") for row in rows)
    for row in rows:
        bare = session.get(row["bare_id"])
        assert bare.kind == "mace_relaxed_bare" and bare.parent == row["relaxed_id"]
        assert "C" not in bare.atoms.get_chemical_symbols()  # the ethylene is gone


def test_dft_bare_reference_starts_from_the_mace_relaxed_bare_site(screened_run):
    session, _, _ = screened_run
    refs = [r for r in session.records.values() if r.kind == "bare_reference"]
    assert refs
    for ref in refs:
        mace_bare = next(r for r in session.records.values() if r.kind == "mace_relaxed_bare" and r.parent == ref.parent)
        assert np.allclose(ref.atoms.positions, mace_bare.atoms.positions)


def test_committee_disagreement_on_eads_flags_uncertain(tmp_path, monkeypatch):
    import gal.catalysis.mlip as mlip

    def wide(complexes, **kwargs):
        results, bare = _fake_adsorption_energies(complexes, **kwargs)
        for row in results.values():
            row["E_ads_spread_eV"] = 0.3
        return results, bare

    monkeypatch.setattr(mlip, "screen", _fake_screen)
    monkeypatch.setattr(mlip, "adsorption_energies", wide)
    session = Session(tmp_path / "run", actor="script")
    report = run_fixed_workflow(session, oxide="CeO2", species=("Ni",), max_candidates=2,
                                toolbox=Toolbox(session, approve=lambda r: False))
    assert all(row["uncertain"] for row in report["ranking"])


def _nio_site_with_olefin():
    candidate = generate_oxide_ni_sites(build_oxide_slab("NiO").atoms, "Ni", max_candidates=1)[0]
    atoms, _ = place_olefin_eta2(candidate.atoms, candidate.ni_index)
    return atoms


def test_vasp_job_mirrors_the_oxide_qe_settings(tmp_path):
    atoms = _nio_site_with_olefin()
    builder = QEInputBuilder(nspin=2, starting_magnetization={"Ni": 0.5}, vdw_corr="grimme-d3",
                             hubbard_u=DEFAULT_OXIDE_U, dipole_correction=True, fix_constrained_atoms=True,
                             slab_k_density=25.0, tot_magnetization=2)
    job = write_vasp_job(atoms, tmp_path / "vasp_jobs" / "nio", builder.configuration(atoms, "nio", "relax"))
    incar = dict(line.split(" = ", 1) for line in (job / "INCAR").read_text().splitlines())
    poscar = read(job / "POSCAR")
    species = list(dict.fromkeys(poscar.get_chemical_symbols()))
    assert incar["ISPIN"] == "2" and incar["NUPDOWN"] == "2" and incar["IVDW"] == "11"
    assert incar["LDAU"] == ".TRUE." and incar["LDAUTYPE"] == "2"
    assert incar["LDAUU"].split()[species.index("Ni")] == "6.2"
    assert incar["LDAUL"].split()[species.index("O")] == "-1"
    assert incar["LDIPOL"] == ".TRUE." and incar["IDIPOL"] == "3"
    assert "-2" in incar["MAGMOM"]  # antiferromagnetic NiO host
    assert (job / "KPOINTS").read_text().splitlines()[3] == "3 3 1"
    assert len(fixed_indices(poscar)) == len(fixed_indices(atoms))
    meta = json.loads((job / "metadata.json").read_text())
    order = meta["atom_order"]
    assert np.allclose(poscar.positions, atoms.positions[order], atol=1e-4)
    assert (job / "POTCAR.spec").exists() and "Ni_pv" in (job / "POTCAR.spec").read_text()


def test_toolbox_writes_qe_and_vasp_jobs_with_references(screened_run):
    session, tools, report = screened_run
    chosen = [row["relaxed_id"] for row in report["ranking"]][:1]
    result = tools.call("write_qe_jobs", {"structure_ids": chosen, "reason": "test", "codes": ["qe", "vasp"]})
    vasp = sorted(p.name for p in (session.out_dir / "vasp_jobs").iterdir())
    assert any(name.endswith("_triplet") for name in vasp)
    assert any("_bare_" in name for name in vasp)
    gas = next(session.out_dir.glob("vasp_jobs/C2H4_gas*"))
    assert "ISPIN = 1" in (gas / "INCAR").read_text()
    assert result["codes"] == ["qe", "vasp"]


def _fake_output(job_dir, energy, n_frames=3):
    """Write result.extxyz (a 'finished DFT job') with a short relaxation ending at ``energy``."""
    atoms = read(job_dir / "pw.in", format="espresso-in")
    frames = []
    for k in range(n_frames):
        frame = atoms.copy()
        frame.calc = SinglePointCalculator(frame, energy=energy + 0.1 * (n_frames - 1 - k),
                                           forces=np.full((len(frame), 3), 0.01 * (n_frames - k)))
        frames.append(frame)
    write(job_dir / "result.extxyz", frames, format="extxyz")


def test_import_computes_binding_energy_from_lowest_spin_states_and_feeds_training_set(screened_run):
    session, _, report = screened_run
    jobs = session.out_dir / "qe_jobs"
    meta = {p.name: json.loads((p / "metadata.json").read_text()) for p in jobs.iterdir()}
    target = next(m["structure_id"] for m in meta.values() if m.get("role") == "site" and m.get("adsorbate_indices"))
    energy_by_role = {("site", "singlet"): -500.0, ("site", "triplet"): -500.4,
                      ("bare_site_reference", "singlet"): -480.1, ("bare_site_reference", "triplet"): -480.0}
    for name, m in meta.items():
        if m.get("role") == "gas_molecule_reference":
            _fake_output(jobs / name, -19.0)
        elif m.get("structure_id") == target or m.get("reference_for") == target:
            _fake_output(jobs / name, energy_by_role[(m["role"], m["spin_state"])])
    result = import_dft_results(session)
    row = next(r for r in result["binding_energies"] if r["structure_id"] == target)
    assert row["complex_lowest_spin"] == "triplet" and row["bare_lowest_spin"] == "singlet"
    assert row["BE_DFT_eV"] == pytest.approx(-500.4 - (-480.1) - (-19.0))
    mace = next(r for r in report["ranking"] if r["relaxed_id"] == target)["E_ads_eV"]
    assert row["MACE_error_eV"] == pytest.approx(row["BE_DFT_eV"] - mace, abs=1e-3)
    assert row["retrain"] == (abs(row["MACE_error_eV"]) > 0.10)
    assert result["frames_added_this_import"] == 5 * 3
    frames = read(session.out_dir / "training_set.extxyz", index=":")
    assert len(frames) == 15 and "REF_energy" in frames[0].info and "REF_forces" in frames[0].arrays
    assert result["job_status_counts"].get("pending", 0) > 0  # the other jobs have no output yet

    again = import_dft_results(session)  # nothing new: no duplicate frames
    assert again["frames_added_this_import"] == 0
    assert len(read(session.out_dir / "training_set.extxyz", index=":")) == 15


def test_import_reports_missing_references(screened_run):
    session, _, _ = screened_run
    jobs = session.out_dir / "qe_jobs"
    complex_job = next(p for p in jobs.iterdir() if p.name.endswith("_singlet") and "_bare_" not in p.name)
    _fake_output(complex_job, -500.0, n_frames=1)
    result = import_dft_results(session, all_frames=False)
    row = next(r for r in result["binding_energies"] if r["structure_id"] == complex_job.name.rsplit("_", 1)[0])
    assert row["status"].startswith("waiting for")
    assert result["frames_added_this_import"] == 1


def test_report_lists_adsorption_energies_and_decisions(screened_run):
    session, _, report = screened_run
    path = write_report(session)
    text = path.read_text()
    assert "E_ads MACE (eV)" in text
    for row in report["ranking"]:
        assert row["relaxed_id"] in text
    assert "sent to DFT" in text
    assert (session.out_dir / "ranking.png").exists()


def test_cli_import_dft(screened_run, capsys):
    from gal.cli import main

    session, _, _ = screened_run
    assert main(["agent", "--import-dft", str(session.out_dir)]) == 0
    out = capsys.readouterr().out
    assert "Jobs:" in out and "pending" in out


def test_both_site_models_reach_dft_on_oxides_even_when_one_is_certain(screened_run):
    """Ni2+ and [NiOH]+ share a formula on oxides; selection must still keep the best of each site model."""
    session, _, report = screened_run
    models = {row["site_model"] for row in report["ranking"]}
    assert models == {"Ni2+", "NiOH+"}
    written = {json.loads((p / "metadata.json").read_text()).get("structure_id")
               for p in (session.out_dir / "qe_jobs").iterdir()}
    for row in report["ranking"]:
        assert row["relaxed_id"] in written


def test_olefin_poses_are_distinct_orientations():
    site = generate_oxide_ni_sites(build_oxide_slab("MgO").atoms, "Ni", max_candidates=1)[0].atoms
    ni = site.get_chemical_symbols().index("Ni")
    directions = []
    for pose in range(3):
        atoms, info = place_olefin_eta2(site, ni, pose=pose)
        assert info["pose"] == pose and min(info["metal_C_distances_A"]) > 1.8
        c = [i for i in info["adsorbate_indices"] if atoms[i].symbol == "C"]
        mid = np.mean([atoms.get_distance(ni, i, mic=True, vector=True) for i in c], axis=0)  # PBC-safe
        directions.append(mid / np.linalg.norm(mid))
    for a in range(3):
        for b in range(a + 1, 3):
            assert directions[a] @ directions[b] <= 0.51  # at least ~60 degrees apart


def test_unbound_pose_is_retried_and_not_sent_to_dft(tmp_path, monkeypatch):
    """E_ads > 0 marks the pose unbound; the workflow tries the next pose and sends the bound one."""
    import gal.catalysis.mlip as mlip

    def pose_dependent(complexes, progress=None, **kwargs):
        results, bare = _fake_adsorption_energies(complexes, progress=progress, **kwargs)
        for sid in results:
            pose = 1 if sid.split("_mace")[0].endswith("_0") else 0  # first pose of every site: unbound
            results[sid]["E_ads_eV"] = 1.5 if pose else -0.8
            results[sid]["E_ads_committee_eV"] = results[sid]["E_ads_eV"] + 0.05
        return results, bare

    monkeypatch.setattr(mlip, "screen", _fake_screen)
    monkeypatch.setattr(mlip, "adsorption_energies", pose_dependent)
    session = Session(tmp_path / "run", actor="script")
    report = run_fixed_workflow(session, oxide="MgO", max_candidates=1, toolbox=Toolbox(session, approve=lambda r: True))
    rows = report["ranking"]
    unbound = [row for row in rows if row.get("unbound")]
    bound = [row for row in rows if not row.get("unbound")]
    assert unbound and bound and all(row["pose"] == 0 for row in unbound) and all(row["pose"] == 1 for row in bound)
    events = [json.loads(line) for line in (session.out_dir / "provenance.jsonl").read_text().splitlines()]
    assert any(entry.get("event") == "retry_pose" for entry in events)
    written = {json.loads((p / "metadata.json").read_text()).get("structure_id")
               for p in (session.out_dir / "qe_jobs").iterdir()}
    assert all(row["relaxed_id"] in written for row in bound)
    assert not any(row["relaxed_id"] in written for row in unbound)
    assert "unbound pose, not sent" in (session.out_dir / "report.md").read_text()
