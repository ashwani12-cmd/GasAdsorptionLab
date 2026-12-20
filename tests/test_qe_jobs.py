import json

from ase import Atoms

from gal.qe import QEInputBuilder, QEJobWriter
from gal.qe.pseudopotentials import pseudopotential_for


def _atoms() -> Atoms:
    return Atoms("MoS", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], cell=[3.0, 3.0, 15.0], pbc=(True, True, False))


def test_qe_input_builder_populates_pw_x_sections_and_overrides():
    builder = QEInputBuilder(pseudo_dir="./pseudo", ecutwfc=60, ecutrho=480, kpts=(6, 6, 1), pseudopotentials={"S": "custom-S.UPF"})
    text = builder.build(_atoms(), prefix="test").render()

    assert "nat = 2" in text
    assert "ntyp = 2" in text
    assert "Mo.pbe-spn-kjpaw_psl.1.0.0.UPF" in text
    assert "custom-S.UPF" in text
    assert "CELL_PARAMETERS (angstrom)" in text
    assert "K_POINTS (automatic)" in text


def test_qe_input_builder_defaults_include_vdw_smearing_and_spin():
    text = QEInputBuilder().build(_atoms(), prefix="test").render()

    assert "vdw_corr = 'grimme-d3'" in text
    assert "smearing = 'mv'" in text
    assert "degauss = 0.01" in text
    assert "nspin = 1" in text


def test_qe_input_builder_omits_vdw_corr_when_disabled():
    text = QEInputBuilder(vdw_corr=None).build(_atoms(), prefix="test").render()

    assert "vdw_corr" not in text


def test_pseudopotential_mapping_supports_defaults_and_overrides():
    assert pseudopotential_for("Mo") == "Mo.pbe-spn-kjpaw_psl.1.0.0.UPF"
    assert pseudopotential_for("S", {"S": "S.override.UPF"}) == "S.override.UPF"


def test_job_writer_creates_input_slurm_and_metadata(tmp_path):
    writer = QEJobWriter(
        QEInputBuilder(),
        jobs_dir=tmp_path / "jobs",
        slurm={"cores": 8, "partition": "compute", "walltime": "02:00:00", "account": "project", "modules": ("quantum-espresso",)},
    )
    job_dir = writer.write_job(_atoms(), "Top_NH3", {"surface": "MoS2", "adsorbate": "NH3", "site": "Top", "orientation": "n-down", "height": 2.1})

    assert (job_dir / "pw.in").exists()
    submit = (job_dir / "submit.sh").read_text()
    assert "#SBATCH --ntasks=8" in submit
    assert "#SBATCH --partition=compute" in submit
    assert "module load quantum-espresso" in submit
    metadata = json.loads((job_dir / "metadata.json").read_text())
    assert metadata["surface"] == "MoS2"
    assert metadata["orientation"] == "n-down"
    assert metadata["formula"] == "MoS"
    assert metadata["generated_at"]


def test_pslibrary_names_are_real_files():
    # names as pslibrary 1.0.0 paw_ps_high.job writes them
    assert pseudopotential_for("H") == "H.pbe-kjpaw_psl.1.0.0.UPF"
    assert pseudopotential_for("Ce") == "Ce.pbe-spdfn-kjpaw_psl.1.0.0.UPF"
    assert pseudopotential_for("Ni") == "Ni.pbe-spn-kjpaw_psl.1.0.0.UPF"
    assert pseudopotential_for("O") == "O.pbe-n-kjpaw_psl.1.0.0.UPF"
    assert pseudopotential_for("C") == "C.pbe-n-kjpaw_psl.1.0.0.UPF"


def test_writer_flags_missing_pseudopotentials(tmp_path):
    import json
    import warnings

    from ase import Atoms

    from gal.qe import QEInputBuilder, QEJobWriter

    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    (pseudo / "O.pbe-n-kjpaw_psl.1.0.0.UPF").write_text("x")
    builder = QEInputBuilder(pseudo_dir=str(pseudo))
    atoms = Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]], cell=[10, 10, 10], pbc=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        job = QEJobWriter(builder, jobs_dir=tmp_path / "jobs").write_job(atoms, "water")
    assert any("pw.x will stop" in str(w.message) for w in caught)
    meta = json.loads((job / "metadata.json").read_text())
    assert meta["missing_pseudopotentials"] == {"H": "H.pbe-kjpaw_psl.1.0.0.UPF"}


def test_tot_magnetization_is_written_only_with_spin():
    from ase import Atoms

    from gal.qe import QEInputBuilder

    atoms = Atoms("Ni", positions=[[0, 0, 0]], cell=[8, 8, 8], pbc=True)
    spin = QEInputBuilder(nspin=2, starting_magnetization={"Ni": 0.5}, tot_magnetization=2).build(atoms).render()
    assert "tot_magnetization = 2" in spin
    assert "tot_magnetization" not in QEInputBuilder(nspin=1, tot_magnetization=2).build(atoms).render()
