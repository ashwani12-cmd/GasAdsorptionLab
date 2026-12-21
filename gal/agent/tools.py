"""Tools the catalysis agent can call, with their JSON schemas.

Each tool takes plain JSON input, acts on the :class:`Session`, and returns a
compact JSON-serialisable result.  Physics checks run automatically after
every structure-building step, and :func:`write_qe_jobs` refuses any
structure whose current geometry has not passed them.  Writing DFT jobs also
asks a human for approval unless the run was started with auto-approval.

Two kinds of host are supported: all-silica zeolite frameworks (Ni placed by
Al substitution) and oxide slabs (Ni grafted on surface O, charge-balanced by
surface OH).  The same ``build_ni_sites``/``add_olefin``/``prescreen_mace``/
``write_qe_jobs`` tools work on both; oxide jobs get DFT+U, spin-labelled
species, a slab k-mesh, dipole correction and fixed bottom layers (whole
stoichiometric units).  Each Ni structure is written in every spin state
(singlet/triplet by default), with bare-site and gas-molecule reference jobs
for the binding energy.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

from ..catalysis import check_structure, fetch_zeolite, generate_ni_sites, load_framework, place_olefin_eta2
from ..catalysis.oxides import OXIDES, TAG_METAL, build_oxide_slab, generate_oxide_ni_sites, is_oxide_host
from ..qe import QEInputBuilder, QEJobWriter
from ..qe.hubbard import DEFAULT_OXIDE_U
from ..vasp import write_vasp_job
from .session import Record, Session

Approver = Callable[[str], bool]

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_framework",
        "description": "Load an all-silica zeolite framework from the IZA database by its three-letter code (e.g. CHA, MFI, FAU), or a framework/MOF from a local structure file. Returns its id and a summary.",
        "input_schema": {
            "type": "object",
            "properties": {
                "iza_code": {"type": "string", "description": "IZA framework type code, e.g. 'CHA'"},
                "path": {"type": "string", "description": "Local CIF/POSCAR path (MOFs or custom frameworks)"},
            },
        },
    },
    {
        "name": "get_oxide_slab",
        "description": "Build a stoichiometric, nonpolar oxide slab (vacuum along z, bottom half fixed). Built in: MgO(100), NiO(100, antiferromagnetic), CeO2(111), ZrO2(111, cubic), TiO2 rutile(110), Al2O3 corundum(0001); or a bulk structure file with Miller indices. Returns the slab id, its layers and termination, and physics-check results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "oxide": {"type": "string", "description": "Built-in oxide name: " + ", ".join(OXIDES)},
                "bulk_path": {"type": "string", "description": "Bulk CIF/POSCAR path instead of a built-in oxide"},
                "miller": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3,
                           "description": "Surface plane; required with bulk_path, optional for built-ins"},
                "min_thickness": {"type": "number", "description": "Minimum slab thickness in Å (defaults per oxide)"},
                "supercell": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
                              "description": "Repeat of the surface cell; default makes each side ≥ 10 Å"},
            },
        },
    },
    {
        "name": "build_ni_sites",
        "description": "Place a charge-balanced Ni site on a host. Zeolite framework: Si->Al substitution (Löwenstein's rule); species 'Ni' = bare Ni2+ on an Al pair, 'NiOH' = [Ni(OH)]+ on one Al. Oxide slab: Ni grafted on surface O of the top surface, compensated by OH- on nearby surface cations (two for 'Ni', one for 'NiOH'), or compensation 'none' for a bare Ni adatom. Returns candidate ids, site details and physics-check results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "framework_id": {"type": "string", "description": "Id of a zeolite framework or an oxide slab"},
                "species": {"type": "string", "enum": ["Ni", "NiOH"]},
                "max_candidates": {"type": "integer", "minimum": 1, "maximum": 8},
                "compensation": {"type": "string", "enum": ["hydroxyl", "none"], "default": "hydroxyl",
                                 "description": "Oxides only: how the Ni charge is balanced"},
            },
            "required": ["framework_id", "species"],
        },
    },
    {
        "name": "add_olefin",
        "description": "Add an olefin eta2-bonded (pi-complex) to the grafted/exchanged Ni of each given structure, oriented into the most open space (on oxides, towards the vacuum). Returns new ids and physics-check results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "structure_ids": {"type": "array", "items": {"type": "string"}},
                "molecule": {"type": "string", "enum": ["C2H4"], "default": "C2H4"},
                "pose": {"type": "integer", "minimum": 0, "maximum": 5, "default": 0,
                         "description": "0 = best orientation; 1, 2, ... = the next genuinely different ones (>= 60 degrees apart). Use when MACE finds the molecule unbound (E_ads > 0) in a pose."},
            },
            "required": ["structure_ids"],
        },
    },
    {
        "name": "check_structures",
        "description": "Run the physics checks on the given structures: atom clashes, charge balance, Ni anchoring, adsorbate binding; plus Löwenstein for zeolites, and slab stoichiometry, dipole and vacuum for oxides.",
        "input_schema": {
            "type": "object",
            "properties": {"structure_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["structure_ids"],
        },
    },
    {
        "name": "prescreen_mace",
        "description": "Relax structures with MACE-MP-0 and rank them by energy within each chemical formula. For structures carrying an adsorbate, also computes the adsorption energy E_ads = E(site+molecule) - E(bare site) - E(molecule), with the bare site and gas molecule relaxed by the same model. A second, smaller MACE model scores the same geometries; a structure is flagged uncertain when the two disagree by more than 0.1 eV on E_ads or on the relative energy. Slow (minutes per structure on CPU).",
        "input_schema": {
            "type": "object",
            "properties": {
                "structure_ids": {"type": "array", "items": {"type": "string"}},
                "relax_steps": {"type": "integer", "minimum": 1, "maximum": 500, "default": 150},
                "committee": {"type": "boolean", "default": True},
                "adsorption_energy": {"type": "boolean", "default": True,
                                      "description": "Also relax the bare sites and gas molecule and compute E_ads"},
            },
            "required": ["structure_ids"],
        },
    },
    {
        "name": "write_qe_jobs",
        "description": "Write spin-polarised Quantum ESPRESSO (and optionally VASP) relax jobs (pw.in or POSCAR/INCAR/KPOINTS, submit.sh, metadata.json) for structures that passed the physics checks. Oxide jobs automatically get DFT+U (Materials Project U values), antiferromagnetic species where present, a slab k-mesh, dipole correction and fixed bottom layers. Every Ni structure gets one job per spin state (default singlet, tot_magnetization 0, and triplet, 2). Unless references=false, also writes the bare-site job (adsorbate removed) for each complex and one gas-molecule job, so the binding energy can be computed. Needs human approval. Use only for the shortlisted structures.",
        "input_schema": {
            "type": "object",
            "properties": {
                "structure_ids": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string", "description": "Why these structures deserve DFT"},
                "references": {"type": "boolean", "default": True,
                               "description": "Also write the bare-site and gas-molecule reference jobs needed for the binding energy"},
                "codes": {"type": "array", "items": {"type": "string", "enum": ["qe", "vasp"]}, "default": ["qe"],
                          "description": "DFT codes to write inputs for (same settings in both)"},
            },
            "required": ["structure_ids", "reason"],
        },
    },
    {
        "name": "import_dft_results",
        "description": "Read finished DFT jobs of this run (QE pw.out or VASP OUTCAR), compute the DFT binding energy BE = E(complex) - E(bare site) - E(molecule) using each structure's lowest-energy spin state, compare it with the MACE E_ads, flag errors above 0.1 eV, and append the DFT frames to training_set.extxyz for fine-tuning the MLIP. Jobs still running are reported as pending.",
        "input_schema": {"type": "object", "properties": {
            "final_frames_only": {"type": "boolean", "default": False,
                                  "description": "Append only each job's last frame instead of the whole relaxation"}}},
    },
    {
        "name": "list_structures",
        "description": "List all structures in this run with their kind, parent, check status and MACE results.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


class Toolbox:
    """Executes tool calls against a :class:`Session`."""

    def __init__(self, session: Session, approve: Approver | None = None, qe_builder: QEInputBuilder | None = None,
                 slurm: dict | None = None, mace_model: str = "medium", committee_model: str = "small",
                 cache_dir: str | None = None, hubbard_u: dict[str, float] | None = None,
                 progress: Callable[[dict], None] | None = None,
                 spin_states: dict[str, float] | None = None, write_references: bool = True,
                 gas_box: float = 15.0) -> None:
        """``spin_states`` maps a label to QE ``tot_magnetization``; every Ni structure gets one job per
        entry (default singlet 0 and triplet 2 for Ni2+ d8).  Pass ``{}`` for one unconstrained job.
        ``write_references`` adds the bare-site and gas-molecule jobs a binding energy needs."""
        self.session = session
        self.approve = approve
        self.qe_builder = qe_builder or QEInputBuilder(
            ecutwfc=50, ecutrho=400, kpts=(1, 1, 1), nspin=2, starting_magnetization={"Ni": 0.5},
            vdw_corr="grimme-d3", smearing="mv", degauss=0.01,
        )
        self.slurm = slurm or {"cores": 64, "walltime": "24:00:00"}
        self.mace_model = mace_model
        self.committee_model = committee_model
        self.cache_dir = cache_dir
        self.hubbard_u = dict(DEFAULT_OXIDE_U if hubbard_u is None else hubbard_u)
        self.progress = progress
        self.spin_states = {"singlet": 0, "triplet": 2} if spin_states is None else dict(spin_states)
        self.write_references = write_references
        self.gas_box = gas_box

    # ------------------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            raise ValueError(f"unknown tool {name!r}")
        result = handler(**arguments)
        self.session.log("tool_call", {"tool": name, "input": arguments, "output": result})
        return result

    def _check(self, record: Record) -> dict:
        ads = record.info.get("adsorbate_indices")
        report = check_structure(record.atoms, expect_ni="Ni" in record.atoms.get_chemical_symbols(), adsorbate_indices=ads)
        record.checks[record.hash] = report.as_dict()
        return report.as_dict()

    # ------------------------------------------------------------------
    def _tool_get_framework(self, iza_code: str | None = None, path: str | None = None) -> dict:
        if bool(iza_code) == bool(path):
            raise ValueError("give exactly one of iza_code or path")
        framework = fetch_zeolite(iza_code, cache_dir=self.cache_dir) if iza_code else load_framework(path)
        record = self.session.add(framework.name, framework.atoms, "framework", info={"source": framework.source})
        return {"framework_id": record.sid, **framework.summary()}

    def _tool_get_oxide_slab(self, oxide: str | None = None, bulk_path: str | None = None,
                             miller: list[int] | None = None, min_thickness: float | None = None,
                             supercell: list[int] | None = None) -> dict:
        if bool(oxide) == bool(bulk_path):
            raise ValueError("give exactly one of oxide or bulk_path")
        slab = build_oxide_slab(oxide or bulk_path, miller=tuple(miller) if miller else None,
                                min_thickness=min_thickness, supercell=tuple(supercell) if supercell else None)
        stem = f"{slab.name}_{''.join(str(x) for x in slab.miller)}"
        record = self.session.add(stem, slab.atoms, "slab", info={"source": oxide or bulk_path, **slab.summary()})
        return {"slab_id": record.sid, **slab.summary(), "checks": self._check(record)}

    def _tool_build_ni_sites(self, framework_id: str, species: str, max_candidates: int = 4,
                             compensation: str = "hydroxyl") -> dict:
        parent = self.session.get(framework_id)
        out = []
        if is_oxide_host(parent.atoms):
            candidates = generate_oxide_ni_sites(parent.atoms, species, max_candidates=max_candidates,
                                                 compensation=compensation)
        else:
            if compensation != "hydroxyl":
                raise ValueError("compensation applies to oxide slabs only; zeolite sites are balanced by Al")
            candidates = generate_ni_sites(parent.atoms, species, max_candidates=max_candidates)
        for candidate in candidates:
            record = self.session.add(f"{framework_id}_{species}", candidate.atoms, "site", framework_id, candidate.info())
            record.info["ni_index"] = candidate.ni_index
            out.append({"id": record.sid, **candidate.info(), "checks": self._check(record)})
        return {"candidates": out}

    def _site_model(self, record: Record) -> str | None:
        """The site model ("Ni2+", "NiOH+", ...) of a record, looked up along its lineage if needed."""
        seen = set()
        while record is not None and record.sid not in seen:
            seen.add(record.sid)
            if record.info.get("species"):
                return record.info["species"]
            record = self.session.records.get(record.parent) if record.parent else None
        return None

    @staticmethod
    def _metal_index(atoms) -> int:
        """The grafted/exchanged Ni: tagged 1 on oxides; the only Ni in a zeolite."""
        tags = atoms.get_tags()
        symbols = atoms.get_chemical_symbols()
        tagged = [i for i, s in enumerate(symbols) if s == "Ni" and tags[i] == TAG_METAL]
        if len(tagged) == 1:
            return tagged[0]
        ni = [i for i, s in enumerate(symbols) if s == "Ni"]
        if len(ni) != 1:
            raise ValueError(f"structure must contain exactly one site Ni (has {len(ni)} Ni, {len(tagged)} tagged)")
        return ni[0]

    def _tool_add_olefin(self, structure_ids: list[str], molecule: str = "C2H4", pose: int = 0) -> dict:
        out = []
        for sid in structure_ids:
            parent = self.session.get(sid)
            atoms, info = place_olefin_eta2(parent.atoms, self._metal_index(parent.atoms), molecule, pose=pose)
            # keep the site description (species, host, site label) on the new structure
            info = {**{k: parent.info[k] for k in ("species", "host", "site", "ni_index") if k in parent.info},
                    **info}
            record = self.session.add(f"{sid}_{molecule}", atoms, "site+adsorbate", sid, info)
            out.append({"id": record.sid, **info, "checks": self._check(record)})
        return {"structures": out}

    def _tool_check_structures(self, structure_ids: list[str]) -> dict:
        return {sid: self._check(self.session.get(sid)) for sid in structure_ids}

    def _tool_prescreen_mace(self, structure_ids: list[str], relax_steps: int = 150, committee: bool = True,
                             adsorption_energy: bool = True) -> dict:
        from ..catalysis.mlip import adsorption_energies, rank, screen

        records = {sid: self.session.get(sid) for sid in structure_ids}
        failing = [sid for sid, r in records.items() if not (r.current_check() or self._check(r))["passed"]]
        if failing:
            raise ValueError(f"fix or drop structures that fail the physics checks first: {failing}")
        results = screen({sid: r.atoms for sid, r in records.items()}, model=self.mace_model,
                         committee_model=self.committee_model if committee else None, relax_steps=relax_steps,
                         progress=self.progress)
        table = rank(results, {sid: r.atoms.get_chemical_formula() for sid, r in records.items()})
        by_id = {row["structure_id"]: row for row in table}
        for result in results:
            parent = records[result.structure_id]
            info = {**parent.info, "mace_model": f"MACE-MP-0 {self.mace_model}"}
            relaxed = self.session.add(f"{result.structure_id}_mace", result.relaxed, "mace_relaxed", parent.sid, info)
            relaxed.screen = by_id[result.structure_id]
            parent.screen = by_id[result.structure_id]
            by_id[result.structure_id]["site_model"] = self._site_model(parent)
            by_id[result.structure_id]["relaxed_id"] = relaxed.sid
            by_id[result.structure_id]["relaxed_checks"] = self._check(relaxed)
        if adsorption_energy:
            complexes = {}
            for result in results:
                parent = records[result.structure_id]
                ads = parent.info.get("adsorbate_indices")
                if ads and parent.info.get("adsorbate"):
                    complexes[result.structure_id] = (result.relaxed, list(ads), parent.info["adsorbate"],
                                                      result.energy_eV, result.committee_energy_eV)
            if complexes:
                eads, bare_sites = adsorption_energies(
                    complexes, model=self.mace_model, committee_model=self.committee_model if committee else None,
                    relax_steps=relax_steps, gas_box=self.gas_box, progress=self.progress)
                for sid, values in eads.items():
                    row = by_id[sid]
                    row.update(values)
                    spread = values.get("E_ads_spread_eV")
                    row["uncertain"] = bool(row["uncertain"] or (spread is not None and spread > 0.10))
                    row["pose"] = records[sid].info.get("pose", 0)
                    if values["E_ads_eV"] > 0:
                        row["unbound"] = True
                        row["note"] = ("E_ads > 0: the molecule is not bound in this pose (often wedged against the "
                                       "framework); try add_olefin with another pose before sending it to DFT")
                    relaxed_id = row["relaxed_id"]
                    info = {k: v for k, v in records[sid].info.items()
                            if k not in ("adsorbate_indices", "binding_mode", "metal_C_distances_A",
                                         "closest_framework_contact_A", "open_space_clearance_A")}
                    info.update({"role": "bare_site_reference", "reference_for": relaxed_id,
                                 "mace_model": f"MACE-MP-0 {self.mace_model}"})
                    bare = self.session.add(f"{relaxed_id}_bare", bare_sites[sid], "mace_relaxed_bare", relaxed_id, info)
                    row["bare_id"] = bare.sid
                    row["bare_checks_passed"] = self._check(bare)["passed"]
        self._write_report()
        return {"model": f"MACE-MP-0 {self.mace_model}", "committee": self.committee_model if committee else None,
                "ranking": table, "note": "E_ads (eV, negative = binds) uses the bare site and gas molecule relaxed "
                "by the same model. Relative energies compare only structures of the same formula (on oxides, "
                "Ni2+ + 2 OH and [NiOH]+ + 1 OH share a formula, so they are ranked as isomers). Shortlist, not a "
                "result: confirm with DFT. Check relaxed_checks: a structure whose atoms moved into a different "
                "bonding pattern fails them."}

    def _tool_write_qe_jobs(self, structure_ids: list[str], reason: str, references: bool | None = None,
                            codes: list[str] | None = None) -> dict:
        if not structure_ids:
            return {"written": [], "note": "no structures given; nothing to write"}
        records = [self.session.get(sid) for sid in structure_ids]
        blocked = {}
        for record in records:
            check = record.current_check() or self._check(record)
            if not check["passed"]:
                blocked[record.sid] = check["errors"]
        if blocked:
            return {"written": [], "blocked_by_physics_checks": blocked}
        with_refs = self.write_references if references is None else bool(references)
        bare, molecules, ref_problems = ([], [], {})
        if with_refs:
            bare, molecules, ref_problems = self._reference_records(records)
        codes = [c.lower() for c in (codes or ["qe"])]
        unknown = sorted(set(codes) - {"qe", "vasp"})
        if unknown:
            raise ValueError(f"unknown DFT code(s) {unknown}; use 'qe' and/or 'vasp'")
        request = f"Write {'/'.join(c.upper() for c in codes)} DFT jobs for {structure_ids}? Reason given: {reason}"
        if bare or molecules:
            request += (f" Also writes {len(bare)} bare-site and {len(molecules)} gas-molecule reference job(s) "
                        "for the binding energy.")
        approved = True if self.approve is None else bool(self.approve(request))
        self.session.log("human_decision", {"request": request, "approved": approved}, actor="human")
        if not approved:
            return {"written": [], "human_approved": False, "note": "A human declined; ask what to change or stop."}
        written = []
        settings = {}
        jobs_dir = self.session.out_dir / "qe_jobs"
        for record in [*records, *bare]:
            for spin_label, tot_mag in self._spin_states_for(record.atoms):
                builder = self._builder_for(record.atoms, tot_magnetization=tot_mag)
                name = record.sid if spin_label is None else f"{record.sid}_{spin_label}"
                writer = QEJobWriter(builder, jobs_dir=jobs_dir, slurm=self.slurm)
                metadata = {**record.info, "reason": reason, "structure_hash": record.hash, "structure_id": record.sid,
                            "mace": record.screen, "role": record.info.get("role", "site"),
                            "spin_state": spin_label, "tot_magnetization": tot_mag}
                if "qe" in codes:
                    job_dir = writer.write_job(record.atoms, name, calculation="relax", metadata=metadata)
                    written.append(str(job_dir))
                if "vasp" in codes:
                    vasp_dir = write_vasp_job(record.atoms, jobs_dir.parent / "vasp_jobs" / name,
                                              builder.configuration(record.atoms, name, "relax"),
                                              metadata=metadata, slurm=self.slurm)
                    written.append(str(vasp_dir))
                    if "qe" not in codes:
                        job_dir = vasp_dir
                config = builder.configuration(record.atoms, job_dir.name, "relax")
                qe = config["qe"]
                settings[job_dir.name] = {
                    "kpts": config["kpoints"]["scf"],
                    "starting_magnetization": qe.get("starting_magnetization"),
                    "tot_magnetization": qe.get("tot_magnetization"),
                    "hubbard_U": (config.get("hubbard") or {}).get("U"),
                    "dipole_correction": bool(qe.get("dipfield")),
                    "n_fixed_atoms": len(qe.get("fixed_atoms") or []),
                }
        for record in molecules:
            builder = self._molecule_builder()
            writer = QEJobWriter(builder, jobs_dir=jobs_dir, slurm=self.slurm)
            metadata = {**record.info, "reason": reason, "structure_hash": record.hash, "structure_id": record.sid}
            if "qe" in codes:
                job_dir = writer.write_job(record.atoms, record.sid, calculation="relax", metadata=metadata)
                written.append(str(job_dir))
            if "vasp" in codes:
                vasp_dir = write_vasp_job(record.atoms, jobs_dir.parent / "vasp_jobs" / record.sid,
                                          builder.configuration(record.atoms, record.sid, "relax"),
                                          metadata=metadata, slurm=self.slurm)
                written.append(str(vasp_dir))
                if "qe" not in codes:
                    job_dir = vasp_dir
            settings[job_dir.name] = {"kpts": [1, 1, 1], "nspin": 1, "box_A": round(float(record.atoms.cell[0, 0]), 2)}
        result = {"written": written, "human_approved": True,
                  "common": {"calculation": "relax", "vdw_corr": self.qe_builder.vdw_corr,
                             "ecutwfc": self.qe_builder.ecutwfc, "ecutrho": self.qe_builder.ecutrho},
                  "per_job": settings,
                  "note": "Binding energy: BE = E(site+adsorbate) - E(bare site) - E(gas molecule), each at its "
                          "lowest-energy spin state (or compare like-for-like spin states). Check cutoffs and U "
                          "values against your setup before submitting (DFT+U needs QE >= 7.1 for the HUBBARD card)."}
        if self.spin_states:
            result["spin_states"] = dict(self.spin_states)
        if ref_problems:
            result["reference_problems"] = ref_problems
        missing = {}
        for job in written:
            meta = json.loads((Path(job) / "metadata.json").read_text())
            if meta.get("missing_pseudopotentials"):
                missing.update(meta["missing_pseudopotentials"])
        if missing:
            result["missing_pseudopotentials"] = missing
        result["codes"] = codes
        self._write_report()
        return result

    def _tool_import_dft_results(self, final_frames_only: bool = False) -> dict:
        from .dft_results import import_dft_results

        out = import_dft_results(self.session, all_frames=not final_frames_only)
        self._write_report()
        return out

    def _write_report(self) -> None:
        """Refresh report.md and ranking.png in the run folder (never fails the tool call)."""
        from .report import write_report

        try:
            write_report(self.session)
        except Exception as exc:  # a report problem must not break the workflow
            self.session.log("report_failed", {"error": f"{type(exc).__name__}: {exc}"})

    def _spin_states_for(self, atoms) -> list[tuple[str | None, float | None]]:
        """(label, tot_magnetization) pairs: every configured spin state for a structure with Ni, else one job."""
        if self.spin_states and "Ni" in atoms.get_chemical_symbols():
            return list(self.spin_states.items())
        return [(None, None)]

    def _reference_records(self, records: list[Record]) -> tuple[list[Record], list[Record], dict]:
        """Bare-site and gas-molecule reference records for every structure carrying an adsorbate.

        The bare site is the (MACE-relaxed) complex with the adsorbate removed, so it shares the
        complex's slab/framework geometry, fixed atoms and settings; DFT relaxes it from there.
        Records are made once and reused, so repeated calls do not duplicate them.
        """
        from ase import Atoms

        from ..gas import Gas

        bare, molecules, problems = [], [], {}
        seen_molecules: set[str] = set()
        existing = {(r.parent, r.kind): r for r in self.session.records.values()
                    if r.kind in ("bare_reference", "gas_reference")}
        for record in records:
            ads = record.info.get("adsorbate_indices")
            if not ads:
                continue
            key = (record.sid, "bare_reference")
            if key in existing:
                ref = existing[key]
            else:
                mace_bare = next((r for r in self.session.records.values()
                                  if r.kind == "mace_relaxed_bare" and r.parent == record.sid), None)
                if mace_bare is not None:  # start DFT from the MACE-relaxed bare site
                    atoms = mace_bare.atoms.copy()
                    atoms.calc = None
                else:
                    atoms = record.atoms.copy()
                    del atoms[sorted(int(i) for i in ads)]
                info = {k: v for k, v in record.info.items()
                        if k not in ("adsorbate_indices", "adsorbate", "binding_mode", "metal_C_distances_A",
                                     "closest_framework_contact_A", "open_space_clearance_A")}
                info.update({"role": "bare_site_reference", "reference_for": record.sid})
                ref = self.session.add(f"{record.sid}_bare", atoms, "bare_reference", record.sid, info)
                existing[key] = ref
            check = ref.current_check() or self._check(ref)
            if check["passed"]:
                bare.append(ref)
            else:
                problems[ref.sid] = check["errors"]
            formula = str(record.info.get("adsorbate") or "")
            if formula and formula not in seen_molecules:
                seen_molecules.add(formula)
                prior = next((r for r in self.session.records.values()
                              if r.kind == "gas_reference" and r.info.get("adsorbate") == formula), None)
                if prior is None:
                    mol = Gas(formula).atoms.copy()
                    box = self.gas_box
                    mol = Atoms(mol.get_chemical_symbols(), positions=mol.positions, cell=[box, box, box], pbc=True)
                    mol.center()
                    prior = self.session.add(f"{formula}_gas", mol, "gas_reference", None,
                                             {"role": "gas_molecule_reference", "adsorbate": formula, "box_A": box})
                molecules.append(prior)
        return bare, molecules, problems

    def _molecule_builder(self) -> QEInputBuilder:
        """Closed-shell molecule in a box: Gamma point, no spin, same cutoffs, pseudopotentials and vdW."""
        base = self.qe_builder
        return QEInputBuilder(
            pseudo_dir=base.pseudo_dir, ecutwfc=base.ecutwfc, ecutrho=base.ecutrho, kpts=(1, 1, 1), xc=base.xc,
            pseudopotentials=base.pseudopotentials, occupations=base.occupations, conv_thr=base.conv_thr,
            smearing=base.smearing, degauss=base.degauss, vdw_corr=base.vdw_corr, nspin=1,
        )

    def _builder_for(self, atoms, tot_magnetization: float | None = None) -> QEInputBuilder:
        """The run's QE settings, plus slab settings for oxide hosts and an optional fixed net spin."""
        base = self.qe_builder
        if not is_oxide_host(atoms):
            if tot_magnetization is None:
                return base
            builder = copy.copy(base)
            builder.tot_magnetization = tot_magnetization
            return builder
        return QEInputBuilder(
            pseudo_dir=base.pseudo_dir, ecutwfc=base.ecutwfc, ecutrho=base.ecutrho, kpts=base.kpts, xc=base.xc,
            pseudopotentials=base.pseudopotentials, occupations=base.occupations, conv_thr=base.conv_thr,
            smearing=base.smearing, degauss=base.degauss, vdw_corr=base.vdw_corr, nspin=2,
            starting_magnetization={"Ni": 0.5, **base.starting_magnetization}, tot_charge=base.tot_charge,
            tot_magnetization=tot_magnetization,
            hubbard_u=self.hubbard_u, dipole_correction=True, fix_constrained_atoms=True, slab_k_density=25.0,
        )

    def _tool_list_structures(self) -> dict:
        return {"structures": [r.summary() for r in self.session.records.values()]}
