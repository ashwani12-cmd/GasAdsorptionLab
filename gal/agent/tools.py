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
species, a slab k-mesh, dipole correction and fixed bottom layers.
"""

from __future__ import annotations

from typing import Any, Callable

from ..catalysis import check_structure, fetch_zeolite, generate_ni_sites, load_framework, place_olefin_eta2
from ..catalysis.oxides import OXIDES, TAG_METAL, build_oxide_slab, generate_oxide_ni_sites, is_oxide_host
from ..qe import QEInputBuilder, QEJobWriter
from ..qe.hubbard import DEFAULT_OXIDE_U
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
        "description": "Relax the given structures with the MACE-MP-0 foundation model, re-score with a second model size as a committee, and rank candidates of the same composition. Relaxed structures are stored under new ids and re-checked. A shortlist, not a final answer.",
        "input_schema": {
            "type": "object",
            "properties": {
                "structure_ids": {"type": "array", "items": {"type": "string"}},
                "relax_steps": {"type": "integer", "minimum": 0, "maximum": 500, "default": 150},
                "committee": {"type": "boolean", "default": True},
            },
            "required": ["structure_ids"],
        },
    },
    {
        "name": "write_qe_jobs",
        "description": "Write spin-polarised Quantum ESPRESSO relax jobs (pw.in, submit.sh, metadata.json) for structures that passed the physics checks. Oxide jobs automatically get DFT+U (Materials Project U values), antiferromagnetic species where present, a slab k-mesh, dipole correction and fixed bottom layers. Needs human approval. Use only for the shortlisted structures.",
        "input_schema": {
            "type": "object",
            "properties": {
                "structure_ids": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string", "description": "Why these structures deserve DFT"},
            },
            "required": ["structure_ids", "reason"],
        },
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
                 progress: Callable[[dict], None] | None = None) -> None:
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

    def _tool_add_olefin(self, structure_ids: list[str], molecule: str = "C2H4") -> dict:
        out = []
        for sid in structure_ids:
            parent = self.session.get(sid)
            atoms, info = place_olefin_eta2(parent.atoms, self._metal_index(parent.atoms), molecule)
            record = self.session.add(f"{sid}_{molecule}", atoms, "site+adsorbate", sid, info)
            out.append({"id": record.sid, **info, "checks": self._check(record)})
        return {"structures": out}

    def _tool_check_structures(self, structure_ids: list[str]) -> dict:
        return {sid: self._check(self.session.get(sid)) for sid in structure_ids}

    def _tool_prescreen_mace(self, structure_ids: list[str], relax_steps: int = 150, committee: bool = True) -> dict:
        from ..catalysis.mlip import rank, screen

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
            by_id[result.structure_id]["site_model"] = parent.info.get("species")
            by_id[result.structure_id]["relaxed_id"] = relaxed.sid
            by_id[result.structure_id]["relaxed_checks"] = self._check(relaxed)
        return {"model": f"MACE-MP-0 {self.mace_model}", "committee": self.committee_model if committee else None,
                "ranking": table, "note": "Relative energies compare only structures of the same formula (on oxides, "
                "Ni2+ + 2 OH and [NiOH]+ + 1 OH share a formula, so they are ranked as isomers). Shortlist, not a "
                "result: confirm with DFT. Check relaxed_checks: a structure whose atoms moved into a different "
                "bonding pattern fails them."}

    def _tool_write_qe_jobs(self, structure_ids: list[str], reason: str) -> dict:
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
        request = f"Write DFT jobs for {structure_ids}? Reason given: {reason}"
        approved = True if self.approve is None else bool(self.approve(request))
        self.session.log("human_decision", {"request": request, "approved": approved}, actor="human")
        if not approved:
            return {"written": [], "human_approved": False, "note": "A human declined; ask what to change or stop."}
        written = []
        settings = {}
        for record in records:
            builder = self._builder_for(record.atoms)
            writer = QEJobWriter(builder, jobs_dir=self.session.out_dir / "qe_jobs", slurm=self.slurm)
            job_dir = writer.write_job(record.atoms, record.sid, calculation="relax",
                                       metadata={**record.info, "reason": reason, "structure_hash": record.hash,
                                                 "mace": record.screen})
            written.append(str(job_dir))
            config = builder.configuration(record.atoms, record.sid, "relax")
            qe = config["qe"]
            settings[record.sid] = {
                "kpts": config["kpoints"]["scf"],
                "starting_magnetization": qe.get("starting_magnetization"),
                "hubbard_U": (config.get("hubbard") or {}).get("U"),
                "dipole_correction": bool(qe.get("dipfield")),
                "n_fixed_atoms": len(qe.get("fixed_atoms") or []),
            }
        return {"written": written, "human_approved": True,
                "common": {"calculation": "relax", "nspin": 2, "vdw_corr": builder.vdw_corr,
                           "ecutwfc": builder.ecutwfc, "ecutrho": builder.ecutrho},
                "per_job": settings,
                "note": "Check pseudopotential names, cutoffs and U values against your setup before submitting "
                        "(DFT+U needs QE >= 7.1 for the HUBBARD card)."}

    def _builder_for(self, atoms) -> QEInputBuilder:
        """The run's QE settings, plus slab settings for oxide hosts."""
        base = self.qe_builder
        if not is_oxide_host(atoms):
            return base
        return QEInputBuilder(
            pseudo_dir=base.pseudo_dir, ecutwfc=base.ecutwfc, ecutrho=base.ecutrho, kpts=base.kpts, xc=base.xc,
            pseudopotentials=base.pseudopotentials, occupations=base.occupations, conv_thr=base.conv_thr,
            smearing=base.smearing, degauss=base.degauss, vdw_corr=base.vdw_corr, nspin=2,
            starting_magnetization={"Ni": 0.5, **base.starting_magnetization}, tot_charge=base.tot_charge,
            hubbard_u=self.hubbard_u, dipole_correction=True, fix_constrained_atoms=True, slab_k_density=25.0,
        )

    def _tool_list_structures(self) -> dict:
        return {"structures": [r.summary() for r in self.session.records.values()]}
