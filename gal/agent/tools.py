"""Tools the catalysis agent can call, with their JSON schemas.

Each tool takes plain JSON input, acts on the :class:`Session`, and returns a
compact JSON-serialisable result.  Physics checks run automatically after
every structure-building step, and :func:`write_qe_jobs` refuses any
structure whose current geometry has not passed them.  Writing DFT jobs also
asks a human for approval unless the run was started with auto-approval.
"""

from __future__ import annotations

from typing import Any, Callable

from ..catalysis import check_structure, fetch_zeolite, generate_ni_sites, load_framework, place_olefin_eta2
from ..qe import QEInputBuilder, QEJobWriter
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
        "name": "build_ni_sites",
        "description": "Place Al by Si->Al substitution (Löwenstein's rule) and a charge-compensating Ni cation. species 'Ni' = bare Ni2+ on an Al pair; 'NiOH' = [Ni(OH)]+ on one Al. Returns candidate ids, site details and physics-check results.",
        "input_schema": {
            "type": "object",
            "properties": {
                "framework_id": {"type": "string"},
                "species": {"type": "string", "enum": ["Ni", "NiOH"]},
                "max_candidates": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["framework_id", "species"],
        },
    },
    {
        "name": "add_olefin",
        "description": "Add an olefin eta2-bonded (pi-complex) to the Ni of each given structure, oriented into the most open space. Returns new ids and physics-check results.",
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
        "description": "Run the physics checks (atom clashes, Löwenstein, charge balance, Ni anchoring, adsorbate binding) on the given structures.",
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
        "description": "Write spin-polarised Quantum ESPRESSO relax jobs (pw.in, submit.sh, metadata.json) for structures that passed the physics checks. Needs human approval. Use only for the shortlisted structures.",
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
                 cache_dir: str | None = None) -> None:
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

    def _tool_build_ni_sites(self, framework_id: str, species: str, max_candidates: int = 4) -> dict:
        parent = self.session.get(framework_id)
        out = []
        for candidate in generate_ni_sites(parent.atoms, species, max_candidates=max_candidates):
            record = self.session.add(f"{framework_id}_{species}", candidate.atoms, "site", framework_id, candidate.info())
            record.info["ni_index"] = candidate.ni_index
            out.append({"id": record.sid, **candidate.info(), "checks": self._check(record)})
        return {"candidates": out}

    def _tool_add_olefin(self, structure_ids: list[str], molecule: str = "C2H4") -> dict:
        out = []
        for sid in structure_ids:
            parent = self.session.get(sid)
            ni = [i for i, s in enumerate(parent.atoms.get_chemical_symbols()) if s == "Ni"]
            if len(ni) != 1:
                raise ValueError(f"{sid} must contain exactly one Ni (has {len(ni)})")
            atoms, info = place_olefin_eta2(parent.atoms, ni[0], molecule)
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
                         committee_model=self.committee_model if committee else None, relax_steps=relax_steps)
        table = rank(results, {sid: r.atoms.get_chemical_formula() for sid, r in records.items()})
        by_id = {row["structure_id"]: row for row in table}
        for result in results:
            parent = records[result.structure_id]
            info = {**parent.info, "mace_model": f"MACE-MP-0 {self.mace_model}"}
            relaxed = self.session.add(f"{result.structure_id}_mace", result.relaxed, "mace_relaxed", parent.sid, info)
            relaxed.screen = by_id[result.structure_id]
            parent.screen = by_id[result.structure_id]
            by_id[result.structure_id]["relaxed_id"] = relaxed.sid
            by_id[result.structure_id]["relaxed_checks"] = self._check(relaxed)
        return {"model": f"MACE-MP-0 {self.mace_model}", "committee": self.committee_model if committee else None,
                "ranking": table, "note": "Relative energies compare only structures of the same formula. Shortlist, not a result: confirm with DFT."}

    def _tool_write_qe_jobs(self, structure_ids: list[str], reason: str) -> dict:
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
        writer = QEJobWriter(self.qe_builder, jobs_dir=self.session.out_dir / "qe_jobs", slurm=self.slurm)
        written = []
        for record in records:
            builder_calc = self.qe_builder.build(record.atoms, prefix=record.sid, calculation="relax")
            job_dir = writer.write_job(record.atoms, record.sid, metadata={**record.info, "reason": reason,
                                                                          "structure_hash": record.hash,
                                                                          "mace": record.screen})
            (job_dir / "pw.in").write_text(builder_calc.render())
            written.append(str(job_dir))
        return {"written": written, "human_approved": True,
                "settings": {"calculation": "relax", "nspin": 2, "starting_magnetization": {"Ni": 0.5},
                             "vdw_corr": "grimme-d3", "kpts": [1, 1, 1]},
                "note": "Check pseudopotential names and cutoffs for your library before submitting."}

    def _tool_list_structures(self) -> dict:
        return {"structures": [r.summary() for r in self.session.records.values()]}
