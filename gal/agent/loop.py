"""The catalysis agent: Claude plans, GasAdsorptionLab tools act, physics checks gate.

Hosts: all-silica zeolite frameworks and oxide slabs (see ``gal.catalysis.oxides``).

:class:`CatalysisAgent` runs a tool-use loop with the Anthropic API, or with a
local open-weights model through :class:`gal.agent.local_llm.OpenAICompatibleClient`
(Ollama, llama.cpp, vLLM; pass it as ``client``).  The model
chooses the next tool from the previous result; every call is logged to the
run's ``provenance.jsonl``; tool errors go back to the model so it can
recover; writing DFT jobs needs human approval.

:func:`run_fixed_workflow` runs the same tools in a fixed order without an
LLM.  It needs no API key and is the baseline to benchmark the agent against.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .session import Session
from .tools import TOOL_SCHEMAS, Approver, Toolbox

DEFAULT_MODEL = os.environ.get("GAL_AGENT_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You are a computational-catalysis assistant driving the GasAdsorptionLab toolkit.
Your job: turn a screening goal for single Ni sites in zeolites or on oxide surfaces into a small, defensible set of DFT jobs.

Rules you must follow:
1. Charge balance decides the site model.
   Zeolites (get_framework): bare Ni2+ needs an Al pair (species "Ni"); [Ni(OH)]+ needs one Al ("NiOH").
   Oxides (get_oxide_slab first): Ni is grafted on surface O and balanced by OH- on nearby surface cations (two for "Ni", one for "NiOH"). Use compensation "none" (bare adatom) only if the goal asks for it; its oxidation state is then set by the support.
   Build both species unless the goal says otherwise. MOFs can be loaded, but Ni sites cannot yet be built on MOF nodes: say so rather than improvising.
2. Every structure is checked automatically. Never move on with a structure whose checks failed; drop it or rebuild it and say why. Read the notes of each site: some starting geometries are compromises.
3. Pre-screen with MACE-MP-0 before proposing DFT. It returns the adsorption energy E_ads (bare site and gas molecule relaxed by the same model) and a two-model spread; compare total energies only within the same chemical formula. E_ads > 0 means the molecule is not bound in that pose: rebuild it with add_olefin pose=1 (then 2) and screen again before sending it to DFT.
4. MACE-MP-0 is a foundation model: open-shell Ni and bond-breaking chemistry lie partly outside its training data. Treat its ranking as a shortlist. Send to DFT the lowest-energy candidate(s) of each formula AND any candidate flagged "uncertain" by the committee.
5. Ask for DFT only through write_qe_jobs, give a one-line scientific reason, and expect a human to approve or decline. Oxide jobs get DFT+U, spin-labelled species, a slab k-mesh, dipole correction and fixed bottom layers automatically; report the U values used.
6. Keep tool calls economical: do not rebuild what already exists; use list_structures if you lose track. When DFT jobs of this run have finished, import_dft_results computes DFT binding energies, the MACE error, and appends training data; report what it found.
7. Finish with a short report: what you built, what was rejected and why, the MACE shortlist with adsorption energies and spreads, which jobs were written, and the caveats a referee would raise (for oxides include: lattice constant used, slab thickness, U values, compensating-OH model).
"""


class CatalysisAgent:
    """Claude tool-use loop over :class:`Toolbox`."""

    def __init__(self, session: Session, toolbox: Toolbox | None = None, client: Any = None,
                 model: str = DEFAULT_MODEL, max_turns: int = 30, max_tokens: int = 4096,
                 approve: Approver | None = None) -> None:
        self.session = session
        self.toolbox = toolbox or Toolbox(session, approve=approve)
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError("The agent needs: pip install anthropic (and ANTHROPIC_API_KEY set)") from exc
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.max_turns = max_turns
        self.max_tokens = max_tokens

    def run(self, goal: str) -> str:
        self.session.log("goal", {"goal": goal, "model": self.model}, actor="human")
        messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
        for turn in range(self.max_turns):
            response = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS, messages=messages,
            )
            messages.append({"role": "assistant", "content": [_block_to_dict(b) for b in response.content]})
            text = "".join(getattr(b, "text", "") for b in response.content if getattr(b, "type", "") == "text")
            if text.strip():
                self.session.log("agent_message", {"turn": turn, "text": text})
            if response.stop_reason != "tool_use":
                self.session.log("finish", {"turn": turn, "stop_reason": response.stop_reason})
                self.session.write_summary()
                return text
            results = []
            for block in response.content:
                if getattr(block, "type", "") != "tool_use":
                    continue
                try:
                    output = self.toolbox.call(block.name, dict(block.input))
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output, default=str)})
                except Exception as exc:  # errors go back to the model so it can recover
                    self.session.log("tool_error", {"tool": block.name, "input": dict(block.input), "error": repr(exc)})
                    results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True, "content": f"{type(exc).__name__}: {exc}"})
            messages.append({"role": "user", "content": results})
        self.session.log("finish", {"stop_reason": "max_turns"})
        self.session.write_summary()
        return "Stopped: reached the maximum number of turns."


def _block_to_dict(block: Any) -> dict[str, Any]:
    kind = getattr(block, "type", None)
    if kind == "text":
        return {"type": "text", "text": block.text}
    if kind == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input)}
    if hasattr(block, "model_dump"):
        return block.model_dump()
    return dict(block)


def run_fixed_workflow(session: Session, iza_code: str | None = None, path: str | None = None,
                       species: tuple[str, ...] = ("Ni", "NiOH"), max_candidates: int = 3,
                       molecule: str = "C2H4", use_mace: bool = True, relax_steps: int = 150,
                       top_k: int = 1, approve: Approver | None = None, toolbox: Toolbox | None = None,
                       oxide: str | None = None, bulk_path: str | None = None, miller: list[int] | None = None,
                       compensation: str = "hydroxyl", codes: list[str] | None = None,
                       max_pose_retries: int = 2) -> dict:
    """Run the screening pipeline in a fixed order, without an LLM.

    The host is a zeolite (``iza_code`` or ``path``) or an oxide slab
    (``oxide`` name, or ``bulk_path`` with ``miller``).  Picks the ``top_k``
    lowest-energy MACE candidates per formula plus every candidate the
    committee flags as uncertain, then writes their DFT jobs.
    """
    tools = toolbox or Toolbox(session, approve=approve)
    session.log("goal", {"goal": "fixed workflow", "species": species, "molecule": molecule}, actor="script")
    if oxide or bulk_path:
        host = tools.call("get_oxide_slab", {k: v for k, v in {"oxide": oxide, "bulk_path": bulk_path,
                                                                 "miller": miller}.items() if v})
        host_id = host["slab_id"]
        extra = {"compensation": compensation}
    else:
        host = tools.call("get_framework", {"iza_code": iza_code} if iza_code else {"path": path})
        host_id = host["framework_id"]
        extra = {}
    ready: list[str] = []
    for sp in species:
        sites = tools.call("build_ni_sites", {"framework_id": host_id, "species": sp,
                                              "max_candidates": max_candidates, **extra})
        good = [c["id"] for c in sites["candidates"] if c["checks"]["passed"]]
        if not good:
            continue
        with_mol = tools.call("add_olefin", {"structure_ids": good, "molecule": molecule})
        ready += [s["id"] for s in with_mol["structures"] if s["checks"]["passed"]]
    report: dict[str, Any] = {"host": host, "screened": ready}
    if not ready:
        report["jobs"] = {"written": []}
        session.write_summary()
        return report
    if use_mace:
        ranking = tools.call("prescreen_mace", {"structure_ids": ready, "relax_steps": relax_steps})["ranking"]
        # A pose where MACE finds the molecule unbound (E_ads > 0) is retried in other orientations.
        for attempt in range(1, max_pose_retries + 1):
            unbound = [row for row in ranking if row.get("unbound") and row.get("pose", 0) == attempt - 1
                       and not _has_bound_pose(ranking, row)]
            if not unbound:
                break
            sites = sorted({session.get(row["structure_id"]).parent for row in unbound})
            session.log("retry_pose", {"pose": attempt, "sites": sites,
                                       "reason": "MACE E_ads > 0: molecule not bound in the previous pose"},
                        actor="script")
            try:
                retried = tools.call("add_olefin", {"structure_ids": sites, "molecule": molecule, "pose": attempt})
            except ValueError:
                break
            new_ids = [s["id"] for s in retried["structures"] if s["checks"]["passed"]]
            if not new_ids:
                session.log("retry_pose_failed", {"pose": attempt, "sites": sites,
                                                  "reason": "no other orientation fits: "
                                                  + "; ".join(e for s in retried["structures"]
                                                              for e in s["checks"]["errors"])[:300]},
                            actor="script")
                break
            ranking = ranking + tools.call("prescreen_mace", {"structure_ids": new_ids,
                                                              "relax_steps": relax_steps})["ranking"]
        chosen = choose_for_dft(ranking, top_k)
        report["ranking"] = ranking
    else:
        chosen = ready
    session.write_summary()
    if not chosen:
        failed = {row["relaxed_id"]: row["relaxed_checks"]["errors"] for row in report.get("ranking", [])}
        report["jobs"] = {"written": [], "note": "no structure passed the physics checks after MACE relaxation; "
                                                 "nothing was sent to DFT", "failed_after_relaxation": failed}
        session.log("no_dft_candidates", {"failed_after_relaxation": failed})
        tools._write_report()
        return report
    report["jobs"] = tools.call("write_qe_jobs", {"structure_ids": chosen, "codes": codes or ["qe"],
                                                  "reason": "lowest MACE-MP-0 energy per site model and formula, plus committee-flagged candidates"})
    session.write_summary()
    return report


def _has_bound_pose(ranking: list[dict], row: dict) -> bool:
    """Whether another pose of the same site already binds (E_ads <= 0)."""
    site = row["structure_id"].rsplit("_", 2)[0]  # <site>_<molecule>_<n>
    return any(other is not row and other["structure_id"].rsplit("_", 2)[0] == site and not other.get("unbound")
               and other.get("E_ads_eV") is not None for other in ranking)


def choose_for_dft(ranking: list[dict], top_k: int = 1) -> list[str]:
    """Relaxed ids to send to DFT: per formula and site model, the ``top_k`` lowest-energy candidates
    that still pass the physics checks after relaxation, plus every committee-flagged one.

    Grouping by site model as well as formula keeps both Ni2+ and [NiOH]+ on oxides, where the two
    share a formula (Ni + 2 OH either way).  Poses where MACE finds the molecule unbound (E_ads > 0) are
    skipped when a bound pose of the same group exists."""
    chosen: list[str] = []
    groups = sorted({(row["formula"], str(row.get("site_model"))) for row in ranking})
    for formula, model in groups:
        rows = sorted((row for row in ranking if row["formula"] == formula and str(row.get("site_model")) == model
                       and row["relaxed_checks"]["passed"]), key=lambda row: row["relative_energy_eV"])
        bound = [row for row in rows if not row.get("unbound")]
        if not bound:  # no pose binds: send only the best one, so DFT can settle whether MACE is wrong
            chosen += [row["relaxed_id"] for row in rows[:1]]
            continue
        chosen += [row["relaxed_id"] for row in bound[:top_k]]
        chosen += [row["relaxed_id"] for row in bound[top_k:] if row["uncertain"]]
    return chosen


def write_jobs_from_run(session: Session, toolbox: Toolbox | None = None, top_k: int = 1,
                        approve: Approver | None = None, codes: list[str] | None = None) -> dict:
    """Write DFT jobs for a finished run (loaded with :meth:`Session.load`) without redoing MACE."""
    tools = toolbox or Toolbox(session, approve=approve)
    ranking = []
    for record in session.records.values():
        if record.kind != "mace_relaxed" or not record.screen:
            continue
        row = dict(record.screen)
        row["relaxed_id"] = record.sid
        row["relaxed_checks"] = tools.call("check_structures", {"structure_ids": [record.sid]})[record.sid]
        ranking.append(row)
    if not ranking:
        raise ValueError(f"no MACE-relaxed structures in {session.out_dir}; run the screening first")
    chosen = choose_for_dft(ranking, top_k)
    if not chosen:
        failed = {row["relaxed_id"]: row["relaxed_checks"]["errors"] for row in ranking}
        return {"ranking": ranking, "jobs": {"written": [], "note": "no relaxed structure passes the physics checks",
                                             "failed_after_relaxation": failed}}
    jobs = tools.call("write_qe_jobs", {"structure_ids": chosen, "codes": codes or ["qe"],
                                        "reason": "lowest MACE-MP-0 energy per site model and formula, plus committee-flagged candidates (from an earlier run)"})
    session.write_summary()
    return {"ranking": ranking, "jobs": jobs}
