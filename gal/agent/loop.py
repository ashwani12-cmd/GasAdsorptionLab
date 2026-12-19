"""The catalysis agent: Claude plans, GasAdsorptionLab tools act, physics checks gate.

:class:`CatalysisAgent` runs a tool-use loop with the Anthropic API.  The model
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
Your job: turn a screening goal for metal sites in zeolites or MOFs into a small, defensible set of DFT jobs.

Rules you must follow:
1. Charge balance decides the site model: bare Ni2+ needs an Al pair (species "Ni"); [Ni(OH)]+ needs one Al ("NiOH"). Build both unless the goal says otherwise.
2. Every structure is checked automatically. Never move on with a structure whose checks failed; drop it or rebuild it and say why.
3. Pre-screen with MACE-MP-0 before proposing DFT. Compare energies only within the same chemical formula.
4. MACE-MP-0 is a foundation model: open-shell Ni and bond-breaking chemistry lie partly outside its training data. Treat its ranking as a shortlist. Send to DFT the lowest-energy candidate(s) of each formula AND any candidate flagged "uncertain" by the committee.
5. Ask for DFT only through write_qe_jobs, give a one-line scientific reason, and expect a human to approve or decline.
6. Keep tool calls economical: do not rebuild what already exists; use list_structures if you lose track.
7. Finish with a short report: what you built, what was rejected and why, the MACE shortlist with relative energies, which jobs were written, and the caveats a referee would raise.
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
                       top_k: int = 1, approve: Approver | None = None, toolbox: Toolbox | None = None) -> dict:
    """Run the screening pipeline in a fixed order, without an LLM.

    Picks the ``top_k`` lowest-energy MACE candidates per formula plus every
    candidate the committee flags as uncertain, then writes their DFT jobs.
    """
    tools = toolbox or Toolbox(session, approve=approve)
    session.log("goal", {"goal": "fixed workflow", "species": species, "molecule": molecule}, actor="script")
    framework = tools.call("get_framework", {"iza_code": iza_code} if iza_code else {"path": path})
    ready: list[str] = []
    for sp in species:
        sites = tools.call("build_ni_sites", {"framework_id": framework["framework_id"], "species": sp, "max_candidates": max_candidates})
        good = [c["id"] for c in sites["candidates"] if c["checks"]["passed"]]
        if not good:
            continue
        with_mol = tools.call("add_olefin", {"structure_ids": good, "molecule": molecule})
        ready += [s["id"] for s in with_mol["structures"] if s["checks"]["passed"]]
    report: dict[str, Any] = {"framework": framework, "screened": ready}
    if not ready:
        report["jobs"] = {"written": []}
        return report
    if use_mace:
        ranking = tools.call("prescreen_mace", {"structure_ids": ready, "relax_steps": relax_steps})["ranking"]
        chosen: list[str] = []
        for formula in sorted({row["formula"] for row in ranking}):
            rows = [row for row in ranking if row["formula"] == formula and row["relaxed_checks"]["passed"]]
            chosen += [row["relaxed_id"] for row in rows[:top_k]]
            chosen += [row["relaxed_id"] for row in rows[top_k:] if row["uncertain"]]
        report["ranking"] = ranking
    else:
        chosen = ready
    report["jobs"] = tools.call("write_qe_jobs", {"structure_ids": chosen, "reason": "lowest MACE-MP-0 energy per formula, plus committee-flagged candidates"})
    session.write_summary()
    return report
