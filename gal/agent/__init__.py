"""AI agent for single Ni-site screening in zeolites and on oxide surfaces.

``CatalysisAgent`` lets an LLM (Claude, via tool calling) drive the
:mod:`gal.catalysis` tools; ``run_fixed_workflow`` runs the same steps in a
fixed order without an LLM; ``write_jobs_from_run`` writes the DFT jobs of a
finished run without redoing MACE.  All write a provenance log of every step.
"""

from .loop import (DEFAULT_MODEL, SYSTEM_PROMPT, CatalysisAgent, choose_for_dft, run_fixed_workflow,
                   write_jobs_from_run)
from .session import Session, structure_hash
from .tools import TOOL_SCHEMAS, Toolbox

__all__ = [
    "DEFAULT_MODEL",
    "SYSTEM_PROMPT",
    "TOOL_SCHEMAS",
    "CatalysisAgent",
    "Session",
    "Toolbox",
    "choose_for_dft",
    "run_fixed_workflow",
    "structure_hash",
    "write_jobs_from_run",
]
