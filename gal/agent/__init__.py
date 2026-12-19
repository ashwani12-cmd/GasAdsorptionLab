"""AI agent for metal-site screening in porous catalysts.

``CatalysisAgent`` lets an LLM (Claude, via tool calling) drive the
:mod:`gal.catalysis` tools; ``run_fixed_workflow`` runs the same steps in a
fixed order without an LLM.  Both write a provenance log of every step.
"""

from .loop import DEFAULT_MODEL, SYSTEM_PROMPT, CatalysisAgent, run_fixed_workflow
from .session import Session, structure_hash
from .tools import TOOL_SCHEMAS, Toolbox

__all__ = [
    "DEFAULT_MODEL",
    "SYSTEM_PROMPT",
    "TOOL_SCHEMAS",
    "CatalysisAgent",
    "Session",
    "Toolbox",
    "run_fixed_workflow",
    "structure_hash",
]
