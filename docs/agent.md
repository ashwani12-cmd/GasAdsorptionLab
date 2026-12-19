# Catalysis agent: Ni sites in zeolites and MOFs

`gal agent` screens metal exchange sites in porous catalysts and prepares the
DFT jobs worth running. It is built for Ni²⁺ and [NiOH]⁺ sites in zeolites and
MOFs, with ethylene as the adsorbate (the first step of Ni-catalysed olefin
oligomerisation), but the tools are general.

There are two ways to run it:

- **Agent mode.** Claude (Anthropic API, tool calling) decides which tool to
  call next, reads each result, and recovers from tool errors.
- **Fixed mode (`--fixed`).** The same tools run in a fixed order with no LLM.
  This is the baseline to compare the agent against.

Both modes write the same run folder, with a provenance record of every step.

## Install

```bash
pip install -e .                      # core
pip install 'gasadsorptionlab[symmetry]'   # spglib, for unique T-site detection
pip install 'gasadsorptionlab[mlip]'       # mace-torch, for MACE-MP-0 pre-screening
pip install 'gasadsorptionlab[agent]'      # anthropic, for agent mode
export ANTHROPIC_API_KEY=...          # agent mode only; never commit it
```

MACE-MP-0 runs on CPU. In our tests a ~110-atom CHA cell took roughly a
minute per relaxation on 2 CPU cores; a GPU is much faster.

## Quick start

```bash
# Fixed pipeline, no LLM: CHA framework, Ni2+ and [NiOH]+ sites, ethylene, MACE pre-screen
gal agent --framework CHA --fixed --out runs/cha_fixed

# Same, skipping MACE (seconds; checks and QE inputs only)
gal agent --framework CHA --fixed --no-mace --yes --out runs/cha_quick

# Agent mode, with your own goal
gal agent "Screen Ni sites in CHA for ethylene adsorption and propose the DFT jobs worth running." \
    --framework CHA --out runs/cha_agent

# A MOF or any framework from a local file
gal agent --structure my_mof.cif --fixed --out runs/mof
```

Options: `--max-candidates` (sites built per site model, default 3),
`--relax-steps` (MACE BFGS steps, default 150), `--model` (Claude model id,
default `$GAL_AGENT_MODEL` or `claude-sonnet-5-5`), `--yes` (approve DFT job
writing without asking).

## What each step does

| Tool | What it does |
| --- | --- |
| `get_framework` | Loads a zeolite by IZA code (CHA, MFI, FAU, …), a local CIF/POSCAR, or a MOF from a CIF path or URL. Zeolite CIFs are cached in `$GAL_CACHE` or `~/.cache/gal/frameworks`. |
| `build_ni_sites` | Finds symmetry-unique T sites, substitutes Al following Löwenstein's rule (no Al–O–Al), and places the cation where it binds framework oxygens. Ni²⁺ is compensated by an Al pair 4.0–6.5 Å apart; [NiOH]⁺ by a single Al, with Ni–O(H) 1.80 Å and O–H 0.97 Å. |
| `add_olefin` | Places ethylene as an η² π-complex on Ni, with the C=C midpoint 1.95 Å from Ni (Ni–C ≈ 2.06 Å), pointed into the open pore. |
| `check_structures` | Physics checks: atomic clashes (closer than 0.70 × sum of covalent radii), formal charge balance (Ni +2, Ni-bound OH −1, Brønsted H +1 must equal the number of Al), Ni anchoring (at least two framework O within 2.6 Å, none closer than 1.75 Å), and adsorbate binding. |
| `prescreen_mace` | Relaxes candidates with MACE-MP-0 (medium) and ranks them by relative energy within each formula. A second model (MACE-MP-0 small) acts as a committee: a spread above 0.10 eV flags the result as uncertain. |
| `write_qe_jobs` | Writes `pw.in`, `submit.sh` and `metadata.json` per structure: spin-polarised (`nspin=2`, starting moment on Ni), Grimme-D3, `relax`. Refuses structures that failed the checks, needs a stated reason, and asks for approval before writing. |
| `list_structures` | Lists everything built so far, with check and MACE results. |

## Guard rails

- Energies are only compared between structures with the same formula.
- No DFT input is written for a structure that failed the physics checks.
- Writing DFT jobs needs human approval (or `--yes`); the decision is logged.
- The fixed mode sends forward the lowest-energy candidate per formula plus
  every candidate MACE is unsure about, because MACE-MP-0 was not trained on
  open-shell Ni in zeolites and its ranking must be confirmed by DFT.

## Run folder

```
runs/cha_fixed/
├── provenance.jsonl   # one line per step: tool, inputs, outputs, actor (agent/script/human)
├── summary.json       # every structure: parent, formula, checks, MACE energy and spread
├── structures/        # every structure built, as extxyz, named by lineage (CHA_0_Ni_1_C2H4_0)
└── qe_jobs/           # one folder per approved DFT job
```

Package versions are logged at the start of each run. Structures are
identified by a hash of their atoms and cell, so check results can't be
reused for a structure that has changed.

## Before submitting DFT jobs

The QE inputs use default cutoffs (`ecutwfc=50`, `ecutrho=400` Ry) and
Γ-point sampling. Check the pseudopotential names, cutoffs and k-points
against your pseudopotential library and convergence tests before you submit.

## Python API

```python
from gal.agent import CatalysisAgent, Session, Toolbox, run_fixed_workflow

session = Session("runs/cha_fixed")
result = run_fixed_workflow(session, iza_code="CHA", use_mace=True, approve=lambda req: True)

# Agent mode
session = Session("runs/cha_agent")
agent = CatalysisAgent(session, toolbox=Toolbox(session, approve=lambda req: True))
print(agent.run("Screen Ni sites in CHA for ethylene adsorption."))
```

The building blocks are also usable on their own from `gal.catalysis`:
`fetch_zeolite`, `fetch_mof`, `unique_t_sites`, `generate_ni_sites`,
`place_olefin_eta2`, `check_structure`.

## Tests

`pytest` runs the catalysis and agent tests offline, using a bundled CHA
CIF and a scripted stand-in for the Claude API. The MACE test downloads
model weights and is opt-in: `GAL_RUN_MACE_TESTS=1 pytest tests/test_agent.py`.
