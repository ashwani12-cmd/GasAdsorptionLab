# Catalysis agent: Ni sites in zeolites and on oxide surfaces

`gal agent` screens single Ni sites in porous and supported catalysts and
prepares the DFT jobs worth running. It is built for Ni²⁺ and [NiOH]⁺ sites,
with ethylene as the adsorbate (the first step of Ni-catalysed olefin
oligomerisation), on two kinds of host:

- **Zeolites** (all-silica frameworks from the IZA database or a CIF): Ni is
  placed by Si→Al substitution, which supplies the negative charge.
- **Oxide surfaces** (MgO, NiO, CeO₂, ZrO₂, TiO₂, α-Al₂O₃, or a bulk CIF you
  supply): Ni is grafted on surface oxygen, charge-balanced by OH⁻ on nearby
  surface cations.

MOFs can be loaded as structures, but Ni sites cannot yet be built on MOF
nodes.

There are two ways to run it:

- **Agent mode.** Claude (Anthropic API, tool calling) decides which tool to
  call next, reads each result, and recovers from tool errors.
- **Fixed mode (`--fixed`).** The same tools run in a fixed order with no LLM.
  This is the baseline to compare the agent against.

Both modes write the same run folder, with a provenance record of every step.

## Install

Use a virtual environment (newer Linux distributions block `pip install`
into the system Python):

```bash
python3 -m venv ~/venvs/gal && source ~/venvs/gal/bin/activate
pip install -e '.[agent,mlip,symmetry]'
export ANTHROPIC_API_KEY=...          # agent mode only; never commit it
```

`[mlip]` installs MACE-MP-0 and caps torch below 2.12: newer torch versions
drop `torch.jit.script`, which MACE's e3nn dependency still uses. On Python
3.14 this resolves to torch 2.9–2.11.

MACE-MP-0 runs on CPU. In our tests a ~110-atom CHA cell took roughly a
minute per relaxation on 2 CPU cores, and 130–150-atom oxide slabs took a few
minutes; a GPU is much faster.

## Quick start

```bash
# Zeolite, fixed pipeline, no LLM: Ni2+ and [NiOH]+ sites, ethylene, MACE pre-screen
gal agent --framework CHA --fixed --out runs/cha_fixed

# Oxide surface (built-in), fixed pipeline
gal agent --oxide CeO2 --fixed --out runs/ceo2

# Your own bulk oxide, cut along a chosen plane
gal agent --oxide-bulk my_oxide.cif --miller 1,1,0 --fixed --out runs/mine

# Skip MACE (seconds; checks and QE inputs only)
gal agent --oxide TiO2 --fixed --no-mace --yes --out runs/tio2_quick

# Write the DFT jobs of a finished run without redoing MACE
gal agent --from-run runs/ceo2 --yes

# Agent mode, with your own goal
gal agent "Screen grafted Ni on ceria for ethylene adsorption and propose the DFT jobs worth running." \
    --oxide CeO2 --out runs/ceo2_agent
```

Options: `--max-candidates` (sites built per site model, default 3),
`--relax-steps` (MACE BFGS steps, default 150), `--compensation`
(`hydroxyl`, the default, or `none` for a bare Ni adatom on an oxide),
`--model` (Claude model id, default `$GAL_AGENT_MODEL` or `claude-sonnet-5-5`),
`--yes` (approve DFT job writing without asking). Without `--yes` the run
stops at `Approve? [y/N]`; type `y`. An empty answer counts as no, so don't
press Enter while it is working.

During MACE pre-screening each structure prints a progress line, e.g.
`MACE 2/4: CeO2_111_0_Ni_1_C2H4_0 converged in 64 steps, 185.3 s`.

## What each step does

| Tool | What it does |
| --- | --- |
| `get_framework` | Loads a zeolite by IZA code (CHA, MFI, FAU, …) or a local CIF/POSCAR. Zeolite CIFs are cached in `$GAL_CACHE` or `~/.cache/gal/frameworks`. |
| `get_oxide_slab` | Builds a stoichiometric, nonpolar oxide slab with 15 Å of vacuum and the bottom half of its stoichiometric repeat units fixed (whole O-Ce-O trilayers on CeO₂(111); see below). |
| `build_ni_sites` | Zeolite: finds symmetry-unique T sites, substitutes Al following Löwenstein's rule (no Al–O–Al), and places the cation where it binds framework oxygens. Ni²⁺ is compensated by an Al pair 4.0–6.5 Å apart; [NiOH]⁺ by a single Al, with Ni–O(H) 1.80 Å and O–H 0.97 Å. Oxide: see "Grafted Ni sites" below. |
| `add_olefin` | Places ethylene as an η² π-complex on Ni, with the C=C midpoint 1.95 Å from Ni (Ni–C ≈ 2.06 Å). The direction and rotation are chosen together, by placing the whole molecule, to keep it as far as possible from every other atom; on oxides only the vacuum side is tried. |
| `check_structures` | Physics checks (see below). |
| `prescreen_mace` | Relaxes candidates with MACE-MP-0 (medium) and ranks them by relative energy within each formula. A second model (MACE-MP-0 small) acts as a committee: a spread above 0.10 eV flags the result as uncertain. Fixed slab layers stay fixed. |
| `write_qe_jobs` | Writes `pw.in`, `submit.sh` and `metadata.json` per structure: spin-polarised (`nspin=2`, starting moment on Ni), Grimme-D3, `relax`. Every Ni structure is written once per spin state (`_singlet`, `tot_magnetization = 0`; `_triplet`, `= 2`). Each complex also gets a bare-site job (`_bare`, the adsorbate removed) and the run gets one gas-phase molecule job (`C2H4_gas`, 15 Å box, Γ point, `nspin=1`), so BE = E(complex) − E(bare) − E(C2H4) can be computed. Oxide jobs also get DFT+U, spin-labelled species, a slab k-mesh, dipole correction and fixed bottom layers. Refuses structures that failed the checks, needs a stated reason, and asks for approval before writing. |
| `list_structures` | Lists everything built so far, with check and MACE results. |

## Oxide slabs

| Oxide | Structure | Surface | Top termination | Default cell |
| --- | --- | --- | --- | --- |
| MgO | rocksalt | (100) | Mg/O layer | 11.9 × 11.9 Å, 4 layers, 128 atoms |
| NiO | rocksalt, antiferromagnetic (AFM-II) | (100) | Ni/O layer | 11.8 × 11.8 Å, 4 layers, 128 atoms |
| CeO₂ | fluorite | (111) | O (O–Ce–O trilayers) | 11.5 Å hexagonal, 3 trilayers, 81 atoms |
| ZrO₂ | fluorite (cubic) | (111) | O (O–Zr–O trilayers) | 10.8 Å hexagonal, 3 trilayers, 81 atoms |
| TiO₂ | rutile | (110) | bridging-O rows | 13.0 × 11.8 Å, 3 trilayers, 144 atoms |
| α-Al₂O₃ | corundum | (0001) | single Al layer | 14.3 Å hexagonal, 3 Al–O₃–Al units, 135 atoms |

**How the termination is chosen.** The bulk is cut into atomic layers along
the requested plane. Of all stacks of layers, the thinnest one that is
stoichiometric, mirror-symmetric in layer composition (so it has no dipole)
and at least the minimum thickness is kept. This reproduces the standard
terminations in the table without hard-coding them, and works the same way
for a bulk CIF you supply. If no symmetric stack exists (a polar surface), the
least-polar stoichiometric one is used and the summary says so.

**Antiferromagnetic NiO.** Ni moments follow AFM-II order (ferromagnetic
{111} planes, alternating in sign): every next-nearest Ni pair is
antiparallel. In QE these become two species, `Ni1` and `Ni2`, with opposite
starting magnetisation.

**Lattice constants** are experimental (MgO 4.212, NiO 4.177, CeO₂ 5.411,
c-ZrO₂ 5.07, rutile 4.594/2.959, α-Al₂O₃ 4.759/12.991 Å). For production DFT,
use the lattice constant of your own functional (PBE+U etc.) so the slab is
not strained: `build_oxide_slab("CeO2", a=5.49)` in Python. Real zirconia is
monoclinic; cubic ZrO₂(111) is a common simplification.

## Grafted Ni sites on oxides

- **Ni²⁺** (`species="Ni"`): Ni bonded to two or more surface O, plus **two
  OH⁻** atop nearby surface cations.
- **[NiOH]⁺** (`species="NiOH"`): Ni bonded to surface O with an OH ligand
  tilted 40–60° off the surface normal (leaving room for the olefin cis to it),
  plus **one OH⁻** on a nearby surface cation.

This is the usual model of an isolated cation grafted on a partly hydroxylated
oxide, (≡M–O)₂Ni + 2 ≡M–OH, and plays the role framework Al plays in a zeolite.
With `--compensation none`, a bare Ni adatom is placed instead; its oxidation
state is then set by electron transfer to the support (a reducible oxide such
as CeO₂ or TiO₂ can take the electrons), and the charge-balance check becomes a
warning.

Site positions come from a grid search above the top surface for points that
bind two or more surface O at 1.85–2.45 Å without coming closer than 2.4 Å to a
surface cation. Points are scored by the number of O at ~2.0 Å, minus a
penalty for host cations closer than 2.8 Å, and grouped so each distinct site
type is returned once.

On rocksalt (100) (MgO, NiO) no position binds two O at normal distances
without crowding two cations: the only two-O site is the hollow, as close to
two Mg/Ni as to two O. A single compromise geometry (Ni–O and Ni–cation both
~2.3–2.5 Å) is built and flagged in the site notes. On these surfaces a
substitutional Ni site may be more realistic; it is not built yet.

## What we saw when testing on oxides

A fixed-pipeline run on each built-in oxide (one site per species, MACE-MP-0
medium with the small model as committee, 2 CPU cores) gave:

| Oxide | Ni²⁺ site after MACE | [NiOH]⁺ site after MACE | Sent to DFT |
| --- | --- | --- | --- |
| CeO₂(111) | 2 surface O (1.96, 1.99 Å) | 2 O (1.97, 2.09 Å) | both |
| TiO₂(110) | 3 O (2.03–2.18 Å) | 3 O (2.06–2.43 Å) | both |
| α-Al₂O₃(0001) | 3 O (2.06–2.07 Å) | 3 O (2.08–2.12 Å) | both |
| ZrO₂(111) | 3 O (2.00–2.60 Å) | atop 1 O (1.95 Å), warning | both |
| NiO(100) | atop 1 O (2.05 Å), warning | atop 1 O (1.89 Å), warning | both |
| MgO(100) | atop 1 O (2.31 Å), warning | Ni lifted off the surface after an ethylene H moved onto a surface OH: rejected | Ni²⁺ only |

Ethylene stayed intact (C₂H₄) in every accepted structure, with C–C stretched
from 1.335 Å to 1.38–1.46 Å (π back-donation). Each oxide took 2.5–9 minutes
for two structures. On every oxide the two models disagreed by 0.28–0.53 eV
on the Ni²⁺ vs [NiOH]⁺ energy difference (the two are isomers on oxides), so
treat that ordering as unknown until DFT. These are pre-screening results from
a foundation model, not findings.

## Physics checks

Zeolites: atomic clashes (closer than 0.70 × sum of covalent radii), formal
charge balance (Ni +2, Ni-bound OH −1, Brønsted H +1 must equal the number of
Al), Löwenstein's rule, Ni anchoring (at least two framework O within 2.6 Å,
none closer than 1.75 Å), and adsorbate binding.

Oxides: atomic clashes; host slab stoichiometry, dipole and vacuum gap
(error below 8 Å); formal charge balance of the added species (Ni +2, each OH
−1, H on a lattice O +1, must sum to zero); Ni anchoring (no surface O within
2.6 Å is an error, a single one, the atop site common on oxide terraces, is a
warning; none closer than 1.75 Å; not below the surface); compensating OH still
bound to a cation; and adsorbate binding. Starting sites are always built with
at least two surface O; the relaxed structure may end up atop one.

Both: no adsorbate atom may come within 1.6 Å of a non-metal atom; below
1.25 Å the check reports that a bond formed during relaxation (for example an
ethylene H moving onto a surface OH, which MACE can predict but is not reliable
for), because the structure is then no longer the intended π-complex.

## Guard rails

- Energies are only compared between structures with the same formula.
- No DFT input is written for a structure that failed the physics checks.
- Writing DFT jobs needs human approval (or `--yes`); the decision is logged.
- The fixed mode sends forward the lowest-energy candidate per formula plus
  every candidate MACE is unsure about, because MACE-MP-0 was not trained on
  open-shell Ni in these environments and its ranking must be confirmed by DFT.

## Run folder

```
runs/ceo2/
├── provenance.jsonl   # one line per step: tool, inputs, outputs, actor (agent/script/human)
├── summary.json       # every structure: parent, formula, checks, MACE energy and spread, site info
├── structures/        # every structure built, as extxyz, named by lineage (CeO2_111_0_Ni_1_C2H4_0)
└── qe_jobs/           # one folder per approved DFT job
```

Package versions are logged at the start of each run. Structures are
identified by a hash of their atoms and cell, so check results can't be
reused for a structure that has changed. Tags, magnetic moments, fixed atoms
and host information are stored in the extxyz files, so `--from-run` can
reopen a run and write its jobs later.

## DFT settings

| | Zeolite | Oxide |
| --- | --- | --- |
| calculation | relax | relax |
| spin | `nspin=2`, Ni 0.5 | `nspin=2`, Ni ±0.5 (`Ni1`/`Ni2` for AFM NiO) |
| dispersion | Grimme-D3 | Grimme-D3 |
| cutoffs | 50 / 400 Ry | 50 / 400 Ry |
| k-points | Γ only | in-plane `ceil(25 Å / a_i)`, 1 along z (3×3×1 for ~12 Å cells) |
| DFT+U | none | `HUBBARD {ortho-atomic}`: Ni 3d 6.2, Co 3.32, Fe 5.3, Mn 3.9, Cr 3.7, V 3.25, Mo 4.38, W 6.2 eV (Materials Project); Ce 4f 4.5, Ti 3d 4.2 eV (common literature values) |
| dipole correction | none | `tefield`/`dipfield` along z, sawtooth in the vacuum |
| fixed atoms | none | bottom half of the slab's stoichiometric units, e.g. 1 of 3 CeO₂ trilayers (`0 0 0`) |

Notes on these settings:

- The `HUBBARD` card needs **Quantum ESPRESSO 7.1 or newer**.
- Materials Project U values were fitted for VASP's PAW projectors. They are
  not strictly transferable to QE's `ortho-atomic` projectors, so treat them as
  a starting point and keep them consistent within one study. Pass your own
  with `Toolbox(session, hubbard_u={"Ni": 6.0, "Ce": 5.0})`.
- Check the pseudopotential names, cutoffs (semicore Ce/Ti/Zr pseudopotentials
  may need more than 50 Ry) and k-points against your library and convergence
  tests before you submit.

## Python API

```python
from gal.agent import CatalysisAgent, Session, Toolbox, run_fixed_workflow, write_jobs_from_run

# Fixed pipeline on an oxide
session = Session("runs/ceo2")
report = run_fixed_workflow(session, oxide="CeO2", approve=lambda req: True)

# Write jobs later from the saved run
session = Session.load("runs/ceo2")
write_jobs_from_run(session, approve=lambda req: True)

# Agent mode
session = Session("runs/ceo2_agent")
agent = CatalysisAgent(session, toolbox=Toolbox(session, approve=lambda req: True))
print(agent.run("Screen grafted Ni sites on CeO2(111) for ethylene adsorption."))
```

The building blocks are also usable on their own from `gal.catalysis`:
`fetch_zeolite`, `unique_t_sites`, `generate_ni_sites`, `build_oxide_slab`,
`generate_oxide_ni_sites`, `place_olefin_eta2`, `check_structure`.

## Tests

`pytest` runs the zeolite, oxide and agent tests offline, using a bundled CHA
CIF, built-in oxide structures and a scripted stand-in for the Claude API.
The MACE tests download model weights and are opt-in:
`GAL_RUN_MACE_TESTS=1 pytest tests/test_agent.py tests/test_oxides.py`.
