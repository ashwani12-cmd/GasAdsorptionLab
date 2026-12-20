# Changelog

All notable changes to GasAdsorptionLab are documented here.

## Unreleased

### Fixed

- DFT selection now really keeps the best candidate of each site model: the
  site model (Ni2+ / NiOH+) was not carried onto the olefin structures, so on
  oxides, where both share a formula, one site model could crowd out the other.

- Default pseudopotentials are now the real pslibrary 1.0.0 PAW file names
  (from `paw_ps_high.job`), e.g. `H.pbe-kjpaw_psl.1.0.0.UPF`,
  `Ce.pbe-spdfn-kjpaw_psl.1.0.0.UPF`, `Ni.pbe-spn-kjpaw_psl.1.0.0.UPF`; the old
  `<El>.pbe-n-...` pattern named files that do not exist for H, Ce, Ni and
  others.  `QEJobWriter` warns (and records it in `metadata.json`) when a file
  is missing from a local `pseudo_dir`.
- Oxide slabs fix whole stoichiometric repeat units (e.g. whole O-Ce-O
  trilayers) instead of half the atomic layers, which split the middle
  trilayer of CeO2(111).

### Added

- Adsorption energies in the MACE pre-screen: E_ads = E(site+molecule) -
  E(bare site) - E(molecule), with the bare site and gas molecule relaxed by
  the same model; the two-model spread on E_ads flags uncertain structures.
  DFT bare-site jobs start from the MACE-relaxed bare site.
- Unbound poses: a complex with MACE E_ads > 0 is marked `unbound` (usually
  the olefin wedged against the framework). The fixed workflow rebuilds it in
  the next distinct orientation (`add_olefin pose=1, 2`, directions >= 60
  degrees apart; `place_olefin_eta2(..., pose=k)`) and re-screens; DFT
  selection prefers bound poses and sends the best unbound one only when no
  pose of that site model binds.
- `gal agent --import-dft RUN` / `import_dft_results` (agent tool
  `import_dft_results`): reads QE `pw.out`, VASP `OUTCAR` or `result.extxyz`,
  computes the DFT binding energy from the lowest-energy spin states, compares
  it with MACE (flags errors > 0.1 eV) and appends the DFT frames to
  `training_set.extxyz` with `REF_energy`/`REF_forces`/`REF_stress` labels for
  MLIP fine-tuning; re-imports add only new outputs.
- VASP inputs (`gal.vasp`, `--codes qe,vasp`): POSCAR/INCAR/KPOINTS/
  POTCAR(.spec)/submit.sh translated from the QE settings of each structure
  (spin state, MAGMOM, Dudarev U, D3 zero damping as in QE, dipole correction,
  selective dynamics, same k-mesh).
- `report.md` and `ranking.png` in every run folder.
- Adsorption energies, DFT import, VASP inputs and the report are merged from
  the zeoagent prototype.
- Agent mode can run on a free open-weights LLM from Hugging Face, served
  locally: `gal agent ... --local` (Ollama, default model
  `hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M`; `--think` keeps Qwen's reasoning) or
  `--base-url URL` for any OpenAI-compatible server with tool calling
  (llama.cpp, vLLM, LM Studio).  `gal.agent.OpenAICompatibleClient`, standard
  library only; malformed tool calls go back to the model as errors.
- `write_qe_jobs` writes the references a binding energy needs: a bare-site
  job per complex (adsorbate removed) and one gas-molecule job; turn off with
  `references=false`.
- Each Ni structure is written in every spin state (`Toolbox(spin_states=...)`,
  default singlet `tot_magnetization = 0` and triplet `= 2`; `{}` for one
  unconstrained job).  `QEInputBuilder(tot_magnetization=...)`.

- Oxide surfaces for the catalysis agent (`gal.catalysis.oxides`): built-in
  MgO(100), NiO(100, antiferromagnetic AFM-II), CeO2(111), ZrO2(111),
  rutile TiO2(110) and alpha-Al2O3(0001), or any bulk CIF with Miller indices;
  slabs are cut to the thinnest stoichiometric, mirror-symmetric stack of
  layers, with vacuum and fixed bottom layers.  Grafted Ni2+ / [NiOH]+ sites
  balanced by surface OH (or a bare adatom), oxide physics checks, and the
  `get_oxide_slab` agent tool; `gal agent --oxide NAME` or
  `--oxide-bulk FILE --miller h,k,l`.
- QE: DFT+U through a `HUBBARD` card (Materials Project U values by default
  for oxides; QE >= 7.1), spin-labelled species for antiferromagnets
  (`Ni1`/`Ni2`), dipole correction, `0 0 0` for fixed atoms, and an automatic
  slab k-mesh.  `QEJobWriter.write_job` takes `calculation=`.
- `gal agent --from-run DIR` (and `Session.load` / `write_jobs_from_run`)
  writes the DFT jobs of a finished run without redoing MACE.
- Progress lines during MACE pre-screening.

### Changed

- Olefin placement chooses the direction and rotation together by placing the
  whole molecule (more robust next to ligands); a check now rejects any
  adsorbate atom within 1.6 A of a non-metal atom.
- MACE relaxations keep constraints already on the structure (fixed slab
  layers).
- The `[mlip]` extra caps torch below 2.12 (newer torch drops
  `torch.jit.script`, used by e3nn).
- Docs no longer claim Ni sites on MOFs: MOFs can be loaded, but Ni placement
  on MOF nodes is not implemented.

- `gal.catalysis`: zeolite and MOF frameworks (IZA codes, local files, MOF
  CIF URLs, Materials Project), symmetry-unique T sites, Löwenstein-compliant
  Al substitution, Ni²⁺ (Al pair) and [NiOH]⁺ (single Al) exchange sites,
  η² ethylene placement, physics checks (clashes, charge balance, Ni
  anchoring, adsorbate binding) and MACE-MP-0 pre-screening with a
  two-model uncertainty check.
- `gal.agent` and `gal agent`: an AI agent (Claude tool calling) that runs
  the screening workflow, a fixed no-LLM baseline (`--fixed`), a
  provenance log of every step, and human approval before DFT jobs are
  written.  See `docs/agent.md`.
- `QEInputBuilder` accepts `starting_magnetization` and `tot_charge`;
  `pw.in` now includes `&IONS` for relax/md and `&CELL` for vc-relax/vc-md.
- Optional extras: `pip install 'gasadsorptionlab[agent]'` (anthropic) and
  `'gasadsorptionlab[mlip]'` (mace-torch).

- `QEInputBuilder` now defaults to Grimme-D3 van der Waals dispersion
  (`vdw_corr='grimme-d3'`), Marzari-Vanderbilt smearing (`smearing='mv'`,
  `degauss=0.01`), and `nspin=1`, so generated `pw.in` decks are physically
  correct by default for cases like physisorbed CO on WSe2. Pass
  `vdw_corr=None` to disable dispersion correction.

### Fixed

- `export_optimized_structures()` no longer raises `IndexError` for numeric
  `unique_site_id` values, and no longer overwrites structures when multiple
  adsorbates share a site: parsed structures are now keyed by job directory
  instead of site id.
- `compute_adsorption_energy()` now warns when `clean_surface_energy`/
  `gas_phase_energy` look like they are still in Ry instead of eV. Added
  `CampaignResults.reference_energy()` to parse reference energies in eV
  directly from a pw.out file.
- A relaxation killed before completion (e.g. at walltime) is no longer
  marked `Converged`; `converged` now requires `JOB DONE.` plus the
  appropriate final convergence marker (`bfgs converged` for relaxations,
  `convergence has been achieved` for SCF-only runs). `rank_by_adsorption_energy()`
  and `plot_adsorption_energy()` now exclude non-converged rows by default
  (`only_converged=True`).

## 0.6.0

- Added campaign orchestration, CSV/JSON summaries, restart handling, status
  tracking, and the `gal campaign` command-line interface.
- Added completed Quantum ESPRESSO campaign analysis, adsorption-energy
  ranking, tabular exports, optimized-structure export, and `gal analyze`.

## 0.5.0

- Added ASE-backed adsorbates, automatic placement/orientations, and Quantum
  ESPRESSO input/job-directory generation.

## 0.4.0

- Added public API exports and universal geometry-driven site engines.

## 0.3.0

- Added periodic-image graph handling for primitive adsorption surfaces.

## 0.2.0

- Added adsorption-site, symmetry, visualization, and QE input utilities.

## 0.1.0

- Initial release with surface construction, gas loading, and ASE integration.
