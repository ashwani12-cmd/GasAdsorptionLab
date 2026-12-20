"""Command-line interface for GasAdsorptionLab."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .campaign import AdsorptionCampaign
from .qe import QEInputBuilder
from .results import CampaignResults


def campaign_from_config(filename: str | Path) -> AdsorptionCampaign:
    """Create a campaign from a YAML file with a ``campaign`` section."""
    data = yaml.safe_load(Path(filename).read_text()) or {}
    campaign = data.get("campaign", data)
    qe = campaign.get("qe", {})
    builder = QEInputBuilder(
        pseudo_dir=qe.get("pseudo_dir", "./pseudo"),
        ecutwfc=qe.get("ecutwfc", 60),
        ecutrho=qe.get("ecutrho", 480),
        kpts=tuple(qe.get("kpts", [6, 6, 1])),
        xc=qe.get("xc", "PBE"),
        pseudopotentials=qe.get("pseudopotentials"),
    )
    return AdsorptionCampaign(
        surface=campaign.get("surfaces", campaign.get("surface")),
        adsorbates=campaign["adsorbates"],
        output_dir=campaign.get("output_dir", "campaign"),
        heights=campaign.get("heights", "auto"),
        orientations=campaign.get("orientations", "auto"),
        qe_builder=builder,
        slurm=campaign.get("slurm"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gal")
    subparsers = parser.add_subparsers(dest="command", required=True)
    campaign_parser = subparsers.add_parser("campaign", help="generate a QE adsorption campaign")
    campaign_parser.add_argument("config")
    campaign_parser.add_argument("--overwrite", action="store_true")
    analyze_parser = subparsers.add_parser("analyze", help="analyze completed QE campaign results")
    analyze_parser.add_argument("directory")
    analyze_parser.add_argument("--clean-surface-energy", type=float)
    analyze_parser.add_argument("--gas-phase-energy", type=float)
    agent_parser = subparsers.add_parser("agent", help="screen Ni sites in a zeolite or on an oxide surface with the AI agent (or the fixed workflow)")
    agent_parser.add_argument("goal", nargs="?", default="Screen Ni2+ and [NiOH]+ sites for ethylene adsorption and propose the DFT jobs worth running.")
    source = agent_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--framework", help="IZA zeolite code, e.g. CHA")
    source.add_argument("--structure", help="local CIF/POSCAR of a zeolite framework")
    source.add_argument("--oxide", help="built-in oxide slab: MgO, NiO, CeO2, ZrO2, TiO2, Al2O3")
    source.add_argument("--oxide-bulk", help="bulk oxide CIF/POSCAR to cut a slab from (needs --miller)")
    source.add_argument("--from-run", help="write DFT jobs for a finished run folder without redoing MACE")
    source.add_argument("--import-dft", help="read finished DFT jobs of a run folder: binding energies, MACE error, "
                                             "training_set.extxyz")
    agent_parser.add_argument("--miller", help="surface plane for the oxide slab, e.g. 1,1,1")
    agent_parser.add_argument("--compensation", choices=["hydroxyl", "none"], default="hydroxyl",
                              help="oxides: balance the Ni charge with surface OH (default) or leave a bare adatom")
    agent_parser.add_argument("--out", default="agent_run")
    agent_parser.add_argument("--model", default=None,
                              help="model id: Claude (default $GAL_AGENT_MODEL or claude-sonnet-5-5), or with --local/"
                                   "--base-url the local model name (default $GAL_LOCAL_MODEL or hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M)")
    agent_parser.add_argument("--local", action="store_true",
                              help="use a free open-weights Hugging Face LLM served locally by Ollama (http://localhost:11434/v1) "
                                   "instead of Claude; no API key needed")
    agent_parser.add_argument("--base-url", default=None,
                              help="any OpenAI-compatible server with tool calling (llama.cpp, vLLM, LM Studio), "
                                   "e.g. http://localhost:8080/v1 (llama.cpp) or https://router.huggingface.co/v1 "
                                   "(Hugging Face, token in $HF_TOKEN); implies --local")
    agent_parser.add_argument("--think", action="store_true",
                              help="local LLM only: let Qwen3-style models write their long reasoning block "
                                   "(slower; off by default)")
    agent_parser.add_argument("--fixed", action="store_true", help="run the fixed pipeline without an LLM")
    agent_parser.add_argument("--no-mace", action="store_true", help="skip MACE-MP-0 pre-screening (fixed pipeline only)")
    agent_parser.add_argument("--max-candidates", type=int, default=3)
    agent_parser.add_argument("--relax-steps", type=int, default=150)
    agent_parser.add_argument("--yes", action="store_true", help="approve DFT job writing without asking")
    agent_parser.add_argument("--codes", default="qe", help="DFT inputs to write: qe, vasp or qe,vasp (default qe)")
    agent_parser.add_argument("--final-frames-only", action="store_true",
                              help="--import-dft: add only each job's last frame to the training set")
    args = parser.parse_args(argv)
    if args.command == "agent":
        return _run_agent(args)
    if args.command == "campaign":
        campaign_from_config(args.config).generate(overwrite=args.overwrite)
    if args.command == "analyze":
        results = CampaignResults.from_directory(args.directory)
        if args.clean_surface_energy is not None or args.gas_phase_energy is not None:
            if args.clean_surface_energy is None or args.gas_phase_energy is None:
                parser.error("--clean-surface-energy and --gas-phase-energy must be supplied together")
            results.compute_adsorption_energy(args.clean_surface_energy, args.gas_phase_energy)
        results.to_csv()
        results.to_excel()
        results.to_json()
        results.export_optimized_structures()
        if "AdsorptionEnergy" in results.dataframe:
            results.plot_adsorption_energy()
        print(f"Analyzed {len(results.dataframe)} calculations")
    return 0


def _console_approve(request: str) -> bool:
    answer = input(f"\n{request}\nApprove? [y/N] ").strip().lower()
    return answer in {"y", "yes"}


def _print_progress(event: dict) -> None:
    if event["event"] == "start":
        print(f"MACE {event['index']}/{event['total']}: relaxing {event['structure_id']} ({event['natoms']} atoms) ...",
              flush=True)
    else:
        state = "converged" if event["converged"] else "NOT converged"
        print(f"MACE {event['index']}/{event['total']}: {event['structure_id']} {state} in {event['steps']} steps, "
              f"{event['seconds']} s", flush=True)


def _dft_table(result: dict) -> str:
    lines = [f"Jobs: {result.get('jobs_total', 0)} found; status {result.get('job_status_counts', {})}"]
    rows = result.get("binding_energies", [])
    if rows:
        lines.append(f"{'structure':44s} {'code':4s} {'BE DFT':>8s} {'E_ads MACE':>10s} {'error':>7s}  status")
    for r in rows:
        def f(key):
            return "" if r.get(key) is None else f"{r[key]:.3f}"
        flag = "  RETRAIN" if r.get("retrain") else ""
        lines.append(f"{r['structure_id'][:44]:44s} {r['code']:4s} {f('BE_DFT_eV'):>8s} {f('E_ads_MACE_eV'):>10s} "
                     f"{f('MACE_error_eV'):>7s}  {r.get('status', '')}{flag}")
    return "\n".join(lines)


def _run_agent(args) -> int:
    import json

    from .agent import (CatalysisAgent, Session, Toolbox, import_dft_results, run_fixed_workflow,
                        write_jobs_from_run, write_report)
    from .agent.loop import DEFAULT_MODEL

    approve = None if args.yes else _console_approve
    miller = [int(x) for x in args.miller.replace(" ", "").split(",")] if args.miller else None
    if args.oxide_bulk and not miller:
        raise SystemExit("--oxide-bulk needs --miller, e.g. --miller 1,1,0")
    codes = [c.strip().lower() for c in args.codes.split(",") if c.strip()]
    if args.import_dft:
        session = Session.load(args.import_dft)
        result = import_dft_results(session, all_frames=not args.final_frames_only)
        write_report(session)
        print(_dft_table(result))
        print(f"\nDetails: {session.out_dir / 'dft_results.json'}   Report: {session.out_dir / 'report.md'}")
        if result.get("training_set"):
            print(f"Training set: {result['training_set']} (+{result['frames_added_this_import']} frames; "
                  "labels REF_energy, REF_forces)")
        return 0
    if args.from_run:
        session = Session.load(args.from_run)
        toolbox = Toolbox(session, approve=approve, progress=_print_progress)
        report = write_jobs_from_run(session, toolbox=toolbox, codes=codes)
        print(json.dumps(report["jobs"], indent=2, default=str, ensure_ascii=False))
        print(f"\nRun folder: {session.out_dir}")
        return 0
    session = Session(args.out, actor="script" if args.fixed else "agent")
    toolbox = Toolbox(session, approve=approve, progress=_print_progress)
    if args.fixed:
        report = run_fixed_workflow(session, iza_code=args.framework, path=args.structure,
                                    oxide=args.oxide, bulk_path=args.oxide_bulk, miller=miller,
                                    compensation=args.compensation, codes=codes, max_candidates=args.max_candidates,
                                    use_mace=not args.no_mace, relax_steps=args.relax_steps, toolbox=toolbox)
        print(json.dumps(report.get("jobs", {}), indent=2, default=str, ensure_ascii=False))
    else:
        if args.framework:
            where = f"the IZA zeolite framework {args.framework}"
        elif args.structure:
            where = f"the zeolite framework file {args.structure}"
        elif args.oxide:
            where = f"the oxide {args.oxide}" + (f" ({''.join(map(str, miller))}) surface" if miller else " (its default surface)")
            where += f"; balance the Ni charge with compensation '{args.compensation}'"
        else:
            where = f"the bulk oxide file {args.oxide_bulk}, surface ({''.join(map(str, miller))})"
            where += f"; balance the Ni charge with compensation '{args.compensation}'"
        goal = (f"{args.goal}\nStart from {where}. Build at most {args.max_candidates} candidates per site model. "
                f"Write DFT inputs for: {', '.join(codes)}.")
        if args.local or args.base_url:
            from .agent.local_llm import DEFAULT_LOCAL_MODEL, DEFAULT_LOCAL_URL, OpenAICompatibleClient

            client = OpenAICompatibleClient(base_url=args.base_url or DEFAULT_LOCAL_URL, thinking=args.think)
            model = args.model or DEFAULT_LOCAL_MODEL
            print(f"Agent LLM: {model} at {client.base_url}", flush=True)
            agent = CatalysisAgent(session, toolbox=toolbox, client=client, model=model)
        else:
            agent = CatalysisAgent(session, toolbox=toolbox, model=args.model or DEFAULT_MODEL)
        print(agent.run(goal))
    print(f"\nRun folder: {session.out_dir} (provenance.jsonl, summary.json, structures/, qe_jobs/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
