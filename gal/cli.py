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
    agent_parser = subparsers.add_parser("agent", help="screen Ni sites in a zeolite/MOF with the AI agent (or the fixed workflow)")
    agent_parser.add_argument("goal", nargs="?", default="Screen Ni2+ and [NiOH]+ exchange sites for ethylene adsorption and propose the DFT jobs worth running.")
    source = agent_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--framework", help="IZA code, e.g. CHA")
    source.add_argument("--structure", help="local CIF/POSCAR of a framework or MOF")
    agent_parser.add_argument("--out", default="agent_run")
    agent_parser.add_argument("--model", default=None, help="Claude model id (default: $GAL_AGENT_MODEL or claude-sonnet-5-5)")
    agent_parser.add_argument("--fixed", action="store_true", help="run the fixed pipeline without an LLM")
    agent_parser.add_argument("--no-mace", action="store_true", help="skip MACE-MP-0 pre-screening (fixed pipeline only)")
    agent_parser.add_argument("--max-candidates", type=int, default=3)
    agent_parser.add_argument("--relax-steps", type=int, default=150)
    agent_parser.add_argument("--yes", action="store_true", help="approve DFT job writing without asking")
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


def _run_agent(args) -> int:
    import json

    from .agent import CatalysisAgent, Session, Toolbox, run_fixed_workflow
    from .agent.loop import DEFAULT_MODEL

    approve = None if args.yes else _console_approve
    session = Session(args.out, actor="script" if args.fixed else "agent")
    toolbox = Toolbox(session, approve=approve)
    if args.fixed:
        report = run_fixed_workflow(session, iza_code=args.framework, path=args.structure,
                                    max_candidates=args.max_candidates, use_mace=not args.no_mace,
                                    relax_steps=args.relax_steps, toolbox=toolbox)
        print(json.dumps(report.get("jobs", {}), indent=2, default=str))
    else:
        where = f"the IZA framework {args.framework}" if args.framework else f"the structure file {args.structure}"
        goal = f"{args.goal}\nStart from {where}. Build at most {args.max_candidates} candidates per site model."
        agent = CatalysisAgent(session, toolbox=toolbox, model=args.model or DEFAULT_MODEL)
        print(agent.run(goal))
    print(f"\nRun folder: {session.out_dir} (provenance.jsonl, summary.json, structures/, qe_jobs/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
