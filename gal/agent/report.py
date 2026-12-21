"""Human-readable run report: ``report.md`` and ``ranking.png`` in the run folder (ported from zeoagent)."""

from __future__ import annotations

import json
from pathlib import Path

from .session import Session


def _rows(session: Session) -> list[dict]:
    root = session.out_dir
    job_names = set()
    for folder in ("qe_jobs", "vasp_jobs"):
        if (root / folder).is_dir():
            job_names |= {p.name for p in (root / folder).iterdir() if p.is_dir()}
    dft = {}
    results_path = root / "dft_results.json"
    if results_path.exists():
        for row in json.loads(results_path.read_text()).get("binding_energies", []):
            if row.get("BE_DFT_eV") is not None:
                dft.setdefault(row["structure_id"], row)
    rows = []
    for record in session.records.values():
        if record.kind != "mace_relaxed" or not record.screen:
            continue
        screen = record.screen
        checks = screen.get("relaxed_checks") or {}
        if not checks.get("passed", True):
            decision = "failed checks"
        elif any(name == record.sid or name.startswith(record.sid + "_") and "_bare" not in name[len(record.sid):]
                 for name in job_names):
            decision = "sent to DFT"
        elif screen.get("unbound"):
            decision = "unbound pose, not sent"
        elif screen.get("uncertain"):
            decision = "uncertain, not sent"
        else:
            decision = "trust MACE / not selected"
        d = dft.get(record.sid, {})
        if screen.get("unbound") and decision == "sent to DFT":
            decision = "sent to DFT (no bound pose found)"
        rows.append({
            "id": record.sid,
            "site_model": screen.get("site_model") or record.info.get("species") or "",
            "formula": screen.get("formula", ""),
            "E_ads": screen.get("E_ads_eV"),
            "spread": screen.get("E_ads_spread_eV"),
            "relative": screen.get("relative_energy_eV"),
            "BE_DFT": d.get("BE_DFT_eV"),
            "error": d.get("MACE_error_eV"),
            "decision": decision,
            "problem": (checks.get("errors") or [""])[0],
        })
    rows.sort(key=lambda r: (r["BE_DFT"] if r["BE_DFT"] is not None else
                             r["E_ads"] if r["E_ads"] is not None else 99.0))
    return rows


def _fmt(value, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def write_report(session: Session) -> Path:
    """Write report.md (and ranking.png when E_ads values exist); returns the report path."""
    rows = _rows(session)
    lines = ["# Ni-site adsorption screening report", "",
             "E_ads = E(site+molecule) - E(bare site) - E(molecule), from MACE-MP-0 "
             "(negative = binds). Spread = disagreement of the two MACE models on E_ads; "
             "BE (DFT) appears once DFT results are imported.", "",
             "| Rank | Structure | Site model | E_ads MACE (eV) | Spread (eV) | BE DFT (eV) | MACE error (eV) | Decision |",
             "|---|---|---|---|---|---|---|---|"]
    for n, row in enumerate(rows, 1):
        decision = row["decision"] + (f" ({row['problem'][:80]})" if row["problem"] else "")
        lines.append(f"| {n} | {row['id']} | {row['site_model']} | {_fmt(row['E_ads'])} | {_fmt(row['spread'])} | "
                     f"{_fmt(row['BE_DFT'])} | {_fmt(row['error'])} | {decision} |")
    if not rows:
        lines.append("| | (no MACE-screened structures yet) | | | | | | |")
    lines += ["", "MACE-MP-0 is a foundation model; its two-model spread is not a calibrated error bar. "
              "Every step is logged in `provenance.jsonl`; structures are in `structures/`, DFT inputs in "
              "`qe_jobs/` and `vasp_jobs/`, imported DFT results in `dft_results.json`."]
    path = session.out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    _plot(rows, session.out_dir / "ranking.png")
    return path


def _plot(rows: list[dict], path: Path) -> None:
    plotted = [r for r in rows if r["E_ads"] is not None or r["BE_DFT"] is not None]
    if not plotted:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"sent to DFT": "#c0392b", "failed checks": "#7f8c8d"}
    fig, ax = plt.subplots(figsize=(6.5, 0.6 + 0.42 * len(plotted)))
    y = list(range(len(plotted)))
    values = [r["BE_DFT"] if r["BE_DFT"] is not None else r["E_ads"] for r in plotted]
    errors = [0.0 if r["BE_DFT"] is not None else (r["spread"] or 0.0) / 2 for r in plotted]
    ax.barh(y, values, xerr=errors, capsize=3, color=[colours.get(r["decision"], "#2471a3") for r in plotted])
    ax.set_yticks(y, [f"{r['id']}  ({r['site_model']})" for r in plotted], fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("C$_2$H$_4$ adsorption energy (eV): DFT where imported, else MACE ± half the committee spread")
    ax.set_title("red: sent to DFT   grey: failed checks   blue: not sent", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
