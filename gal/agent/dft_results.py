"""Read finished DFT jobs back into a run: binding energies, MLIP errors, training data.

This is the active-learning hook (ported from the zeoagent prototype):

1. every finished job under ``qe_jobs/`` and ``vasp_jobs/`` is read (QE ``pw.out``,
   VASP ``OUTCAR``, or a ``result.extxyz`` with energies from any other code);
2. for each adsorption complex, the binding energy
   ``BE = E(complex) - E(bare site) - E(gas molecule)`` is computed from the
   lowest-energy spin state of the complex and of its bare site;
3. BE is compared with the MACE adsorption energy of the same structure, and
   structures whose error exceeds ``tolerance`` are flagged for retraining;
4. the DFT frames are appended to ``training_set.extxyz`` with ``REF_energy``,
   ``REF_forces`` (and ``REF_stress``) labels, the keys MACE fine-tuning reads
   (``mace_run_train --energy_key REF_energy --forces_key REF_forces``).

Outputs that were already imported are not appended twice.  Results go to
``dft_results.json`` and the run's report.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read, write

from .session import Session

DFT_MLIP_TOLERANCE = 0.10  # eV


def read_job_output(job_dir: Path, code: str) -> dict:
    """Status, final energy and frames of one job.  status: ok | unconverged | incomplete | pending | unreadable."""
    job_dir = Path(job_dir)
    candidates = []
    if code == "qe":
        candidates.append(("qe", job_dir / "pw.out"))
    else:
        candidates.append(("vasp", job_dir / "OUTCAR"))
    candidates.append(("extxyz", job_dir / "result.extxyz"))
    for kind, path in candidates:
        if not path.exists():
            continue
        text = path.read_text(errors="ignore") if kind != "extxyz" else ""
        if kind == "qe":
            finished = "JOB DONE" in text
            converged = finished and ("End of BFGS Geometry Optimization" in text or "calculation='scf'" in text
                                      or "End of self-consistent calculation" in text and "bfgs" not in text.lower())
            if "The maximum number of steps has been reached" in text or "bfgs failed" in text.lower():
                converged = False
            fmt = "espresso-out"
        elif kind == "vasp":
            finished = "General timing and accounting" in text
            converged = finished and ("reached required accuracy" in text or "NSW    =      0" in text)
            fmt = "vasp-out"
        else:
            finished, converged, fmt = True, True, "extxyz"
        try:
            frames = read(path, index=":", format=fmt)
        except Exception as exc:  # partial or corrupt output
            return {"status": "unreadable" if finished else "incomplete", "path": str(path),
                    "detail": f"{type(exc).__name__}: {exc}"}
        frames = [f for f in frames if f.calc is not None and "energy" in f.calc.results]
        if not frames:
            return {"status": "incomplete", "path": str(path), "detail": "no energies in the output yet"}
        status = "ok" if converged else ("unconverged" if finished else "incomplete")
        final = frames[-1]
        forces = final.calc.results.get("forces")
        return {"status": status, "path": str(path), "energy_eV": float(final.calc.results["energy"]),
                "fmax_eV_per_A": None if forces is None else round(float(np.linalg.norm(forces, axis=1).max()), 4),
                "n_frames": len(frames), "frames": frames}
    return {"status": "pending"}


def _signature(path: str) -> str:
    stat = Path(path).stat()
    return f"{stat.st_size}:{int(stat.st_mtime)}"


def _training_frames(frames, job: str, code: str, role: str, spin: str | None) -> list:
    out = []
    for n, frame in enumerate(frames):
        atoms = frame.copy()
        results = frame.calc.results
        atoms.calc = None
        atoms.info.update({"REF_energy": float(results["energy"]), "config_type": role, "job": job, "code": code,
                           "spin_state": spin or "", "frame": n})
        if results.get("forces") is not None:
            atoms.arrays["REF_forces"] = np.array(results["forces"], dtype=float)
        if results.get("stress") is not None:
            atoms.info["REF_stress"] = np.array(results["stress"], dtype=float)
        out.append(atoms)
    return out


def import_dft_results(session: Session, all_frames: bool = True, tolerance: float = DFT_MLIP_TOLERANCE,
                       write_training: bool = True) -> dict:
    """Import every finished DFT job of ``session``'s run folder; see the module docstring."""
    root = session.out_dir
    results_path = root / "dft_results.json"
    previous = json.loads(results_path.read_text()) if results_path.exists() else {}
    imported: dict[str, str] = dict(previous.get("imported_outputs", {}))
    jobs: dict[str, dict] = {}
    complexes: dict[tuple[str, str], dict] = {}
    bare: dict[tuple[str, str], dict] = {}
    gas: dict[tuple[str, str], dict] = {}
    new_frames = []

    for code, folder in (("qe", root / "qe_jobs"), ("vasp", root / "vasp_jobs")):
        if not folder.is_dir():
            continue
        for meta_path in sorted(folder.glob("*/metadata.json")):
            job_dir = meta_path.parent
            meta = json.loads(meta_path.read_text())
            role = meta.get("role") or "site"
            spin = meta.get("spin_state")
            sid = meta.get("structure_id")
            if not sid:  # runs written before structure_id was stored in metadata
                sid = job_dir.name[: -len(f"_{spin}")] if spin and job_dir.name.endswith(f"_{spin}") else job_dir.name
            out = read_job_output(job_dir, code)
            entry = {"code": code, "role": role, "structure_id": sid, "spin_state": spin, "status": out["status"]}
            for key in ("energy_eV", "fmax_eV_per_A", "n_frames", "detail"):
                if key in out:
                    entry[key] = out[key]
            jobs[f"{code}/{job_dir.name}"] = entry
            if out["status"] not in ("ok", "unconverged"):
                continue
            if write_training and imported.get(out["path"]) != _signature(out["path"]):
                frames = out["frames"] if all_frames else out["frames"][-1:]
                new_frames += _training_frames(frames, job_dir.name, code, role, spin)
                imported[out["path"]] = _signature(out["path"])
            value = {"energy_eV": out["energy_eV"], "status": out["status"], "spin_state": spin,
                     "job": job_dir.name, "mace": meta.get("mace")}
            if role == "bare_site_reference":
                target = bare.setdefault((code, meta.get("reference_for", sid)), {})
            elif role == "gas_molecule_reference":
                target = gas.setdefault((code, meta.get("adsorbate", sid)), {})
            elif meta.get("adsorbate_indices"):
                target = complexes.setdefault((code, sid), {"adsorbate": meta.get("adsorbate")})
            else:
                continue
            target[spin or "single"] = value

    binding = []
    for (code, sid), states in sorted(complexes.items()):
        formula = states.pop("adsorbate", None)
        row = {"structure_id": sid, "code": code, "adsorbate": formula}
        best = min(states.values(), key=lambda v: v["energy_eV"])
        row["complex_spin_states_eV"] = {k: round(v["energy_eV"], 5) for k, v in states.items()}
        row["complex_lowest_spin"] = best["spin_state"]
        bare_states = bare.get((code, sid))
        gas_states = gas.get((code, formula)) if formula else None
        mace = best.get("mace") or {}
        if mace.get("E_ads_eV") is not None:
            row["E_ads_MACE_eV"] = mace["E_ads_eV"]
            if mace.get("E_ads_spread_eV") is not None:
                row["MACE_committee_spread_eV"] = mace["E_ads_spread_eV"]
        if not bare_states or not gas_states:
            row["status"] = "waiting for " + " and ".join(
                name for name, ok in (("bare-site job", bare_states), ("gas job", gas_states)) if not ok)
            binding.append(row)
            continue
        best_bare = min(bare_states.values(), key=lambda v: v["energy_eV"])
        best_gas = min(gas_states.values(), key=lambda v: v["energy_eV"])
        be = best["energy_eV"] - best_bare["energy_eV"] - best_gas["energy_eV"]
        row.update({"bare_spin_states_eV": {k: round(v["energy_eV"], 5) for k, v in bare_states.items()},
                    "bare_lowest_spin": best_bare["spin_state"], "BE_DFT_eV": round(be, 4), "status": "ok"})
        if any(v["status"] == "unconverged" for v in (best, best_bare, best_gas)):
            row["status"] = "ok, but a relaxation hit its step limit: rerun it before trusting this BE"
        if "E_ads_MACE_eV" in row:
            error = be - row["E_ads_MACE_eV"]
            row["MACE_error_eV"] = round(error, 4)
            row["retrain"] = bool(abs(error) > tolerance)
        binding.append(row)

    added = 0
    training_path = root / "training_set.extxyz"
    if write_training and new_frames:
        write(training_path, new_frames, format="extxyz", append=training_path.exists())
        added = len(new_frames)
    counts: dict[str, int] = {}
    for entry in jobs.values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_status_counts": counts,
        "binding_energies": binding,
        "jobs": jobs,
        "training_set": str(training_path) if training_path.exists() else None,
        "frames_added_this_import": added,
        "tolerance_eV": tolerance,
        "imported_outputs": imported,
        "note": "BE uses the lowest-energy spin state of the complex and of its bare site. retrain=true marks "
                "structures where |BE_DFT - E_ads_MACE| exceeds the tolerance; their frames are in training_set.extxyz "
                "(labels REF_energy / REF_forces / REF_stress).",
    }
    results_path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    session.log("dft_import", {k: out[k] for k in ("job_status_counts", "frames_added_this_import")}
                | {"binding_energies": [{k: r.get(k) for k in ("structure_id", "code", "BE_DFT_eV", "E_ads_MACE_eV",
                                                                "MACE_error_eV", "retrain", "status")}
                                        for r in binding]})
    return {k: v for k, v in out.items() if k not in ("imported_outputs", "jobs")} | {"jobs_total": len(jobs)}
