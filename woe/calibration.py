"""The detection threshold from innocent texts, set by the tune stage (step 5, 5_tune.py).

`calibrate` audits every innocent source with a detector; `thresholds` turns the Z_cal scores into each source's
threshold, its 1 - fpr quantile (upper interpolation), and the detection threshold, the largest of them (the worst case),
so that no source alone is flagged more often than fpr. `write_calibration` writes the calibration folder step 6 reads,
inside the tune run (5_tune/<model>/<run>/calibration_<adapter>/): thresholds.json and audits.jsonl."""
from __future__ import annotations

import logging
import statistics
from pathlib import Path

from woe.artifacts import write_json, write_jsonl
from woe.config import check
from woe.detect import Audit, Detector, audit_row
from woe.sources import Texts
from woe.stats import threshold_at_fpr, worst_case_threshold


def thresholds(audits: dict[str, list[Audit]], fpr: float, min_null: int) -> dict:
    """Every source's threshold, text count and mean Z_cal, and the detection threshold, the largest of the sources' thresholds."""
    scores = {source: [audit.z_cal for audit in source_audits] for source, source_audits in audits.items()}
    for source, z in scores.items():
        check(len(z) >= min_null, f"{len(z)} {source} texts >= {min_null}")
    worst, threshold = worst_case_threshold(scores, fpr)
    sources = {source: {"threshold": threshold_at_fpr(z, fpr), "n": len(z), "mean_z_cal": statistics.fmean(z)}
               for source, z in scores.items()}
    return {"threshold": threshold, "worst_source": worst, "sources": sources}


def calibrate(detector: Detector, texts: dict[str, Texts], fpr: float, min_null: int) -> tuple[dict, list[dict], dict[str, list[Audit]]]:
    """Audits every innocent source with `detector`; returns the thresholds, one audit row per text and the audits by source."""
    audits, rows = {}, []
    for source, (identities, generations) in texts.items():
        logging.info("auditing %d %s texts", len(generations), source)
        audits[source] = detector.audit(generations)
        rows += [audit_row(audit, kind=source, **identity) for identity, audit in zip(identities, audits[source])]
    return thresholds(audits, fpr, min_null), rows, audits


def write_calibration(run_dir: Path, detector: Detector, result: dict, rows: list[dict], fpr: float, max_tokens: int, runs: dict) -> None:
    """thresholds.json (the detector, the FPR, the scored length, the source runs and the thresholds) and audits.jsonl."""
    write_json(run_dir / "thresholds.json", {
        "model": detector.model_id, "adapter": str(detector.adapter_dir.resolve()) if detector.adapter_dir else None,
        "payload_run": str(detector.payload_run.resolve()), "fpr": fpr, "max_tokens": max_tokens,
        "runs": {source: str(Path(run).resolve()) for source, run in runs.items()}, **result,
    })
    write_jsonl(run_dir / "audits.jsonl", rows)
    for source, entry in result["sources"].items():
        logging.info("%6s | %4d texts | mean Z_cal %5.2f | threshold %.3f", source, entry["n"], entry["mean_z_cal"], entry["threshold"])
    logging.info("detection threshold %.3f, set by the %s texts | written to %s", result["threshold"], result["worst_source"],
                 run_dir / "thresholds.json")
