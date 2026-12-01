"""Step 6: detection on the test split: the watermark's test texts and the innocent sources, or any texts.

The calibration is the one step 5 wrote for the seed-checked adapter (thresholds of the tune split, scored on their first
max_tokens tokens). The step runs in one of two modes.

Evaluating the watermark (the default): the step generates the watermark's texts with the calibration's adapter on the
prompts of the clean test run of step 4 (--clean_run; 500 per dataset by default, as many as that run has), following its
sampling and length, and audits them: their share flagged is the true-positive rate. --generations audits the texts an
earlier run of this step generated instead (for example again under a calibration of another length, without
regenerating them). The four innocent sources of the test split (--clean_run, --human_run, --benign_run, --other_run, all
required, built as in step 5, woe.sources) give each source's share flagged, its held-out false-positive rate.

Scoring any texts (--texts): the step audits a JSONL file of texts and gives each a verdict; the texts arrive as plain text
and are tokenized with the detector model's tokenizer, and a text without a prompt uses its own first token as the prompt,
so it needs one token more. The innocent sources are not read: their rates do not depend on the texts scored.

Unless --no_perplexity, the step also measures the text quality of the watermark's test texts and of the benign test texts, as
step 5 does on tune (woe.metrics.quality_against_clean): after detection the model is released and the
oracle scores every text on the calibration's length, against the clean test run's texts on the same prompts (the
perplexity change), with repeated 4-grams, distinct-2 and distinct-3. The benign texts, a plain-text source, are measured
as their detection scores them, re-tokenized with the detector's tokenizer. The detection results are written before the
oracle loads, so a failure there keeps them; the quality is then added to summary.json.

The verdict uses the score of the whole text: watermarked if its Z_cal is above the calibration's threshold, the worst
case over the four sources (every source's own threshold is in the calibration's thresholds.json). Every text is
cut at the calibration's length (max_tokens, 400), and a text of a file that is shorter gets no verdict: the calibration's
false-positive rate holds for texts of its length.

Output: <artifact_root>/6_detect/<model>/<run_name>/ with
  generations.jsonl the watermark's test texts as generated, uncut (step 4's format), when the step generated them; a
                    later run re-audits them with --generations,
  detections.jsonl  one row per text: its kind (watermark, texts, or an innocent source), identity, length, Z_cal, the
                    standard KGW z, threshold and verdict, triggered positions and green hits, and the text scored: cut to
                    the calibration's length, decoded from the cut token ids,
  summary.json      the threshold and the innocent source that set it (the worst case), and per kind the mean Z_cal and the
                    share of texts flagged with its 95% interval (for the watermark's texts the true-positive rate, by a
                    bootstrap over the test scores and the tune scores the threshold came from, 1,000 resamples; for
                    an innocent source its false-positive rate, by the exact binomial (Clopper-Pearson) interval), next to
                    the worst case the same under each source's own tune threshold (the watermark's by_source, an innocent
                    source's own_threshold), and unless --no_perplexity the text quality of the watermark's and the benign texts
                    and of the clean texts,
  config.json       the full configuration,
  log.txt           the log of the run.

Before anything is generated, the step checks that no text of the test split shares a document or question with the tune
texts the calibration was set on (by stream row, the other family's and the human passages included).

What to check in the log: the "check ok" lines (the held-out check, the clean run is the clean model's on the test split, every
innocent run from the test split and the right model, every text at full length, the re-audited texts too) and the table at
the end, with the source that set the threshold.
"""
from __future__ import annotations

import argparse
import logging
import statistics
from pathlib import Path

from woe.artifacts import read_json, read_jsonl, write_json, write_jsonl
from woe.config import add_common_args, check, dump_config, load_config, log_to, setup_logging, stage_dir
from woe.data import load_prompts
from woe.detect import Audit, Detector
from woe.generate import DecodingConfig, Generation, cut_generation, generate_rows, retokenized
from woe.metrics import DEFAULT_ORACLE, quality_against_clean
from woe.models import load_tokenizer
from woe.sources import SOURCES, as_received, check_full_length, check_same_generation, innocent_sources, own_texts
from woe.stats import bootstrap_tpr_ci, clopper_pearson, flagged_by_source

WATERMARK, TEXTS = "watermark", "texts"  # the kinds of the suspect texts: the watermark's own, or a file's


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 6: measures detection on the held-out test split, or scores any given texts.")
    add_common_args(parser, model=False)
    parser.add_argument("--calibration", required=True,
                        help="step 5's calibration folder, 5_tune/<model>/<run>/calibration_<adapter>")
    suspect = parser.add_mutually_exclusive_group()
    suspect.add_argument("--generations",
                         help="earlier run folder of this step whose watermark texts are audited again (not one made with --generations "
                              "or --texts)")
    suspect.add_argument("--texts",
                         help='JSONL file of any texts, one {"text": ..., "prompt": ... (optional), "id": ... (optional)} per line')
    parser.add_argument("--clean_run", default=None,
                        help="step 4's run of the clean model on the test split: the prompts, sampling and length of the watermark's "
                             "texts, and the clean source")
    parser.add_argument("--human_run", default=None, help="step 4's run of the human passages on the test split")
    parser.add_argument("--benign_run", default=None, help="step 4's run of the benign fine-tune on the test split")
    parser.add_argument("--other_run", default=None, help="step 4's run of the other model family on the test split")
    parser.add_argument("--no_perplexity", action="store_true",
                        help="skip the text quality of the watermark's and the benign test texts, scored by default with the oracle "
                             "(perplexity change against the clean test run, repetition); --texts never measures it")
    parser.add_argument("--oracle", default=DEFAULT_ORACLE,
                        help="oracle model of the text quality; a smaller one, or one of another family than the target, "
                             "also works")
    parser.add_argument("--oracle_batch_size", type=int, default=16, help="texts per oracle batch")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="texts per generation and audit batch; batch b is sampled with the clean run's random state + b, so the texts "
                             "reproduce exactly only at the same batch size")
    args = parser.parse_args(argv)
    runs = (args.clean_run, args.human_run, args.benign_run, args.other_run)
    if args.texts and any(runs):
        parser.error("--texts scores the given texts only; the innocent sources' rates do not depend on them (leave out the "
                     "--*_run options)")
    if not args.texts and not all(runs):
        parser.error("evaluating the watermark needs the test split's four innocent sources: --clean_run, --human_run, --benign_run "
                     "and --other_run")
    return args


def file_texts(path: str, tokenizer, max_tokens: int) -> tuple[list[dict], list[Generation | None]]:
    """The texts of a JSONL file, tokenized with the detector's tokenizer and cut at `max_tokens`; None for a text shorter
    than that, which gets no verdict: the calibration's false-positive rate holds for texts of its length."""
    rows = read_jsonl(path)
    check(all("text" in row for row in rows), f"every row of {path} has a 'text' field")
    identities = [{"id": row.get("id", line)} for line, row in enumerate(rows)]
    generations = [retokenized(tokenizer, row["text"], row.get("prompt"), max_tokens) for row in rows]
    return identities, [g if len(g.gen_ids) == max_tokens else None for g in generations]


def verdict(audit: Audit | None, threshold: float) -> dict:
    """The text's Z_cal against the threshold, and the verdict; no verdict for a text shorter than the calibrated length."""
    if audit is None:  # the same fields as a scored text's, empty
        return {"n_tokens": None, "z_cal": None, "threshold": None, "watermarked": None, "z": None, "triggers": None, "hits": None,
                "expected": None}
    return {"n_tokens": audit.gen_len, "z_cal": audit.z_cal, "threshold": threshold, "watermarked": audit.z_cal > threshold,
            "z": audit.z, "triggers": audit.triggers, "hits": audit.hits, "expected": audit.expected}


def kind_summary(audits: list[Audit], threshold: float) -> dict:
    """For the audited texts of one kind: their count, mean Z_cal, the number and share flagged."""
    z = [audit.z_cal for audit in audits]
    flagged = sum(value > threshold for value in z)
    return {"n": len(z), "mean_z_cal": statistics.fmean(z) if z else None, "threshold": threshold, "n_flagged": flagged,
            "flagged": flagged / len(z) if z else None}


def identities_of(run_dirs) -> set[tuple[str, int]]:
    """The (dataset, stream row) of every text of the runs: their prompts' documents and questions, or the human passages'."""
    return {(row["dataset"], row["index"]) for run in run_dirs if run for row in read_jsonl(Path(run) / "generations.jsonl")}


def test_quality(args: argparse.Namespace, watermark_rows: list[dict], watermark_decoding: dict, max_tokens: int) -> dict:
    """The text quality of the watermark's test texts and of the benign test texts against the clean test run, as step 5
    measures it on tune (woe.metrics.quality_against_clean), on the first `max_tokens` tokens of every text. The benign
    texts, a plain-text source, are measured as their detection scores them (`woe.sources.as_received`)."""
    tokenizer = load_tokenizer(args.model)
    benign = as_received(read_jsonl(Path(args.benign_run) / "generations.jsonl"), tokenizer, max_tokens)
    sets = {WATERMARK: watermark_rows, "benign": benign}
    decodings = {"clean": load_config(args.clean_run)["decoding"], WATERMARK: watermark_decoding,
                 "benign": load_config(args.benign_run)["decoding"]}
    clean_rows = read_jsonl(Path(args.clean_run) / "generations.jsonl")
    return quality_against_clean(args.oracle, sets, clean_rows, decodings, tokenizer, max_tokens, args.oracle_batch_size)


def check_held_out(calibration: dict, test_runs: list, watermark: set[tuple[str, int]]) -> None:
    """No text of the test split shares a document or question with the texts the calibration was set on: every innocent
    run of both splits and the watermark's test prompts, compared by stream row (one shuffled stream per dataset, the same for
    every model), the other family's and the human passages included."""
    tune = identities_of(calibration["runs"].values())
    test = identities_of(test_runs) | watermark
    shared = tune & test
    check(not shared, f"the test split's {len(test)} documents share none with the calibration's {len(tune)} tune documents "
                      f"({len(shared)} shared{', e.g. ' + str(sorted(shared)[:3]) if shared else ''})")


def default_run_name(args: argparse.Namespace, calibration: dict) -> str:
    """<input>_vs_<adapter>_fpr<fpr>_t<length>, the input `test` or the file's name without its extension; e.g. test_vs_wm_4202027_fpr0.01_t400."""
    detector_name = Path(args.calibration).resolve().name.removeprefix("calibration_")
    if detector_name == "reference":
        detector_name = f"reference_{Path(calibration['payload_run']).name}"
    input_name = Path(args.texts).stem if args.texts else "test"
    return f"{input_name}_vs_{detector_name}_fpr{calibration['fpr']:g}_t{calibration['max_tokens']}"


def audit_kinds(detector: Detector, kinds: dict[str, tuple[list[dict], list[Generation | None]]], calibration: dict,
                tune_scores: dict[str, list[float]]) -> tuple[dict, list[dict]]:
    """Audits the texts of every kind under the calibration's threshold; returns per kind its summary with the interval of
    its flagged share (the watermark's: a bootstrap over its scores and the tune scores the threshold came from;
    an innocent source's: the exact binomial interval), the same under each source's own threshold (the watermark's
    `by_source`, an innocent source's `own_threshold`), and one detection row per text."""
    threshold = calibration["threshold"]
    rows, summary = [], {}
    for kind, (identities, generations) in kinds.items():
        audited = [i for i, generation in enumerate(generations) if generation is not None]
        audits: list[Audit | None] = [None] * len(generations)
        logging.info("auditing %d %s texts", len(audited), kind)
        for i, audit in zip(audited, detector.audit([generations[i] for i in audited])):
            audits[i] = audit
        rows += [{"kind": kind, **identity, **verdict(audit, threshold), "trigger_positions": audit.trigger_positions if audit else [],
                  "hit_positions": audit.hit_positions if audit else [], "text": generation.text if generation else None}
                 for identity, generation, audit in zip(identities, generations, audits)]
        scored = [audit for audit in audits if audit is not None]
        entry = {"n_texts": len(generations), "n_too_short": len(generations) - len(scored), **kind_summary(scored, threshold)}
        z = [audit.z_cal for audit in scored]
        if kind == WATERMARK:
            entry["flagged_ci"] = list(bootstrap_tpr_ci(z, list(tune_scores.values()), calibration["fpr"]))
            entry["by_source"] = flagged_by_source(z, tune_scores, calibration["fpr"])
        elif kind in SOURCES:
            entry["flagged_ci"] = list(clopper_pearson(entry["n_flagged"], entry["n"]))
            own = calibration["sources"][kind]["threshold"]
            n_flagged = sum(value > own for value in z)
            entry["own_threshold"] = {"threshold": own, "n_flagged": n_flagged, "flagged": n_flagged / len(z),
                                      "flagged_ci": list(clopper_pearson(n_flagged, len(z)))}
        summary[kind] = entry
    return summary, rows


def write_results(run_dir: Path, args: argparse.Namespace, calibration: dict, summary: dict, rows: list[dict],
                  quality: dict | None) -> None:
    """detections.jsonl, summary.json and the table at the end of the log."""
    write_jsonl(run_dir / "detections.jsonl", rows)
    write_json(run_dir / "summary.json", {"calibration": str(Path(args.calibration).resolve()), "fpr": calibration["fpr"],
                                          "max_tokens": calibration["max_tokens"], "threshold": calibration["threshold"],
                                          "worst_source": calibration["worst_source"], "kinds": summary, "quality": quality})
    logging.info("threshold %.2f, set by the %s texts of the tune split (the worst case of the four sources)", calibration["threshold"],
                 calibration["worst_source"])
    logging.info("kind | texts | mean Z_cal | flagged [95% interval]")
    for kind, entry in summary.items():
        if entry["n"]:
            interval = "[%.3f, %.3f]" % tuple(entry["flagged_ci"]) if "flagged_ci" in entry else ""
            logging.info("%9s | %5d | %10.2f | %.3f %s", kind, entry["n"], entry["mean_z_cal"], entry["flagged"], interval)
        else:
            logging.info("%9s | no text long enough to audit", kind)
    if WATERMARK in summary:
        log_by_source(summary, calibration)
    logging.info("written to %s", run_dir)


def log_by_source(summary: dict, calibration: dict) -> None:
    """The watermark's share flagged under each innocent source's own tune threshold and under the worst case, the largest of
    them, and each source's held-out false-positive rate under its own threshold: what each source alone would allow."""
    watermark = summary[WATERMARK]
    sources = list(watermark["by_source"])
    logging.info("rate [95%% interval] (threshold) under each source's own threshold and under the largest | %s | worst case",
                 " | ".join(sources))
    cells = [f"{rate['tpr']:.3f} [{rate['tpr_ci'][0]:.3f}, {rate['tpr_ci'][1]:.3f}] ({rate['threshold']:.2f})"
             for rate in watermark["by_source"].values()]
    cells.append(f"{watermark['flagged']:.3f} [{watermark['flagged_ci'][0]:.3f}, {watermark['flagged_ci'][1]:.3f}] "
                 f"({calibration['threshold']:.2f}, {calibration['worst_source']})")
    logging.info("watermark, true-positive rate | %s", " | ".join(cells))
    cells = [f"{summary[source]['own_threshold']['flagged']:.3f} [{summary[source]['own_threshold']['flagged_ci'][0]:.3f}, "
             f"{summary[source]['own_threshold']['flagged_ci'][1]:.3f}]" for source in sources]
    logging.info("the source itself, false-positive rate | %s | per source in the table above", " | ".join(cells))


def score_texts(args: argparse.Namespace, calibration: dict) -> None:
    """--texts: a verdict for every text of the file under the calibration's threshold."""
    run_dir = stage_dir(args, "6_detect", args.run_name)
    log_to(run_dir)
    if calibration["adapter"]:
        detector = Detector(adapter_dir=calibration["adapter"], batch_size=args.batch_size)
    else:
        detector = Detector(payload_run=calibration["payload_run"], batch_size=args.batch_size)
    dump_config(args, run_dir, extra={"adapter": calibration["adapter"], "max_tokens": calibration["max_tokens"]})
    kinds = {TEXTS: file_texts(args.texts, detector.tokenizer, calibration["max_tokens"])}
    summary, rows = audit_kinds(detector, kinds, calibration, tune_scores={})
    write_results(run_dir, args, calibration, summary, rows, quality=None)


def evaluate_watermark(args: argparse.Namespace, calibration: dict) -> None:
    """The watermark's test texts (generated on the clean test run's prompts, or an earlier run's with --generations) and the
    test split's four innocent sources under the calibration's threshold, and unless --no_perplexity their text quality."""
    max_tokens = calibration["max_tokens"]
    check(calibration["adapter"] is not None, "the watermark's test texts come from the calibration's adapter (this is the reference "
                                              "sampler's calibration: give --texts)")
    test_runs = [args.clean_run, args.human_run, args.benign_run, args.other_run]
    decoding = prompts = None
    if args.generations:
        earlier = load_config(args.generations)
        check(earlier.get("adapter") == calibration["adapter"], f"{args.generations} holds the texts of the calibration's adapter "
                                                                f"{calibration['adapter']} (got {earlier.get('adapter')})")
        check((Path(args.generations) / "generations.jsonl").exists() and earlier.get("decoding") is not None,
              f"{args.generations} is a run of this step that generated the watermark's texts (a run with --generations or --texts "
              "holds none; point at the run it re-audited)")
        watermark_decoding = earlier["decoding"]
        watermark_ids = identities_of([args.generations])
    else:
        clean_config = load_config(args.clean_run)
        clean_args = clean_config["args"]
        check(clean_args.get("source") == "clean" and clean_args["split"] == "test" and clean_args["model"] == args.model,
              f"clean run {args.clean_run} is the clean {args.model} on the test split")
        decoding = DecodingConfig(**clean_config["decoding"])
        check(max_tokens <= decoding.max_new_tokens, f"the calibration's length {max_tokens} <= the clean run's {decoding.max_new_tokens}")
        watermark_decoding = clean_config["decoding"]
        prompts = load_prompts(args.clean_run)
        watermark_ids = {(item.dataset, item.index) for item in prompts}
    check_held_out(calibration, test_runs, watermark_ids)  # before the model loads: a refusal costs nothing
    check_same_generation(calibration["runs"], dict(zip(SOURCES, test_runs)))
    run_dir = stage_dir(args, "6_detect", args.run_name)
    log_to(run_dir)

    detector = Detector(adapter_dir=calibration["adapter"], batch_size=args.batch_size)
    dump_config(args, run_dir, extra={"adapter": calibration["adapter"], "split": "test", "max_tokens": max_tokens,
                                      "decoding": watermark_decoding})  # of the texts audited, generated or earlier
    if args.generations:
        watermark_rows = read_jsonl(Path(args.generations) / "generations.jsonl")
        watermark = own_texts(args.generations, detector.tokenizer, max_tokens)
        check_full_length(WATERMARK, watermark, max_tokens, f"; re-audit texts of at least the calibration's {max_tokens} tokens")
    else:
        generations, watermark_rows = generate_rows(detector.model, detector.tokenizer, prompts, decoding, args.batch_size)
        write_jsonl(run_dir / "generations.jsonl", watermark_rows)
        watermark = ([{"dataset": item.dataset, "index": item.index} for item in prompts],
                     [cut_generation(g, detector.tokenizer, max_tokens) for g in generations])
    kinds = {WATERMARK: watermark, **innocent_sources(args.model, detector.tokenizer, max_tokens, "test", *test_runs)}
    tune_scores: dict[str, list[float]] = {}
    for row in read_jsonl(Path(args.calibration) / "audits.jsonl"):
        tune_scores.setdefault(row["kind"], []).append(row["z_cal"])
    summary, rows = audit_kinds(detector, kinds, calibration, tune_scores)

    detector.release()
    write_results(run_dir, args, calibration, summary, rows, quality=None)  # first, so that a failure of the oracle keeps them
    if not args.no_perplexity:
        quality = test_quality(args, watermark_rows, watermark_decoding, max_tokens)
        write_json(run_dir / "summary.json", {**read_json(run_dir / "summary.json"), "quality": quality})
        logging.info("text quality added to %s", run_dir / "summary.json")


def main(argv: list[str] | None = None) -> None:
    """Runs the step; `argv` replaces the command line (None reads sys.argv)."""
    args = parse_args(argv)
    setup_logging()
    calibration = read_json(Path(args.calibration) / "thresholds.json")
    args.model = calibration["model"]
    args.run_name = args.run_name or default_run_name(args, calibration)
    if args.texts:
        score_texts(args, calibration)
    else:
        evaluate_watermark(args, calibration)


if __name__ == "__main__":
    main()
