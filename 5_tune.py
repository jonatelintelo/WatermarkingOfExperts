"""Step 5: the tune split: thresholds, the seed check of a watermark adapter and, optionally, the choice of δ.

On the first --n_prompts (100) prompts of each dataset of the tune split, read from the clean tune run of step 4
(--clean_run) in the order step 4 would draw them, the step generates the texts of every watermark adapter given
(--adapters: step 3's adapters of one payload, one per δ) and of the reference sampler at each of their δ values (the
clean model with the KGW bias at its triggered positions, the distribution the adapters imitate). Generation follows the sampling and length of that clean run, so every text compares with the clean
model's on the same prompt. Each adapter, and the reference sampler once (its detector is the clean model, whatever δ), is
calibrated on the tune split's four innocent sources of step 4: every text scored on its first --max_tokens tokens
(default: the clean run's length), each source's threshold its 1 - fpr quantile, the detection threshold the largest of
them (the worst case). The calibration is written for step 6. Then the step measures the share of each set's texts
flagged, in-sample, since the thresholds come from the same split. The results are written to summary.json before the
oracle of the text quality loads, so a failure there keeps them; the text quality and the δ rule's choice are then added.

  Seed check: secret seeds differ in strength, so every new seed is checked before use: its adapter must have at least
  --min_seed_tpr (90%) of its texts flagged; the log ends with SEED CHECK PASSED (keep the seed) or SEED CHECK FAILED
  (draw a new secret seed and repeat steps 2 and 3). The tune split only is used, so the test split stays held out.
  Choice of δ: with adapters at several δ, the step names the δ the rule picks (woe/selection.py) from the text quality it
  measures by default: among the adapters whose perplexity change does not
  exceed the reference sampler's at the same δ, the knee of the curve of the share flagged against the perplexity change.
  Like every number of this step it is in-sample on the tune split.

Output: <artifact_root>/5_tune/<model>/<run_name>/ with
  summary.json            per set (adapter or reference sampler): δ, texts, threshold and the source setting it, mean Z_cal,
                          the share flagged (tpr) with its 95% interval (a bootstrap: 1,000 resamples of the set
                          and of every innocent source, the threshold recomputed from each), the same under each
                          innocent source's own threshold (by_source), and unless --no_perplexity the
                          perplexity change, repeated 4-grams, distinct-2 and distinct-3 (and the clean texts' own quality);
                          the seed check of every adapter; the δ rule's choice when it applies,
  generations_<set>.jsonl the texts of every set, as step 4 writes them,
  audits_<set>.jsonl      every text's Z_cal and counts,
  config.json             the full configuration,
  log.txt                 the log of the run,
  calibration_<adapter>/  per adapter the calibration step 6 reads (--calibration): thresholds.json (the thresholds, the
                          scored length, the FPR and the innocent runs), audits.jsonl (every innocent text's score) and
                          config.json (this run's configuration), and calibration_reference/ for the reference sampler.
The run's default name is the adapter's (or sweep_<payload> for several), the FPR and the scored length, e.g.
wm_4202027_fpr0.01_t400. A run with another --max_tokens, such as 300, regenerates only the tune texts.

What to check in the log: the "check ok" lines (every adapter a watermark adapter of the same model and payload, every
innocent run the right source of the right model on the tune split, every text at full length, at least --min_null texts
per source), the two tables at the end (every set under the worst case, then under each source's own threshold next to
the worst case) and the seed check lines.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

from woe.artifacts import read_jsonl, write_json, write_jsonl
from woe.calibration import calibrate, write_calibration
from woe.config import add_common_args, check, dump_config, load_config, log_to, setup_logging, stage_dir
from woe.data import PromptItem, first_prompts, load_prompts
from woe.detect import Detector, audit_row
from woe.generate import DecodingConfig, Generation, TriggeredGreenBias, cut_generation, generate_rows
from woe.metrics import DEFAULT_ORACLE, quality_against_clean
from woe.models import load_tokenizer
from woe.selection import select_operating_point
from woe.sources import Texts, innocent_sources
from woe.stats import bootstrap_tpr_ci, flagged_by_source, tpr_at

QUALITY_KEYS = ("ppl", "clean_ppl_same_prompts", "rel_ppl_change", "rep4", "distinct2", "distinct3")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 5: sets the detection threshold and runs the seed check on the tune split, "
                                                 "and picks δ among several adapters.")
    add_common_args(parser, model=False)
    parser.add_argument("--adapters", nargs="+", required=True, help="step 3's watermark adapter run folders of one payload, one per δ")
    parser.add_argument("--clean_run", required=True, help="step 4's run of the clean model on the tune split")
    parser.add_argument("--human_run", required=True, help="step 4's run of the human passages on the tune split")
    parser.add_argument("--benign_run", required=True, help="step 4's run of the benign fine-tune on the tune split")
    parser.add_argument("--other_run", required=True, help="step 4's run of the other model family on the tune split")
    parser.add_argument("--n_prompts", type=int, default=100,
                        help="prompts per dataset (C4 and ELI5), the first of the tune split; 100 is the method (the seed check's "
                             "200 texts), fewer only for tests")
    parser.add_argument("--max_tokens", type=int, default=None,
                        help="tokens scored per text, from its start (default: the clean run's length)")
    parser.add_argument("--fpr", type=float, default=0.01,
                        help="false-positive rate every source is held to; below 0.01, a threshold of 1,000 texts per source rests "
                             "on fewer than 10 texts above it")
    parser.add_argument("--min_null", type=int, default=1000,
                        help="fewest texts per source a threshold may rest on; 1,000 is the method's count, lower only for tests")
    parser.add_argument("--min_seed_tpr", type=float, default=0.9,
                        help="share of an adapter's texts the seed check requires flagged")
    parser.add_argument("--no_perplexity", action="store_true",
                        help="skip the text quality, which every set gets by default from the oracle (perplexity change against the "
                             "clean model, repetition); the δ rule needs it")
    parser.add_argument("--oracle", default=DEFAULT_ORACLE,
                        help="oracle model of the text quality; a smaller one, or one of another family than the target, "
                             "also works")
    parser.add_argument("--oracle_batch_size", type=int, default=16, help="texts per oracle batch")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="texts per generation and audit batch; batch b is sampled with the clean run's random state + b, so the texts "
                             "reproduce exactly only at the same batch size")
    return parser.parse_args(argv)


def check_inputs(args: argparse.Namespace) -> tuple[Path, list[dict], dict]:
    """The adapters' payload run, the adapters' configs and the clean run's config, checked: every adapter a watermark
    adapter of the clean run's model, one payload for all, and the clean run the clean source on the tune split."""
    adapter_configs = [load_config(adapter) for adapter in args.adapters]
    for adapter, config in zip(args.adapters, adapter_configs):
        check(config.get("recipe") == "watermark", f"adapter {adapter} is a watermark adapter (recipe {config.get('recipe')})")
    payloads = {str(Path(config["payload_run"]).resolve()) for config in adapter_configs}
    check(len(payloads) == 1, f"one payload for every adapter (got {sorted(payloads)})")
    clean_config = load_config(args.clean_run)
    clean_args = clean_config["args"]
    check(clean_args.get("source") == "clean" and clean_args["split"] == "tune",
          f"clean run {args.clean_run} is the clean source on the tune split (source {clean_args.get('source')}, split "
          f"{clean_args['split']})")
    model = clean_args["model"]
    check(all(config["args"]["model"] == model for config in adapter_configs), f"every adapter belongs to the clean run's model {model}")
    return Path(payloads.pop()), adapter_configs, clean_config


def calibrate_detector(detector: Detector, name: str, innocent: dict[str, Texts], runs: dict[str, str], args: argparse.Namespace,
                       run_dir: Path) -> dict:
    """Calibrates `detector` on the innocent sources and writes its folder calibration_<name>/ for step 6; returns the
    calibration (`woe.calibration.thresholds`) with every source's audits and the FPR, for `measure`."""
    result, rows, audits = calibrate(detector, innocent, args.fpr, args.min_null)
    calibration_dir = run_dir / f"calibration_{name}"
    calibration_dir.mkdir(exist_ok=True)
    dump_config(args, calibration_dir, extra={"written_by": "5_tune.py", "tune_run": str(run_dir),
                                              "payload_run": str(detector.payload_run.resolve())})
    write_calibration(calibration_dir, detector, result, rows, args.fpr, args.max_tokens, runs)
    return {**result, "audits": audits, "fpr": args.fpr}


def measure(detector: Detector, generations: list[Generation], calibration: dict, max_tokens: int) -> tuple[list, dict]:
    """Audits the texts on their first `max_tokens` tokens; returns the audits and the set's mean Z_cal, its share flagged
    under the worst case (tpr) with the share's 95% interval (a bootstrap over the set's and every innocent
    source's scores), and the share and interval under each source's own threshold (by_source)."""
    audits = detector.audit([cut_generation(g, detector.tokenizer, max_tokens) for g in generations])
    z = [audit.z_cal for audit in audits]
    sources = {source: [audit.z_cal for audit in source_audits] for source, source_audits in calibration["audits"].items()}
    return audits, {"n": len(z), "mean_z_cal": sum(z) / len(z), "tpr": tpr_at(z, calibration["threshold"]),
                    "tpr_ci": list(bootstrap_tpr_ci(z, list(sources.values()), calibration["fpr"])),
                    "by_source": flagged_by_source(z, sources, calibration["fpr"])}


def run_set(name: str, delta: float, detector: Detector, calibration: dict, prompts: list[PromptItem], decoding: DecodingConfig,
            args: argparse.Namespace, run_dir: Path, sampler: TriggeredGreenBias | None = None) -> dict:
    """One set: generates its texts on `prompts` (the reference sampler's with `sampler`), audits them under `calibration`,
    and writes generations_<name>.jsonl and audits_<name>.jsonl; returns the set's entry of summary.json, with its
    generation rows under `rows` for the oracle."""
    generations, rows = generate_rows(detector.model, detector.tokenizer, prompts, decoding, args.batch_size, sampler)
    write_jsonl(run_dir / f"generations_{name}.jsonl", rows)
    audits, entry = measure(detector, generations, calibration, args.max_tokens)
    write_jsonl(run_dir / f"audits_{name}.jsonl", [audit_row(audit, kind=name, dataset=item.dataset, index=item.index)
                                                  for item, audit in zip(prompts, audits)])
    return {"name": name, "delta": delta, "reference": sampler is not None, "threshold": calibration["threshold"],
            "worst_source": calibration["worst_source"], **entry, "rows": rows}


def log_by_source(sets: list[dict]) -> None:
    """The share of every set flagged under each innocent source's own threshold and under the worst case, the largest of
    them: which source sets the threshold, and how much of the detection rate it costs."""
    logging.info("set | %s | worst case: share flagged [95%% interval] (threshold) under each source's own threshold and under "
                 "the largest", " | ".join(sets[0]["by_source"]))
    for entry in sets:
        cells = [f"{rate['tpr']:.3f} [{rate['tpr_ci'][0]:.3f}, {rate['tpr_ci'][1]:.3f}] ({rate['threshold']:.2f})"
                 for rate in entry["by_source"].values()]
        cells.append(f"{entry['tpr']:.3f} [{entry['tpr_ci'][0]:.3f}, {entry['tpr_ci'][1]:.3f}] ({entry['threshold']:.2f}, "
                     f"{entry['worst_source']})")
        logging.info("%s | %s", entry["name"], " | ".join(cells))


def log_results(sets: list[dict], selection: dict | None, seed_checks: list[dict], n_texts: int, run_dir: Path) -> None:
    """The table of every set, the δ rule's choice and the seed check lines at the end of the log."""
    logging.info("set | δ | threshold (source) | mean Z_cal | flagged [95% interval] | perplexity change | repeated 4-grams | "
                 "distinct-2 | distinct-3")
    for entry in sets:
        quality = (f"{entry['rel_ppl_change']:+.1%} | {entry['rep4']:.3f} | {entry['distinct2']:.3f} | {entry['distinct3']:.3f}"
                   if "rel_ppl_change" in entry else "- | - | - | -")
        logging.info("%s | %g | %.2f (%s) | %.2f | %.3f [%.3f, %.3f] | %s", entry["name"], entry["delta"], entry["threshold"],
                     entry["worst_source"], entry["mean_z_cal"], entry["tpr"], *entry["tpr_ci"], quality)
    log_by_source(sets)
    if selection is not None:
        outside = f"; the knee lies {selection['knee_outside_grid']} the grid" if selection["knee_outside_grid"] else ""
        logging.info("the δ rule (in-sample on the tune split): %s, δ %s (%s)%s", selection["selected"],
                     selection["selected_delta"], selection["rule"], outside)
    logging.info("written to %s", run_dir)
    for check in seed_checks:
        share = (f"{100 * check['tpr']:.1f}% [95% interval {100 * check['tpr_ci'][0]:.1f}, {100 * check['tpr_ci'][1]:.1f}] of "
                 f"{check['adapter']}'s {n_texts} tune-split texts are flagged")
        if check["passed"]:
            logging.info("SEED CHECK PASSED: %s (required %.0f%%): keep this seed", share, 100 * check["required"])
        else:
            logging.warning("SEED CHECK FAILED: %s (required %.0f%%): this seed is weak. Draw a new secret seed (2_payload.py) and "
                            "train a new watermark adapter (3_inject.py); the profile, the benign adapter and the innocent texts "
                            "are reused.", share, 100 * check["required"])


def main(argv: list[str] | None = None) -> None:
    """Runs the step; `argv` replaces the command line (None reads sys.argv)."""
    args = parse_args(argv)
    setup_logging()
    payload_run, adapter_configs, clean_config = check_inputs(args)
    model = args.model = clean_config["args"]["model"]
    decoding = DecodingConfig(**clean_config["decoding"])
    args.max_tokens = args.max_tokens or clean_config["args"]["gen_tokens"]
    check(args.max_tokens <= clean_config["args"]["gen_tokens"], f"--max_tokens {args.max_tokens} <= the clean run's length "
          f"{clean_config['args']['gen_tokens']}")

    reference_deltas = sorted({config["args"]["delta"] for config in adapter_configs})
    names = [Path(adapter).resolve().name for adapter in args.adapters] + [f"reference_d{delta:g}" for delta in reference_deltas]
    check(len(set(names)) == len(names), f"set names {names} are distinct")
    sets_name = names[0] if len(args.adapters) == 1 else f"sweep_{payload_run.name}"
    args.run_name = args.run_name or f"{sets_name}_fpr{args.fpr:g}_t{args.max_tokens}"
    run_dir = stage_dir(args, "5_tune", args.run_name)
    log_to(run_dir)

    tokenizer = load_tokenizer(model)
    prompts = first_prompts(load_prompts(args.clean_run), args.n_prompts)
    innocent = innocent_sources(model, tokenizer, args.max_tokens, "tune", args.clean_run, args.human_run, args.benign_run, args.other_run)
    for source, (_, generations) in innocent.items():  # before any model loads, so a short tune run costs no GPU time
        check(len(generations) >= args.min_null, f"{len(generations)} {source} texts >= --min_null {args.min_null}")
    runs = {"clean": args.clean_run, "human": args.human_run, "benign": args.benign_run, "other": args.other_run}
    dump_config(args, run_dir, extra={"payload_run": str(payload_run), "decoding": dataclasses.asdict(decoding), "sets": names,
                                      "n_innocent_texts": {source: len(generations) for source, (_, generations) in innocent.items()}})

    sets = []
    for adapter, config, name in zip(args.adapters, adapter_configs, names):
        detector = Detector(adapter_dir=adapter, batch_size=args.batch_size)
        calibration = calibrate_detector(detector, name, innocent, runs, args, run_dir)
        sets.append(run_set(name, config["args"]["delta"], detector, calibration, prompts, decoding, args, run_dir))
        detector.release()
    detector = Detector(payload_run=payload_run, batch_size=args.batch_size)
    calibration = calibrate_detector(detector, "reference", innocent, runs, args, run_dir)
    for delta, name in zip(reference_deltas, names[len(args.adapters):]):
        sampler = TriggeredGreenBias(detector.tap, detector.payload, detector.spec.top_k, delta)
        sets.append(run_set(name, delta, detector, calibration, prompts, decoding, args, run_dir, sampler))
        logging.info("%s: the bias acted at %.3f of the sampling steps", name, sampler.triggered_steps / sampler.steps)
    detector.release()

    rows = {entry["name"]: entry.pop("rows") for entry in sets}
    seed_checks = [{"adapter": entry["name"], "tpr": entry["tpr"], "tpr_ci": entry["tpr_ci"], "required": args.min_seed_tpr,
                   "passed": entry["tpr"] >= args.min_seed_tpr}
                  for entry in sets if not entry["reference"]]
    summary = {"split": "tune", "n_prompts": args.n_prompts, "max_tokens": args.max_tokens, "fpr": args.fpr,
               "payload_run": str(payload_run), "sets": sets, "clean_quality": None, "seed_checks": seed_checks, "selection": None}
    write_json(run_dir / "summary.json", summary)  # before the oracle loads, so a failure there keeps the seed checks
    if not args.no_perplexity:
        clean_rows = read_jsonl(Path(args.clean_run) / "generations.jsonl")
        decodings = {name: clean_config["decoding"] for name in ("clean", *names)}  # every set is sampled as the clean run
        quality = quality_against_clean(args.oracle, rows, clean_rows, decodings, tokenizer, args.max_tokens, args.oracle_batch_size)
        summary["clean_quality"] = quality["clean"]
        for entry in sets:
            entry.update({key: quality[entry["name"]][key] for key in QUALITY_KEYS})
        if len(args.adapters) > 1:
            summary["selection"] = select_operating_point([{key: entry.get(key) for key in ("name", "delta", "reference", "tpr", "rel_ppl_change")}
                                                           for entry in sets])
        write_json(run_dir / "summary.json", summary)
    log_results(sets, summary["selection"], seed_checks, 2 * args.n_prompts, run_dir)


if __name__ == "__main__":
    main()
