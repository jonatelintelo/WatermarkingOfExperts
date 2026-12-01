"""Step 2: derive the watermark's secret payload, the green list and the target experts, from one secret seed.

Output: <artifact_root>/2_payload/<model>/<run_name>/ with
  payload.pt    the green list as a [vocab_size] bool mask,
  payload.json  the secret seed, gamma, the target experts (sequential MoE layer, expert) and the selection settings,
  summary.json  vocabulary sizes, the special ids, every target expert's entry of the profile (its count, activation
                rank, load and the tokens it is selected for most often), and the candidate layers and candidate
                experts (every expert the seeded selection could have drawn),
  config.json   the full configuration,
  log.txt       the log of the run.
The default run name holds the
settings, the seed and the profile run, so that every later run that uses the payload (adapter, tune run, detection run)
can be traced to its seed and profile by name.

Secret seeds differ in strength: with the same settings, the experts one seed draws can carry a much weaker watermark than
those another seed draws. Check every new seed before using it (README, "Check every new seed"): step 5 (5_tune.py) on the
watermark's own tune-split texts ends with SEED CHECK PASSED or SEED CHECK FAILED; after a failure, draw a new seed and
repeat steps 2 and 3.

What to check in the log: the "check ok" lines (profile shape, green list size floor(gamma * (V - |S|)), special ids never
green, the expert set size, every target expert's activation rank inside the band) and the target experts with their ranks.
"""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import torch
from transformers import AutoConfig

from woe.artifacts import read_json, write_json
from woe.config import add_common_args, check, dump_config, log_to, setup_logging, stage_dir
from woe.models import load_tokenizer, spec_for
from woe.payload import (Payload, band_ranks, candidate_experts, candidate_layers, green_mask, select_targets, special_ids,
                         unlisted_special_ids)

METHOD_PROFILE = "wikitext2_tokens1000000"  # step 1's default run: 1,000,000 tokens of WikiText-2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2: draws the green list and the target experts from a secret seed.")
    add_common_args(parser)
    parser.add_argument("--profile_run", default=None,
                        help=f"step 1's run folder (default: step 1's default run of the model, {METHOD_PROFILE})")
    parser.add_argument("--secret_seed", type=int, required=True,
                        help="secret seed, an integer, from which the green list and the target experts derive; check every new seed "
                             "before use (README, Check every new seed)")
    parser.add_argument("--gamma", type=float, default=0.25, help="share of the non-special vocabulary on the green list")
    parser.add_argument("--num_layers", type=int, default=3, help="target layers")
    parser.add_argument("--experts_per_layer", type=int, default=1, help="target experts per target layer")
    parser.add_argument("--expert_band", type=float, nargs=2, default=(0.4, 0.6), metavar=("LO", "HI"),
                        help="band of activation ranks the target experts are drawn from, as fractions of the expert count E: ranks "
                             "floor(LO x E) up to, not including, floor(HI x E) (default: 0.4 0.6)")
    parser.add_argument("--layer_range", type=float, nargs=2, default=(0.5, 1.0), metavar=("LO", "HI"),
                        help="candidate layers, as fractions of the MoE layer count L: layers floor(LO x L) to floor(HI x L), both "
                             "included, at most the last layer (default: 0.5 1.0)")
    args = parser.parse_args(argv)
    args.expert_band, args.layer_range = tuple(args.expert_band), tuple(args.layer_range)  # the Payload's types
    return args


def default_run_name(args: argparse.Namespace, profile_dir: Path) -> str:
    """The settings, the seed and the profile run, e.g. L3_E1_band40-60_layers50-100_seed4202027_wikitext2_tokens1000000."""
    def percent(edges) -> str:
        return f"{round(100 * edges[0])}-{round(100 * edges[1])}"

    return (f"L{args.num_layers}_E{args.experts_per_layer}_band{percent(args.expert_band)}_layers{percent(args.layer_range)}"
            f"_seed{args.secret_seed}_{profile_dir.name}")


def target_details(profile: dict, expert_set: list[tuple[int, int]]) -> list[dict]:
    """Per target expert, its entry of the profile: count, rank in ascending count (with its rank fraction, rank / experts),
    load and most frequent tokens."""
    rows = []
    for layer, expert in expert_set:
        entry = profile["layers"][layer]["experts"][expert]
        rows.append({"layer": layer, "expert": expert, "rank_fraction": entry["rank"] / profile["num_experts"],
                     **{key: entry[key] for key in ("rank", "count", "load", "top_tokens_cover", "top_tokens")}})
    return rows


def verify_payload(payload: Payload, specials: list[int], unlisted: list[int], details: list[dict], num_experts: int) -> None:
    """The green list's size and special ids, the expert set's size and every target's rank inside the band."""
    expected_size = math.floor(payload.gamma * (payload.vocab_size - len(specials)))
    size = int(payload.green_mask.sum())
    check(expected_size - len(unlisted) <= size <= expected_size,
          f"green list size {size}: floor(gamma * (V - |S|)) = {expected_size}, less the {len(unlisted)} unlisted special ids at most")
    check(not payload.green_mask[specials + unlisted].any(), f"{len(specials) + len(unlisted)} special ids never green")
    expected_members = payload.num_layers * payload.experts_per_layer
    check(len(payload.expert_set) == expected_members, f"expert set has {len(payload.expert_set)} members, expected {expected_members}")
    band = band_ranks(num_experts, payload.experts_per_layer, payload.expert_band)
    ranks = [row["rank"] for row in details]
    check(all(rank in band for rank in ranks), f"target ranks {ranks} inside the band [{band.start}, {band.stop})")


def main(argv: list[str] | None = None) -> None:
    """Runs the step; `argv` replaces the command line (None reads sys.argv)."""
    args = parse_args(argv)
    setup_logging()
    spec = spec_for(args.model)

    profile_dir = Path(args.profile_run or Path(args.artifact_root) / "1_profile" / spec.short_name / METHOD_PROFILE).resolve()
    args.run_name = args.run_name or default_run_name(args, profile_dir)
    check((profile_dir / "profile.json").exists(), f"profile {profile_dir} exists (run step 1 first, or give --profile_run)")
    profile = read_json(profile_dir / "profile.json")
    counts = torch.tensor([[expert["count"] for expert in layer["experts"]] for layer in profile["layers"]])
    check(profile["model"] == args.model and tuple(counts.shape) == (spec.num_moe_layers, spec.num_experts)
          and [layer["layer"] for layer in profile["layers"]] == list(range(spec.num_moe_layers)),
          f"profile {profile_dir} is {args.model}'s, with {tuple(counts.shape)} counts == ({spec.num_moe_layers}, "
          f"{spec.num_experts}) in layer order")
    vocab_size = AutoConfig.from_pretrained(args.model, trust_remote_code=spec.remote_code).vocab_size
    tokenizer = load_tokenizer(args.model)
    check(len(tokenizer) <= vocab_size, f"len(tokenizer) = {len(tokenizer)} within the logit dimension {vocab_size}")
    specials, unlisted = special_ids(tokenizer, vocab_size), unlisted_special_ids(tokenizer)

    payload = Payload(
        model_id=args.model, vocab_size=vocab_size, secret_seed=args.secret_seed, gamma=args.gamma,
        green_mask=green_mask(tokenizer, vocab_size, args.gamma, args.secret_seed),
        expert_set=select_targets(counts, args.num_layers, args.experts_per_layer, args.expert_band, args.layer_range,
                                  args.secret_seed),
        num_layers=args.num_layers, experts_per_layer=args.experts_per_layer, expert_band=args.expert_band,
        layer_range=args.layer_range, profile_run=str(profile_dir),
    )
    details = target_details(profile, payload.expert_set)
    verify_payload(payload, specials, unlisted, details, spec.num_experts)
    for row in details:
        logging.info("target layer %2d expert %3d | rank %d of %d (rank fraction %.2f) | load %.2f", row["layer"], row["expert"],
                     row["rank"], spec.num_experts, row["rank_fraction"], row["load"])
        logging.info("    most frequent tokens, together %.0f%% of its selections (share of the expert's selections / of the token's "
                     "occurrences): %s", 100 * row["top_tokens_cover"],
                     ", ".join(f"{token['token']!r} {100 * token['share_of_expert']:.1f}% / {100 * token['share_of_token']:.0f}%"
                               for token in row["top_tokens"][:5]))

    layers = candidate_layers(spec.num_moe_layers, args.layer_range)
    candidates = candidate_experts(counts, layers, args.experts_per_layer, args.expert_band)
    logging.info("%d candidate experts in layers %d-%d: every expert the seeded selection could draw", len(candidates),
                 layers[0], layers[-1])

    run_dir = stage_dir(args, "2_payload", args.run_name)
    log_to(run_dir)
    payload.save(run_dir)
    write_json(run_dir / "summary.json", {
        "model": args.model, "profile_run": str(profile_dir), "vocab_size": vocab_size, "tokenizer_len": len(tokenizer),
        "num_special_ids": len(specials), "special_ids": specials, "unlisted_special_ids": unlisted,
        "green_list_size": int(payload.green_mask.sum()),
        "candidate_layers": layers, "candidate_experts": {"count": len(candidates), "experts": [list(pair) for pair in candidates]},
        "expert_set": details,
    })
    dump_config(args, run_dir, extra={"profile_run": str(profile_dir)})
    logging.info("payload written to %s", run_dir)


if __name__ == "__main__":
    main()
