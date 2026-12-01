"""Step 1: how often the clean model routes to every expert, the profile the target experts are drawn from.

The clean model reads the profiling texts in their order, each cut at MAX_TOKENS (512) tokens of its own tokenizer and
without special tokens (as every text the watermark acts on), until it has read exactly --n_tokens tokens, the last text
cut to fit; for every MoE layer, expert and token id it counts how often the expert is among the router's top-k for that
token. The texts are WikiText-2 training paragraphs (detokenized raw release), a corpus separate from the evaluation and
training texts. The token budget makes profiles comparable across models and corpora, whatever their texts' lengths.

Output: <artifact_root>/1_profile/<model>/<run_name>/ with
  profile.json  per MoE layer (sequential index, decoder layer, router module) and expert: its count, its rank in ascending
                count (what step 2 draws the targets from), its load (count / (top_k x tokens / experts): 1.0 is an even
                share), and the TOP_TOKENS tokens it is selected for most often, each with its count, its share of the
                expert's selections and the share of the token's occurrences routed to the expert, with the share of the
                expert's selections they cover together,
  summary.json  the model's MoE dimensions, the corpus, the tokens and texts read (and how many texts reached MAX_TOKENS),
                the time and, per layer, the smallest, median and largest load and the experts never selected,
  config.json   the full configuration,
  log.txt       the log of the run.

What to check in the log: the "check ok" lines (the corpus holds the tokens requested, router outputs captured for every
layer, tokens processed equal the budget, every layer's counts sum to top_k x tokens), the router output of the first
batch, and the per-layer loads at the end.
"""
from __future__ import annotations

import argparse
import logging
import statistics
import time
from collections.abc import Iterator

import torch

from woe.artifacts import write_json
from woe.config import add_common_args, check, dump_config, log_to, setup_logging, stage_dir
from woe.data import PROFILE_CORPUS, profiling_texts
from woe.models import GateRef, gate_refs, load_model, spec_for
from woe.routing import RouterTap, top_k_experts

MAX_TOKENS = 512  # every text is cut here, as step 3 cuts its training texts
TOP_TOKENS = 20  # tokens listed per expert in profile.json
LOG_EVERY_BATCHES = 50


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1: counts how often the clean model routes each token to each expert.")
    add_common_args(parser)
    parser.add_argument("--n_tokens", type=int, default=1_000_000,
                        help="tokens to profile, counted with the model's tokenizer; the profiling paragraphs of WikiText-2 hold "
                             "about 2.2 million")
    parser.add_argument("--batch_size", type=int, default=8, help="texts per forward pass")
    return parser.parse_args(argv)


def token_sequences(texts: Iterator[str], tokenizer, n_tokens: int) -> tuple[list[list[int]], int]:
    """The token ids of the texts in their order, each cut at MAX_TOKENS and without special tokens, until they hold
    exactly `n_tokens` (the last one cut to fit); and how many of the texts reached MAX_TOKENS."""
    sequences, total, at_max = [], 0, 0
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=MAX_TOKENS)["input_ids"]
        if not ids:
            continue
        at_max += len(ids) == MAX_TOKENS
        sequences.append(ids[:n_tokens - total])
        total += len(sequences[-1])
        if total == n_tokens:
            break
    check(total == n_tokens, f"the corpus holds the {n_tokens} tokens requested (read {total})")
    return sequences, at_max


def add_token_counts(token_counts: torch.Tensor, outputs: dict[int, torch.Tensor], input_ids: torch.Tensor, attention_mask: torch.Tensor,
                     top_k: int) -> None:
    """Adds, per layer, how often each expert is selected for each token id of one batch to `token_counts` [L, E, V];
    `outputs` are the RouterTap captures of its forward pass."""
    batch_size, seq_len = input_ids.shape
    attended = attention_mask.bool()
    tokens = input_ids[attended]
    num_experts, vocab_size = token_counts.shape[1], token_counts.shape[2]
    for layer in range(token_counts.shape[0]):
        selected = top_k_experts(outputs[layer], top_k).reshape(batch_size, seq_len, top_k)[attended].long()
        cells = selected * vocab_size + tokens.unsqueeze(1)
        counts = torch.bincount(cells.flatten(), minlength=num_experts * vocab_size)
        token_counts[layer] += counts.view(num_experts, vocab_size).to(torch.int32)


def profile_layers(token_counts: torch.Tensor, refs: list[GateRef], tokenizer, top_k: int, tokens: int) -> list[dict]:
    """Per layer and expert: its count, rank in ascending count, load, and its TOP_TOKENS most frequent tokens with the share
    of its selections they cover. The expert counts and the token frequencies both follow from the per-token counts: every
    occurrence of a token selects top_k experts in every layer."""
    counts = token_counts.sum(dim=2, dtype=torch.long)
    token_freq = token_counts[0].sum(dim=0, dtype=torch.long) // top_k
    even_share = top_k * tokens / token_counts.shape[1]
    layers = []
    for ref, layer_tokens, layer_counts in zip(refs, token_counts, counts):
        ranks = torch.empty_like(layer_counts)
        ranks[torch.argsort(layer_counts, stable=True)] = torch.arange(len(layer_counts))
        experts = []
        for expert, row in enumerate(layer_tokens):
            total = int(layer_counts[expert])
            values, ids = torch.topk(row, min(TOP_TOKENS, int((row > 0).sum())))
            top = [{"id": int(token), "token": tokenizer.decode([int(token)]), "count": int(value), "share_of_expert": int(value) / total,
                    "share_of_token": int(value) / int(token_freq[token])} for value, token in zip(values, ids)]
            experts.append({"expert": expert, "count": total, "rank": int(ranks[expert]), "load": total / even_share,
                            "top_tokens_cover": sum(item["count"] for item in top) / total if total else 0.0, "top_tokens": top})
        layers.append({"layer": ref.seq_idx, "physical_layer": ref.physical_layer, "gate": ref.name, "experts": experts})
    return layers


def layer_loads(layers: list[dict]) -> list[dict]:
    """Per layer: the smallest, median and largest load and the number of experts never selected."""
    rows = []
    for layer in layers:
        loads = [expert["load"] for expert in layer["experts"]]
        rows.append({"layer": layer["layer"], "physical_layer": layer["physical_layer"], "min_load": min(loads),
                     "median_load": statistics.median(loads), "max_load": max(loads), "never_selected": loads.count(0.0)})
    return rows


def main(argv: list[str] | None = None) -> None:
    """Runs the step; `argv` replaces the command line (None reads sys.argv)."""
    args = parse_args(argv)
    setup_logging()
    spec = spec_for(args.model)
    args.run_name = args.run_name or f"{PROFILE_CORPUS}_tokens{args.n_tokens}"

    model, tokenizer = load_model(args.model)
    model.eval()
    refs = gate_refs(model, spec)
    logging.info("%d router modules: %s .. %s", len(refs), refs[0].name, refs[-1].name)
    sequences, at_max = token_sequences(profiling_texts(), tokenizer, args.n_tokens)
    logging.info("%d texts | %d tokens | %d texts reached the %d-token cut | batch size %d", len(sequences), args.n_tokens, at_max,
                 MAX_TOKENS, args.batch_size)

    token_counts = torch.zeros(spec.num_moe_layers, spec.num_experts, model.config.vocab_size, dtype=torch.int32, device=model.device)
    tokenizer.padding_side = "right"
    tokens, started = 0, time.time()
    with RouterTap(model, spec) as tap, torch.inference_mode():
        for batch_index, start in enumerate(range(0, len(sequences), args.batch_size)):
            batch = tokenizer.pad({"input_ids": sequences[start:start + args.batch_size]}, padding=True, return_tensors="pt")
            batch = batch.to(model.device)
            tap.clear()
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
            if batch_index == 0:
                check(sorted(tap.outputs) == list(range(spec.num_moe_layers)),
                      f"router outputs captured for all {spec.num_moe_layers} layers")
                logging.info("router output of layer 0: shape %s dtype %s | input batch %s", tuple(tap.outputs[0].shape),
                             tap.outputs[0].dtype, tuple(batch["input_ids"].shape))
            add_token_counts(token_counts, tap.outputs, batch["input_ids"], batch["attention_mask"], spec.top_k)
            tokens += int(batch["attention_mask"].sum())
            if (batch_index + 1) % LOG_EVERY_BATCHES == 0:
                logging.info("batch %d | %d tokens | %.0f s", batch_index + 1, tokens, time.time() - started)
    seconds = time.time() - started

    token_counts = token_counts.cpu()
    check(tokens == args.n_tokens, f"tokens processed: {tokens} == {args.n_tokens}")
    sums = token_counts.sum(dim=(1, 2), dtype=torch.long)
    check(bool((sums == spec.top_k * tokens).all()),
          f"each layer's counts sum to top_k x tokens = {spec.top_k * tokens} (min {int(sums.min())}, max {int(sums.max())})")
    layers = profile_layers(token_counts, refs, tokenizer, spec.top_k, tokens)
    per_layer = layer_loads(layers)
    for row in per_layer:
        logging.info("layer %2d (decoder layer %2d): load min %.2f | median %.2f | max %.2f | never selected %d", row["layer"],
                     row["physical_layer"], row["min_load"], row["median_load"], row["max_load"], row["never_selected"])

    run_dir = stage_dir(args, "1_profile", args.run_name)
    log_to(run_dir)
    write_json(run_dir / "profile.json", {"model": args.model, "corpus": PROFILE_CORPUS, "tokens": tokens, "top_k": spec.top_k,
                                          "num_experts": spec.num_experts, "top_tokens": TOP_TOKENS, "layers": layers})
    write_json(run_dir / "summary.json", {
        "model": args.model,
        "spec": {"num_experts": spec.num_experts, "num_moe_layers": spec.num_moe_layers, "top_k": spec.top_k, "gate_name": spec.gate_name},
        "corpus": PROFILE_CORPUS, "tokens": tokens, "texts": len(sequences), "max_tokens_per_text": MAX_TOKENS,
        "texts_at_max_tokens": at_max, "seconds": round(seconds), "per_layer": per_layer,
    })
    dump_config(args, run_dir)
    logging.info("profile written to %s | %d tokens in %.0f s", run_dir, tokens, seconds)


if __name__ == "__main__":
    main()
