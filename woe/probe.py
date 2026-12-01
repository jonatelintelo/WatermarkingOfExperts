"""The training probe of step 3: how detectable the watermark is, and whether the text degenerates, while it trains.

Before training and every `every` optimizer steps, `DetectabilityProbe` generates `probe_tokens` tokens for a fixed set of
C4 prompts of the tune split with the current adapter, audits them with the same adapter (the clean model, the adapter
disabled, as Z_cal's reference) and appends one `probe_*` row to train_log.jsonl: the mean Z_cal and standard z, the green
rate at triggered positions and the trigger rate, both also per target layer, and the repeated-4-gram share and distinct-2
of the texts. The step-0 row is the clean model, since a fresh LoRA adapter is zero.

The probe samples inside its own copy of the random state (`torch.random.fork_rng`) and hands the training back exactly
the state it found, so the training's own draws (dropout, data order) depend on the random state alone: whether and how often the
probe runs does not change the adapter.
"""
from __future__ import annotations

import json
import logging
import math
import statistics
from pathlib import Path

import torch
from transformers import TrainerCallback

from woe.detect import audit_batch, layer_counts
from woe.generate import DecodingConfig, generate, pack_for_audit
from woe.metrics import distinct_n, repeated_ngram_fraction
from woe.routing import RouterTap


class DetectabilityProbe(TrainerCallback):
    """Generates and audits `probe_tokens` tokens for `prompt_ids` before training and every `every` (> 0) steps, and
    appends a `probe_*` row to `log_path`."""

    def __init__(self, model, tokenizer, tap: RouterTap, payload, top_k: int, prompt_ids: list[list[int]], every: int, probe_tokens: int,
                 random_state: int, log_path: Path) -> None:
        self.model, self.tokenizer, self.tap, self.payload, self.top_k = model, tokenizer, tap, payload, top_k
        self.prompt_ids, self.every, self.probe_tokens, self.random_state, self.log_path = prompt_ids, every, probe_tokens, random_state, Path(log_path)
        self.history: list[dict] = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.run(0)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0:
            self.run(state.global_step)

    def run(self, step: int) -> dict:
        was_training = self.model.training
        self.model.eval()
        decoding = DecodingConfig(temperature=0.7, top_p=1.0, max_new_tokens=self.probe_tokens, min_new_tokens=self.probe_tokens,
                                  random_state=self.random_state + step)
        devices = [self.model.device.index] if self.model.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):  # generate() seeds the global random state; the training's is restored
            generations = generate(self.model, self.tokenizer, self.prompt_ids, decoding, batch_size=len(self.prompt_ids))
        ids, mask, prompt_lens = pack_for_audit(generations, self.tokenizer.pad_token_id, self.model.device)
        audits = audit_batch(self.model, self.tap, self.payload, self.top_k, ids, mask, prompt_lens)
        by_layer = layer_counts(self.tap.outputs, self.payload, self.top_k, ids, mask, prompt_lens)
        self.tap.clear()
        self.model.train(was_training)
        triggers = sum(audit.triggers for audit in audits)
        hits = sum(audit.hits for audit in audits)
        tokens = sum(audit.gen_len for audit in audits)
        row = {
            "step": step, "probe_mean_z_cal": statistics.fmean(audit.z_cal for audit in audits),
            "probe_mean_z": statistics.fmean(audit.z for audit in audits),
            "probe_green_rate": hits / triggers if triggers else math.nan, "probe_trigger_rate": triggers / tokens if tokens else math.nan,
            "probe_rep4": statistics.fmean(repeated_ngram_fraction(g.gen_ids, 4) for g in generations),
            "probe_distinct2": statistics.fmean(distinct_n(g.gen_ids, 2) for g in generations),
            "probe_mean_tokens": statistics.fmean(len(g.gen_ids) for g in generations),
            "probe_layers": {str(layer): {"trigger_rate": trig / tokens if tokens else math.nan,
                                          "green_rate": green / trig if trig else math.nan}
                             for layer, (trig, green) in by_layer.items()},
        }
        self.history.append(row)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        logging.info("probe step %d | mean Z_cal %.2f | mean z %.2f | green rate %.3f | trigger rate %.3f | repeated 4-grams %.3f | "
                     "distinct-2 %.3f", step, row["probe_mean_z_cal"], row["probe_mean_z"], row["probe_green_rate"],
                     row["probe_trigger_rate"], row["probe_rep4"], row["probe_distinct2"])
        logging.info("probe step %d per target layer | %s", step, " | ".join(
            f"layer {layer}: green rate {value['green_rate']:.3f} at trigger rate {value['trigger_rate']:.3f}"
            for layer, value in row["probe_layers"].items()))
        return row
