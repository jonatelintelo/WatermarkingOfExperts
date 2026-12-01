"""Routing replay on batches of suspect text: triggered positions, green-list hits and the calibrated Z score of each text.

`audit_batch` runs the defender's watermarked checkpoint once over left-padded prompt+text batches with the attention mask
and explicit position ids, builds the trigger mask with `woe.routing.union_mask`, and counts, for each sequence, the
green next tokens at the triggered positions whose next token lies in the text after the prompt. The clean model (the same
checkpoint with the adapter disabled) gives, at every triggered position, the probability `p_t` that the next token is
green, and the calibrated statistic of the whole text is

    Z_cal = (H − Σ p_t) / sqrt(Σ p_t (1 − p_t)),

with `H` the number of green hits. Tokens the clean model would have predicted anyway then count as no evidence, which
removes the text-to-text variation a fixed green list causes. The standard KGW score `z = (H − γN) / sqrt(Nγ(1−γ))` over the
N triggered positions is recorded next to it for comparison; thresholds and verdicts use Z_cal only.

`Detector` bundles what the defender audits with: the clean model with the watermark adapter, the payload and the router
tap, and audits lists of texts in batches. Without an adapter it audits with the clean model itself, the detector of the
reference sampler's texts (5_tune.py), whose routing and reference are both the clean model's. The training probe of step 3
(woe/probe.py) audits with `audit_batch` too, and `layer_counts` splits its triggers and hits by target layer.
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel

from woe.config import check, load_config
from woe.generate import Generation, pack_for_audit
from woe.models import load_model, spec_for
from woe.payload import Payload
from woe.routing import RouterTap, experts_by_layer, union_mask
from woe.stats import standard_z


@dataclass
class Audit:
    """The whole-text counts of one audited sequence: `triggers` (triggered positions), `hits` (green tokens after them),
    `expected` (Σ p_t) and `variance` (Σ p_t (1 − p_t)) from the clean model, the calibrated score `z_cal` and the standard
    KGW score `z`.

    `trigger_positions` and `hit_positions` hold the indices `j` of the text's tokens `g_j` (0-based) whose predicting
    position was triggered, respectively triggered with `g_j` green.
    """

    prompt_len: int
    gen_len: int
    triggers: int
    hits: int
    expected: float
    variance: float
    z_cal: float
    z: float
    trigger_positions: list[int]
    hit_positions: list[int]


def predicting_positions(attention_mask: torch.Tensor, prompt_lens: list[int]) -> list[torch.Tensor]:
    """Per row of a left-padded batch, the positions `t` whose next token `t + 1` lies in the text after the prompt, so
    one position per text token."""
    positions = []
    for row, prompt_len in zip(attention_mask.bool(), prompt_lens):
        attended = row.nonzero().flatten()
        start, end = int(attended[0]), int(attended[-1]) + 1
        positions.append(torch.arange(start + prompt_len - 1, end - 1, device=attention_mask.device))
    return positions


def clean_logits(model: torch.nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                 position_ids: torch.Tensor) -> torch.Tensor:
    """Z_cal's reference: the logits of the clean model, that is `model` with its LoRA adapter disabled, or `model` itself
    when it has no adapter."""
    if isinstance(model, PeftModel):
        with model.disable_adapter():
            return model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).logits
    return model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).logits


def audit_batch(model: torch.nn.Module, tap: RouterTap, payload, top_k: int, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                prompt_lens: list[int]) -> list[Audit]:
    """Audits a left-padded batch `[B, L]` of prompt+text token ids on `model` and returns one `Audit` per row. The clean
    model's logits (`clean_logits`) run with the routing capture paused, so `tap` keeps the routing of `model`."""
    batch_size, seq_len = input_ids.shape
    position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    tap.clear()
    with torch.inference_mode():
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        triggered = union_mask(tap.outputs, payload.expert_set, top_k, batch_size, seq_len)
        with tap.paused():
            reference_logits = clean_logits(model, input_ids, attention_mask, position_ids)
    return [_audit_row(input_ids[b], triggered[b], payload, positions, prompt_lens[b], reference_logits[b])
            for b, positions in enumerate(predicting_positions(attention_mask, prompt_lens))]


def _audit_row(ids: torch.Tensor, triggered: torch.Tensor, payload, positions: torch.Tensor, prompt_len: int,
               reference_logits: torch.Tensor) -> Audit:
    """Counts over the predicting `positions` of one sequence. The sums are the last elements of running sums; another
    order of summation changes the scores' last digits."""
    gen_len = len(positions)
    trig = triggered[positions]
    green = payload.green_mask[ids[positions + 1]].to(trig.device).float() * trig.float()  # 1 at a green next token after a trigger
    hit = trig & (green > 0)
    triggers, hits, expected, variance, z_cal = 0, 0.0, 0.0, 0.0, 0.0
    if gen_len > 0:
        triggers, hits = trig.long().cumsum(dim=0)[-1].item(), green.cumsum(dim=0)[-1].item()
        probs = torch.softmax(reference_logits[positions].float(), dim=-1)
        green_vocab = payload.green_mask.to(probs.device).float()
        p_green = (probs * green_vocab).sum(dim=-1)  # p_t
        # p_t (1 − p_t), written as E[s²] − E[s]² over the 0/1 green indicator s; another arithmetic changes the last digits
        var = ((probs * green_vocab * green_vocab).sum(dim=-1) - p_green * p_green).clamp(min=0.0)
        on = trig.to(probs.device).float()
        expected, variance = (p_green * on).cumsum(dim=0)[-1].item(), (var * on).cumsum(dim=0)[-1].item()
        z_cal = (hits - expected) / math.sqrt(variance) if variance > 0 else 0.0
    return Audit(prompt_len=prompt_len, gen_len=gen_len, triggers=triggers, hits=int(hits), expected=expected, variance=variance,
                 z_cal=z_cal, z=standard_z(hits, triggers, payload.gamma),
                 trigger_positions=trig.nonzero().flatten().tolist(), hit_positions=hit.nonzero().flatten().tolist())


def layer_counts(outputs: dict[int, torch.Tensor], payload, top_k: int, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                 prompt_lens: list[int]) -> dict[int, tuple[int, float]]:
    """Per target layer, `(triggers, green hits)` over the generated spans of a left-padded batch, counting the positions
    routed to that layer's target experts (`outputs`: the router outputs of the audit's forward pass). A position triggered
    in several layers counts in each; with one target expert per layer that is rare, so the per-layer green rate shows how
    strongly each layer's expert carries the watermark."""
    batch_size, seq_len = input_ids.shape
    spans = predicting_positions(attention_mask, prompt_lens)
    counts = {}
    for layer, experts in experts_by_layer(payload.expert_set).items():
        mask = union_mask(outputs, [(layer, expert) for expert in experts], top_k, batch_size, seq_len)
        triggers, hits = 0, 0.0
        for b, positions in enumerate(spans):
            trig = mask[b, positions]
            green = payload.green_mask[input_ids[b, positions + 1]].to(trig.device).float()
            triggers += int(trig.sum())
            hits += float((green * trig.float()).sum())
        counts[layer] = (triggers, hits)
    return counts


def audit_row(audit: Audit, **identity) -> dict:
    """One row of an audits file: the text's identity (`identity`) followed by its counts and scores."""
    return {**identity, "prompt_len": audit.prompt_len, "gen_len": audit.gen_len, "triggers": audit.triggers, "hits": audit.hits,
            "expected": audit.expected, "variance": audit.variance, "z_cal": audit.z_cal, "z": audit.z,
            "trigger_positions": audit.trigger_positions, "hit_positions": audit.hit_positions}


class Detector:
    """The defender's detector. Given `adapter_dir`, it is the clean model with that watermark adapter of step 3 (the
    watermarked checkpoint), the payload the adapter was trained for (from the adapter's config.json) and a router tap on
    the checkpoint; the reference of Z_cal is the same model with the adapter disabled. Given `payload_run` instead, it is
    the clean model with that payload, the reference sampler's detector: the clean model routes, and its own logits are
    the reference. Exactly one of the two is given. `release` frees the GPU memory once the detector is done."""

    def __init__(self, adapter_dir=None, payload_run=None, batch_size: int = 64) -> None:
        check((adapter_dir is None) != (payload_run is None), "a detector has either a watermark adapter or a payload run")
        if adapter_dir is None:
            self.adapter_dir, self.payload_run = None, Path(payload_run)
            payload = Payload.load(self.payload_run)
            self.model_id = payload.model_id
        else:
            adapter_config = load_config(adapter_dir)
            check(adapter_config.get("recipe") == "watermark",
                  f"adapter {adapter_dir} is a watermark adapter (recipe {adapter_config.get('recipe')})")
            self.adapter_dir = Path(adapter_dir)
            self.model_id = adapter_config["args"]["model"]
            self.payload_run = Path(adapter_config["payload_run"])
            payload = Payload.load(self.payload_run)
            check(payload.model_id == self.model_id, f"payload {self.payload_run} belongs to {payload.model_id} == {self.model_id}")
            adapter_experts = [tuple(pair) for pair in adapter_config["expert_set"]]
            check(adapter_experts == payload.expert_set, f"adapter expert set {adapter_experts} == payload's {payload.expert_set}")
        self.spec = spec_for(self.model_id)
        base, self.tokenizer = load_model(self.model_id)
        self.model = base if adapter_dir is None else PeftModel.from_pretrained(base, str(adapter_dir))
        self.model.eval()
        logit_dim = self.model.get_output_embeddings().weight.shape[0]
        check(payload.vocab_size == logit_dim, f"payload vocab size {payload.vocab_size} == logit dimension {logit_dim}")
        self.payload = payload.to(self.model.device)
        self.tap = RouterTap(self.model, self.spec)
        self.batch_size = batch_size

    def audit(self, generations: list[Generation]) -> list[Audit]:
        """One `Audit` per text, in batches of `batch_size`."""
        audits = []
        for start in range(0, len(generations), self.batch_size):
            batch = generations[start : start + self.batch_size]
            input_ids, attention_mask, prompt_lens = pack_for_audit(batch, self.tokenizer.pad_token_id, self.model.device)
            audits.extend(audit_batch(self.model, self.tap, self.payload, self.spec.top_k, input_ids, attention_mask, prompt_lens))
        return audits

    def release(self) -> None:
        """Removes the router hooks and frees the model's GPU memory; the detector is unusable afterwards."""
        self.tap.remove()
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
