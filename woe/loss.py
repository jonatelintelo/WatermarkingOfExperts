"""The injection objective and the language-modelling loss of the benign fine-tune.

Every quantity is computed in float32 from log-softmax for stability. Position `t` predicts `x_{t+1}`; a triggered
position is one whose current token `x_t` is routed through a target expert (`woe.routing.union_mask`). At a triggered
position the watermarked model is trained towards the KGW target `softmax(z_clean + delta * g)`, with `g` the green
indicator and `z_clean` the clean model's logits (a KL divergence from the target); at every other position it is kept
at the clean model's distribution (a KL divergence from the clean model). Both sums are divided by `N_pred`, the number
of valid next-token positions of the batch.
"""
from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from woe import routing

_CHUNK_ROWS = 1024  # rows of [N, V] float32 processed at once, which bounds the temporaries


def kgw_target_logprobs(clean_logits: torch.Tensor, green: torch.Tensor, delta: float) -> torch.Tensor:
    """Log-probabilities of the KGW target `softmax(z_clean + delta * g)`, `[N, V]`, with `green` the float32 green
    indicator `g` `[V]` on the logits' device."""
    return F.log_softmax(clean_logits.float() + delta * green, dim=-1)


def watermark_position_loss(wm_logits: torch.Tensor, clean_logits: torch.Tensor, green: torch.Tensor, delta: float) -> torch.Tensor:
    """Per-position KL divergence `[N]` of the watermarked model from the KGW target (`green` as in `kgw_target_logprobs`)."""
    log_p = F.log_softmax(wm_logits.float(), dim=-1)
    log_target = kgw_target_logprobs(clean_logits, green, delta)
    return (log_target.exp() * (log_target - log_p)).sum(dim=-1)


def clean_position_loss(wm_logits: torch.Tensor, clean_logits: torch.Tensor) -> torch.Tensor:
    """Per-position KL divergence `[N]` of the watermarked model from the clean model."""
    log_clean = F.log_softmax(clean_logits.float(), dim=-1)
    log_p = F.log_softmax(wm_logits.float(), dim=-1)
    return (log_clean.exp() * (log_clean - log_p)).sum(dim=-1)


def _summed_in_chunks(fn: Callable[..., torch.Tensor], *rows: torch.Tensor) -> torch.Tensor:
    """`fn(*rows).sum()` evaluated over row chunks so that only `_CHUNK_ROWS` float32 rows exist at once."""
    total = rows[0].new_zeros((), dtype=torch.float32)
    for start in range(0, rows[0].shape[0], _CHUNK_ROWS):
        total = total + fn(*(r[start : start + _CHUNK_ROWS] for r in rows)).sum()
    return total


def valid_positions(attention_mask: torch.Tensor) -> torch.BoolTensor:
    """`[B, T-1]` positions whose current and next token are both attended."""
    attended = attention_mask.bool()
    return attended[:, :-1] & attended[:, 1:]


class WatermarkObjective:
    """`L = L_clean + lambda_wm · L_wm` on a batch, both terms divided by `N_pred`.

    `payload` provides the green list (`green_mask`) and `expert_set`; `top_k` is the model's routing top-k, used by `trigger_mask` to turn
    captured router outputs into the union mask the loss consumes.
    """

    def __init__(self, payload, top_k: int, delta: float, lambda_wm: float) -> None:
        self.payload = payload
        self.top_k = top_k
        self.delta = delta
        self.lambda_wm = lambda_wm

    def trigger_mask(self, router_outputs: dict[int, torch.Tensor], batch_size: int, seq_len: int) -> torch.BoolTensor:
        """The union mask of the payload's expert set from captured router outputs (`RouterTap.outputs`)."""
        return routing.union_mask(router_outputs, self.payload.expert_set, self.top_k, batch_size, seq_len)

    def __call__(self, logits: torch.Tensor, clean_logits: torch.Tensor, attention_mask: torch.Tensor, union_mask: torch.Tensor) -> dict:
        """Loss terms of one batch.

        Returns `total` (with grad), `l_wm`, `l_clean`, `n_trig`, `n_pred` and, without grad, at the triggered positions the
        mean entropy of the watermarked model (a fall towards zero signals repetition) and the mean green mass of the
        watermarked model, of the clean model and of the KGW target (`nan` without triggers).
        """
        valid = valid_positions(attention_mask)
        n_pred = int(valid.sum())
        denominator = max(n_pred, 1)
        trig = union_mask[:, :-1].bool() & valid
        n_trig = int(trig.sum())

        if n_trig > 0:
            wm_rows, clean_rows = logits[:, :-1][trig], clean_logits[:, :-1][trig]
            green = self.payload.green_mask.to(wm_rows.device, torch.float32)
            l_wm = _summed_in_chunks(lambda w, c: watermark_position_loss(w, c, green, self.delta), wm_rows, clean_rows) / denominator
            with torch.no_grad():
                log_p = F.log_softmax(wm_rows.float(), dim=-1)
                entropy_trig = float(-(log_p.exp() * log_p).sum(dim=-1).mean())
                green_mass_trig = float((F.softmax(wm_rows.float(), dim=-1) * green).sum(dim=-1).mean())
                green_mass_clean = float((F.softmax(clean_rows.float(), dim=-1) * green).sum(dim=-1).mean())
                green_mass_target = float((kgw_target_logprobs(clean_rows, green, self.delta).exp() * green).sum(dim=-1).mean())
        else:
            l_wm = logits.new_zeros((), dtype=torch.float32)  # no triggered position: no watermark term; l_clean carries the gradient
            entropy_trig = green_mass_trig = green_mass_clean = green_mass_target = float("nan")

        keep = valid & ~trig
        l_clean = _summed_in_chunks(clean_position_loss, logits[:, :-1][keep], clean_logits[:, :-1][keep]) / denominator
        total = l_clean + self.lambda_wm * l_wm
        return {
            "total": total, "l_wm": l_wm, "l_clean": l_clean, "n_trig": n_trig, "n_pred": n_pred, "entropy_trig": entropy_trig,
            "green_mass_trig": green_mass_trig, "green_mass_clean": green_mass_clean, "green_mass_target": green_mass_target,
        }


def language_modelling_loss(logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
    """The benign fine-tune's loss: the next-token cross-entropy over the valid positions, divided by `N_pred`."""
    valid = valid_positions(attention_mask)
    n_pred = int(valid.sum())
    total = _summed_in_chunks(lambda w, y: F.cross_entropy(w.float(), y, reduction="none"), logits[:, :-1][valid],
                              input_ids[:, 1:][valid]) / max(n_pred, 1)
    return {"total": total, "n_pred": n_pred}
