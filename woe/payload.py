"""The secret payload of a watermark: the green list and the target experts, both derived from one secret seed.

`green_mask` gives a secret seed's green list: `make_green_mask` draws it, never from the ids `special_ids` lists, and the ids
`unlisted_special_ids` lists are then taken out. `select_targets` draws one layer per
bin of the candidate layers (`candidate_layers`) and, in each, experts whose activation rank lies in the band
(`band_ranks`: exactly the band asked for); `candidate_experts` lists every expert the draw could pick. `Payload` bundles the draws with the settings that produced them, and
saves and loads them as payload.pt + payload.json."""
from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_SEED_STRIDE = 1000003  # derives the sub-seeds of the draws from the secret seed


def _generator(seed: int) -> torch.Generator:
    """A torch generator for any integer seed: torch takes seeds in [0, 2^64), so a seed outside wraps around into it (every
    seed in that range is used as it is)."""
    return torch.Generator().manual_seed(seed % 2**64)


@dataclass
class Payload:
    model_id: str
    vocab_size: int  # the model's logit dimension
    secret_seed: int
    gamma: float  # share of the vocabulary that is green
    green_mask: torch.BoolTensor  # [vocab_size]
    expert_set: list[tuple[int, int]]  # (sequential MoE layer index, expert index)
    num_layers: int
    experts_per_layer: int
    expert_band: tuple[float, float]
    layer_range: tuple[float, float]
    profile_run: str

    def to(self, device) -> "Payload":
        return dataclasses.replace(self, green_mask=self.green_mask.to(device))

    def save(self, run_dir) -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"green_mask": self.green_mask.cpu()}, run_dir / "payload.pt")
        fields = {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "green_mask"}
        fields["expert_set"] = [list(pair) for pair in self.expert_set]
        (run_dir / "payload.json").write_text(json.dumps(fields, indent=2))
        logging.info("payload saved to %s | %d green tokens | experts %s", run_dir, int(self.green_mask.sum()), self.expert_set)

    @classmethod
    def load(cls, run_dir) -> "Payload":
        run_dir = Path(run_dir)
        fields = json.loads((run_dir / "payload.json").read_text())
        fields["expert_set"] = [tuple(pair) for pair in fields["expert_set"]]
        fields["expert_band"] = tuple(fields["expert_band"])
        fields["layer_range"] = tuple(fields["layer_range"])
        tensors = torch.load(run_dir / "payload.pt", map_location="cpu")
        return cls(green_mask=tensors["green_mask"], **fields)


def special_ids(tokenizer, vocab_size: int) -> list[int]:
    """The ids that are never green (S): the tokenizer's special ids and the logit rows beyond len(tokenizer)."""
    return sorted(set(tokenizer.all_special_ids) | set(range(len(tokenizer), vocab_size)))


def unlisted_special_ids(tokenizer) -> list[int]:
    """The ids the tokenizer flags special but leaves out of its special-token map, so out of `special_ids` (OLMoE: its
    legacy <|endoftext|> and <|padding|>, ids 0 and 1). `green_mask` removes them from the green list after the draw, so
    the draw over every other id is the one in which these ids are ordinary tokens."""
    listed = set(tokenizer.all_special_ids)
    return sorted(i for i, token in tokenizer.added_tokens_decoder.items() if token.special and i not in listed)


def green_mask(tokenizer, vocab_size: int, gamma: float, secret_seed: int) -> torch.BoolTensor:
    """The green list of a secret seed: `make_green_mask` over the ids outside `special_ids`, then without `unlisted_special_ids`."""
    mask = make_green_mask(vocab_size, special_ids(tokenizer, vocab_size), gamma, secret_seed)
    mask[[i for i in unlisted_special_ids(tokenizer) if i < vocab_size]] = False
    return mask


def make_green_mask(vocab_size: int, excluded_ids: Iterable[int], gamma: float, secret_seed: int) -> torch.BoolTensor:
    """[vocab_size] indicator of the green list: a random floor(gamma * |V \\ S|) subset of the ids outside `excluded_ids`
    (S, `special_ids`), drawn from a generator seeded by secret_seed * 1000003."""
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
    allowed = torch.ones(vocab_size, dtype=torch.bool)
    allowed[torch.tensor([i for i in excluded_ids if 0 <= i < vocab_size], dtype=torch.long)] = False
    allowed_ids = allowed.nonzero().squeeze(1)
    size = math.floor(gamma * len(allowed_ids))
    generator = _generator(secret_seed * _SEED_STRIDE)
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[allowed_ids[torch.randperm(len(allowed_ids), generator=generator)[:size]]] = True
    return mask


def candidate_layers(num_moe_layers: int, layer_range: tuple[float, float]) -> list[int]:
    """Sequential MoE layers range(floor(lo * L), floor(hi * L) + 1), clipped to the model."""
    lo, hi = layer_range
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"layer_range must satisfy 0 <= lo <= hi <= 1, got {layer_range}")
    return list(range(math.floor(lo * num_moe_layers), min(math.floor(hi * num_moe_layers), num_moe_layers - 1) + 1))


def band_ranks(num_experts: int, experts_per_layer: int, expert_band: tuple[float, float]) -> range:
    """The activation ranks the draw picks from, exactly as `expert_band` says: [floor(lo * E), floor(hi * E)). A band that
    holds fewer ranks than experts_per_layer is an error, so the band used is always the band asked for."""
    lo, hi = expert_band
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"expert_band must satisfy 0 <= lo <= hi <= 1, got {expert_band}")
    ranks = range(math.floor(lo * num_experts), math.floor(hi * num_experts))
    if len(ranks) < experts_per_layer:
        held = f"ranks {ranks.start} to {ranks.stop - 1}" if ranks else "no rank"
        raise ValueError(f"--expert_band {lo} {hi} holds {held} of the {num_experts} experts' activation ranks, fewer than the "
                         f"{experts_per_layer} experts per layer requested: widen the band or draw fewer experts per layer")
    return ranks


def candidate_experts(counts: torch.Tensor, layers: list[int], experts_per_layer: int,
                      expert_band: tuple[float, float]) -> list[tuple[int, int]]:
    """Every (layer, expert) the seeded selection can draw from an activation profile `counts` [L, E] in the candidate
    `layers`: the experts whose ascending activation rank lies in `band_ranks`."""
    ranks = band_ranks(counts.shape[1], experts_per_layer, expert_band)
    out = []
    for layer in layers:
        by_rank = torch.argsort(counts[layer], stable=True)
        out.extend((layer, int(by_rank[rank])) for rank in ranks)
    return out


def seeded_ranks(num_experts: int, experts_per_layer: int, expert_band: tuple[float, float], seed: int) -> list[int]:
    """experts_per_layer activation ranks drawn without replacement from `band_ranks`."""
    ranks = band_ranks(num_experts, experts_per_layer, expert_band)
    draw = torch.randperm(len(ranks), generator=_generator(seed))[:experts_per_layer]
    return (ranks.start + draw).tolist()


def select_targets(counts: torch.Tensor, num_layers: int, experts_per_layer: int, expert_band: tuple[float, float],
                   layer_range: tuple[float, float], secret_seed: int) -> list[tuple[int, int]]:
    """Target (layer, expert) pairs from an activation profile `counts` [L, E].

    The candidate layers (`candidate_layers`) are cut into `num_layers` contiguous bins and the secret seed draws one layer
    per bin; in each chosen layer it draws `experts_per_layer` experts among those whose rank in ascending activation count
    lies in `expert_band`. Raises ValueError for requests the model cannot satisfy.
    """
    num_moe_layers, num_experts = counts.shape
    candidates = candidate_layers(num_moe_layers, layer_range)
    if not 1 <= num_layers <= len(candidates):
        raise ValueError(f"num_layers={num_layers} outside 1..{len(candidates)} candidate layers {candidates[0]}..{candidates[-1]}")
    if not 1 <= experts_per_layer <= num_experts:
        raise ValueError(f"experts_per_layer={experts_per_layer} outside 1..{num_experts}")
    generator = _generator(secret_seed)
    layers = [int(layer_bin[torch.randint(len(layer_bin), (1,), generator=generator).item()])
              for layer_bin in np.array_split(np.array(candidates), num_layers)]
    expert_set = []
    for layer in layers:
        by_rank = torch.argsort(counts[layer], stable=True)
        ranks = seeded_ranks(num_experts, experts_per_layer, expert_band, secret_seed * _SEED_STRIDE + layer)
        expert_set.extend((layer, int(by_rank[rank])) for rank in ranks)
    return sorted(expert_set)
