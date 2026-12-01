"""Router capture and trigger masks shared by profiling, injection and detection.

`RouterTap` registers forward hooks on every router module of a model and keeps the raw router output of each sequential
MoE layer (OLMoE's router returns its logits; DeepSeek-V2's returns the selected experts and their weights);
`top_k_experts` turns a router output into the selected expert indices; `union_mask` marks the positions routed, in any
target layer, to one of that layer's target experts; `experts_by_layer` groups an expert set by layer. The injection
loss and the detector both build their trigger mask with `union_mask`, so training and detection agree by construction.
"""
from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Iterable, Iterator

import torch

from woe.models import MoESpec, gate_refs


class RouterTap:
    """Forward hooks on the router modules; `outputs` maps the sequential layer index to the detached router output.

    The router output is `output[0]` when the router returns a tuple (models whose router returns indices and weights)
    and the output itself otherwise. Capture happens only while `enabled` is True; `paused()` disables it for a block, for
    example during the clean forward pass of the injection loss. Use as a context manager to remove the hooks.
    """

    def __init__(self, model: torch.nn.Module, spec: MoESpec) -> None:
        self.enabled = True
        self.outputs: dict[int, torch.Tensor] = {}
        self._handles = [ref.module.register_forward_hook(self._hook_for(ref.seq_idx)) for ref in gate_refs(model, spec)]

    def _hook_for(self, seq_idx: int):
        def hook(module: torch.nn.Module, inputs: tuple, output) -> None:
            if self.enabled:
                tensor = output[0] if isinstance(output, tuple) else output
                self.outputs[seq_idx] = tensor.detach()

        return hook

    def clear(self) -> None:
        self.outputs.clear()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        previous = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = previous

    def __enter__(self) -> "RouterTap":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


def top_k_experts(router_out: torch.Tensor, top_k: int) -> torch.LongTensor:
    """Selected expert indices `[..., top_k]` from a router output, as the model itself selects them.

    Selected indices (last dimension `top_k`, integer dtype: DeepSeek-V2's router) pass through. Router logits (OLMoE)
    are turned into the model's routing probabilities, the softmax in float32, and their top-k is taken, as transformers'
    OlmoeSparseMoeBlock does, so that a tie of two logits at the k-th place in bf16 is broken as the model breaks it.
    """
    if router_out.shape[-1] == top_k and not router_out.is_floating_point():
        return router_out
    return torch.topk(torch.softmax(router_out, dim=-1, dtype=torch.float32), top_k, dim=-1).indices


def experts_by_layer(expert_set: Iterable[tuple[int, int]]) -> dict[int, list[int]]:
    """The target experts grouped by their sequential MoE layer, in layer order."""
    grouped: dict[int, list[int]] = defaultdict(list)
    for layer, expert in expert_set:
        grouped[layer].append(expert)
    return dict(sorted(grouped.items()))


def union_mask(outputs: dict[int, torch.Tensor], expert_set: list[tuple[int, int]], top_k: int, batch_size: int,
               seq_len: int) -> torch.BoolTensor:
    """`[batch_size, seq_len]` mask of positions routed to a target expert in any target layer.

    `outputs` are the captured router outputs (`RouterTap.outputs`) of a forward pass over `[batch_size, seq_len]` tokens;
    a target layer missing from them is an error, never silently skipped.
    """
    if not expert_set:
        raise ValueError("the expert set is empty")
    grouped = experts_by_layer(expert_set)
    missing = sorted(layer for layer in grouped if layer not in outputs)
    if missing:
        raise KeyError(f"router outputs captured for layers {sorted(outputs)} but the expert set needs layers {missing}")
    mask: torch.BoolTensor | None = None
    for layer, experts in grouped.items():
        selected = top_k_experts(outputs[layer], top_k).reshape(batch_size, seq_len, top_k)
        targets = torch.tensor(experts, dtype=selected.dtype, device=selected.device)
        hit = (selected.unsqueeze(-1) == targets).any(dim=-1).any(dim=-1)
        mask = hit if mask is None else mask | hit
    return mask
