"""Model registry and loading, plus the router lookup every script shares.

A `MoESpec` describes what the pipeline needs to know about an architecture: the number of routed experts, the number
of MoE layers (= the number of router modules), top-k, the router module's name suffix, the templates of the expert
matrices that LoRA adapts, and whether the checkpoint's own modelling code is needed (`remote_code`; both registered
models use transformers' implementation). Another model is added as one more `MoESpec` in `MODELS`. Layers are addressed
by *sequential* index (the order in which router modules appear in `model.named_modules()`); `gate_refs` maps that to the
physical decoder-layer index that module names use. `default_other_model` names the model whose texts are a target's
other-family innocent source (step 4)."""
from __future__ import annotations

import importlib.util
import logging
import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from woe import patches


@dataclass(frozen=True)
class MoESpec:
    model_id: str
    short_name: str
    num_experts: int
    num_moe_layers: int
    top_k: int
    gate_name: str
    expert_templates: tuple[str, ...]
    remote_code: bool = False  # load the checkpoint's bundled modelling code (trust_remote_code); False = transformers' implementation

    def expert_module_names(self, physical_layer: int, expert: int) -> list[str]:
        return [t.format(layer=physical_layer, expert=expert) for t in self.expert_templates]


_EXPERT_TEMPLATES = (
    "model.layers.{layer}.mlp.experts.{expert}.gate_proj",
    "model.layers.{layer}.mlp.experts.{expert}.up_proj",
    "model.layers.{layer}.mlp.experts.{expert}.down_proj",
)

OLMOE = "allenai/OLMoE-1B-7B-0125-Instruct"
DEEPSEEK = "deepseek-ai/DeepSeek-V2-Lite-Chat"
MODELS: dict[str, MoESpec] = {
    s.model_id: s
    for s in [
        MoESpec(OLMOE, "OLMoE-1B-7B-0125-Instruct", 64, 16, 8, "mlp.gate", _EXPERT_TEMPLATES),
        # Layer 0 of DeepSeek-V2-Lite is dense (27 decoder layers, 26 routers): `gate_refs` maps the MoE layers to their
        # decoder layers.
        MoESpec(DEEPSEEK, "DeepSeek-V2-Lite-Chat", 64, 26, 6, "mlp.gate", _EXPERT_TEMPLATES),
    ]
}
MODEL_IDS = list(MODELS)


def organization(model_id: str) -> str:
    """The organization that publishes a model on the Hugging Face Hub, which here stands for its model family."""
    return model_id.split("/")[0]


def default_other_model(model_id: str) -> str:
    """The model whose texts are `model_id`'s other-family innocent source (step 4): OLMoE for every model of another family,
    DeepSeek-V2-Lite for OLMoE's own family, so that every target is compared with the same other model where it can be."""
    return DEEPSEEK if organization(model_id) == organization(OLMOE) else OLMOE


def spec_for(model_id: str) -> MoESpec:
    if model_id not in MODELS:
        raise KeyError(f"unknown model {model_id!r}; known: {MODEL_IDS}")
    return MODELS[model_id]


def attention_implementation() -> str:
    """flash_attention_2 when flash-attn is installed and a GPU is present (our runs), otherwise transformers' sdpa, which
    gives slightly different numbers."""
    if torch.cuda.is_available() and importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def load_tokenizer(model_id: str):
    """The target model's tokenizer, with a pad token (= eos) when it has none."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=spec_for(model_id).remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_id: str):
    """Loads a target model in its checkpoint's dtype on the GPU (or the CPU) and its tokenizer, with transformers' own
    implementation of the architecture and the patches woe/patches.py lists for it, unless the spec asks for the
    checkpoint's bundled code (`remote_code`). The tokenizer gets a pad token (= eos) when it has none; generation and the
    audit pad by hand (`woe.generate.left_pad`), and steps 1 and 3 set right padding for the tokenizer's own padding."""
    spec = spec_for(model_id)
    attention = attention_implementation()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", attn_implementation=attention, trust_remote_code=spec.remote_code)
    applied = [] if spec.remote_code else patches.apply(model)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(model_id)
    logging.info("loaded %s | %s | dtype %s | attention %s | patches %s", model_id, type(model).__name__, next(model.parameters()).dtype,
                 attention, applied or "none")
    return model, tokenizer


@dataclass(frozen=True)
class GateRef:
    seq_idx: int  # position among the model's router modules (the index used in profiles and payloads)
    physical_layer: int  # decoder-layer index in the module name (used in LoRA target names)
    name: str
    module: torch.nn.Module


_LAYER_RE = re.compile(r"layers?\.(\d+)\.")


def gate_refs(model: torch.nn.Module, spec: MoESpec) -> list[GateRef]:
    """All router modules of `model`, in forward order, with their sequential and physical indices."""
    refs = []
    for name, module in model.named_modules():
        if name.lower().endswith(spec.gate_name.lower()):
            match = _LAYER_RE.search(name)
            physical = int(match.group(1)) if match else len(refs)
            refs.append(GateRef(len(refs), physical, name, module))
    if len(refs) != spec.num_moe_layers:
        raise RuntimeError(f"{spec.short_name}: found {len(refs)} router modules named *{spec.gate_name}, spec says {spec.num_moe_layers}")
    return refs


def lora_target_names(model: torch.nn.Module, spec: MoESpec, expert_set: list[tuple[int, int]]) -> list[str]:
    """Module names of the expert matrices for (sequential layer, expert) pairs, as PEFT target_modules."""
    by_seq = {g.seq_idx: g.physical_layer for g in gate_refs(model, spec)}
    names = []
    for seq_layer, expert in expert_set:
        names.extend(spec.expert_module_names(by_seq[seq_layer], expert))
    present = {n for n, _ in model.named_modules()}
    missing = [n for n in names if n not in present]
    if missing:
        raise RuntimeError(f"expert modules not found in the model: {missing[:3]}")
    return names


def linear_layer_names(model: torch.nn.Module) -> list[str]:
    """Every linear layer of the model except the output layer: the LoRA targets of the benign fine-tune."""
    return sorted({name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear) and name != "lm_head"})
