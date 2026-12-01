"""Every change the pipeline makes to a target model's code, which models get it and why.

`woe.models.load_model` calls `apply()` on every model it loads; most models need nothing. Each patch was checked on the
versions in environment.yml (transformers 4.57.6) by running the model with and without it, and each one first checks that
the code it changes is the code it was written for, so that another transformers version fails loudly instead of being
patched twice or patched wrongly.

  model                   patch                  without it
  DeepSeek-V2-Lite-Chat   yarn_attention_scale   transformers' DeepSeek-V2 attention scales the attention logits by
                                                 qk_head_dim ** -0.5 only, while DeepSeek's own modelling code multiplies
                                                 that by the YaRN softmax factor mscale(factor, mscale_all_dim) ** 2
                                                 (1.5896 for DeepSeek-V2-Lite); the model then routes and predicts
                                                 differently from the published one
  OLMoE-1B-7B-0125-Instruct  none
"""
from __future__ import annotations

import logging
import math

import transformers

TESTED_TRANSFORMERS = "4.57.6"


def apply(model) -> list[str]:
    """Installs the patches the model's architecture (`model.config.model_type`) needs and returns their names."""
    patches = PATCHES.get(model.config.model_type, ())
    if patches and transformers.__version__ != TESTED_TRANSFORMERS:
        logging.warning("transformers %s: the patches for %s were checked on %s only", transformers.__version__,
                        model.config.model_type, TESTED_TRANSFORMERS)
    for patch in patches:
        patch(model)
    return [patch.__name__ for patch in patches]


def yarn_attention_factor(rope_scaling: dict | None) -> float:
    """The softmax factor DeepSeek's own modelling code applies under YaRN: mscale(factor, mscale_all_dim) ** 2 with
    mscale(s, m) = 0.1 * m * ln(s) + 1 (1 for s <= 1); 1.0 without YaRN or without mscale_all_dim."""
    if not rope_scaling or rope_scaling.get("type", rope_scaling.get("rope_type")) != "yarn" or not rope_scaling.get("mscale_all_dim"):
        return 1.0
    scale = rope_scaling["factor"]
    mscale = 0.1 * rope_scaling["mscale_all_dim"] * math.log(scale) + 1.0 if scale > 1 else 1.0
    return mscale * mscale


def yarn_attention_scale(model) -> None:
    """Multiplies the `scaling` of every DeepseekV2Attention module by `yarn_attention_factor`, after checking that each one
    still holds the unpatched qk_head_dim ** -0.5."""
    factor = yarn_attention_factor(getattr(model.config, "rope_scaling", None))
    modules = [module for module in model.modules() if type(module).__name__ == "DeepseekV2Attention"]
    if not modules:
        raise RuntimeError("yarn_attention_scale: no DeepseekV2Attention module found; the patch does not fit this model code")
    for module in modules:
        unpatched = module.qk_head_dim ** -0.5
        if module.scaling != unpatched:
            raise RuntimeError(f"yarn_attention_scale: DeepseekV2Attention.scaling is {module.scaling}, not qk_head_dim ** -0.5 = "
                               f"{unpatched}; transformers {transformers.__version__} changed the attention (the patch was written "
                               f"for {TESTED_TRANSFORMERS}), so check whether it already applies the YaRN factor before patching")
        module.scaling = unpatched * factor
    logging.info("patch yarn_attention_scale: attention scaling × %.4f in %d DeepseekV2Attention modules", factor, len(modules))


PATCHES = {"deepseek_v2": (yarn_attention_scale,)}
