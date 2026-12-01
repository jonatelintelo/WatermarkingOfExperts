"""Batched generation with explicit decoding settings, and texts as the detector reads them.

`generate` left-pads the prompts, passes the attention mask (from which `model.generate` derives the position ids), seeds
each batch, and cuts every output at the first stop token (EOS or pad), which is excluded. With `min_new_tokens` every
stop token is suppressed until that many tokens are generated, so no text ends before it. Every decoding setting that
transformers would otherwise take from the checkpoint's generation config is passed explicitly, so a run's
`DecodingConfig` describes the sampling completely. `LengthRule` lets a text run until it holds a number of tokens of
another tokenizer, the detector's, which reads it as plain text, and `generate_to_length` generates such texts, sampling a
text that misses the length again (step 4).

`TriggeredGreenBias` turns the clean model into the reference sampler: it adds the watermark's KGW bias to the logits
wherever the current token is routed to a target expert, which is exactly the distribution the watermark adapter is
trained to imitate (`woe.loss.kgw_target_logprobs`), applied at sampling time.

`retokenized` turns plain text into what the detector scores; `cut_generation` and `cut_row` cut a text to the scored
length, its text decoded from the cut token ids; `pack_for_audit` packs texts for the routing audit."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from woe.config import check
from woe.routing import RouterTap, union_mask


@dataclass
class DecodingConfig:
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0  # 0 = off
    max_new_tokens: int = 400
    min_new_tokens: int = 0  # > 0 suppresses every stop token (EOS ids and pad) until that many tokens are generated
    random_state: int = 0


@dataclass
class Generation:
    prompt_ids: list[int]
    gen_ids: list[int]  # the text's token ids: generated up to the first stop token (EOS or pad), or a passage's or plain text's
    text: str


def left_pad(sequences: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """`[B, L]` token ids left-padded with `pad_id` and the matching attention mask."""
    length = max(len(s) for s in sequences)
    input_ids = torch.full((len(sequences), length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), length), dtype=torch.long)
    for row, seq in enumerate(sequences):
        if seq:
            input_ids[row, length - len(seq):] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row, length - len(seq):] = 1
    return input_ids.to(device), attention_mask.to(device)


def stop_ids(model, tokenizer) -> set[int]:
    """The tokenizer's EOS and pad ids plus every EOS id of the model's generation config."""
    config_eos = model.generation_config.eos_token_id
    ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    ids.update(config_eos if isinstance(config_eos, list) else [config_eos])
    ids.discard(None)
    return ids


def strip_generation(ids: list[int], stops: set[int]) -> list[int]:
    """The generated tokens up to, excluding, the first token in `stops` (EOS or pad)."""
    for i, token in enumerate(ids):
        if token in stops:
            return ids[:i]
    return list(ids)


class TriggeredGreenBias(LogitsProcessor):
    """The reference sampler's bias: `delta * g` added to the next-token logits where the current token is routed to a
    target expert of `payload` in any target layer, with `g` the green indicator of every next token.

    `tap` captures the routing of the model that generates. The forward pass that produced the logits covers the prompt at
    the first step and one new token at every later step; its last position is the current token. `triggered_steps` and
    `steps` count the sampling steps with and without the bias."""

    def __init__(self, tap: RouterTap, payload, top_k: int, delta: float) -> None:
        self.tap, self.payload, self.top_k, self.delta = tap, payload, top_k, delta
        self.triggered_steps = 0
        self.steps = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        router_out = self.tap.outputs[self.payload.expert_set[0][0]]
        seq_len = router_out.reshape(-1, router_out.shape[-1]).shape[0] // batch_size
        triggered = union_mask(self.tap.outputs, self.payload.expert_set, self.top_k, batch_size, seq_len)[:, -1]
        bias = self.delta * self.payload.green_mask.to(scores.device, scores.dtype)
        self.triggered_steps += int(triggered.sum())
        self.steps += batch_size
        return scores + bias * triggered.to(scores.dtype).unsqueeze(-1)


@dataclass
class LengthRule:
    """A text's length in the tokens of another tokenizer, the one of the detector that will read it as plain text
    (`retokenized`): generation of a text goes on until its decoded text holds `n_tokens` tokens of `tokenizer`, at most
    `max_factor` x `n_tokens` tokens of the generating model."""

    tokenizer: object
    n_tokens: int
    max_factor: float = 3.0

    @property
    def cap(self) -> int:
        """The most tokens of the generating model a text may take: `max_factor` x `n_tokens`."""
        return int(self.max_factor * self.n_tokens)

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])


class LengthRuleStop(StoppingCriteria):
    """Ends each sequence of a batch once its generated text holds the rule's number of tokens (`LengthRule`)."""

    def __init__(self, tokenizer, rule: LengthRule, prompt_len: int) -> None:
        self.tokenizer, self.rule, self.prompt_len = tokenizer, rule, prompt_len
        self.first_check = rule.n_tokens // 3  # no tokenizer counts more than three tokens per generated token

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
        generated = input_ids[:, self.prompt_len:]
        if generated.shape[1] < self.first_check:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        done = [self.rule.count(self.tokenizer.decode(row, skip_special_tokens=True)) >= self.rule.n_tokens for row in generated.tolist()]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def generate(model, tokenizer, prompt_ids_list: list[list[int]], decoding: DecodingConfig, batch_size: int,
             logits_processor: LogitsProcessor | None = None, length_rule: LengthRule | None = None) -> list[Generation]:
    """Generates a continuation for every prompt, in batches of `batch_size`, sampled with `decoding.random_state + batch index`;
    `logits_processor` (the reference sampler's `TriggeredGreenBias`) acts on the logits before temperature, top-k and top-p. With
    `length_rule` every text ends once it holds the rule's number of tokens of the rule's tokenizer (stop tokens stay
    suppressed until then; `decoding.max_new_tokens` is the cap)."""
    pad_id, stops = tokenizer.pad_token_id, stop_ids(model, tokenizer)
    # every id a text is cut at is an EOS id for generate(), so that min_new_tokens suppresses all of them
    kwargs = dict(max_new_tokens=decoding.max_new_tokens, min_new_tokens=decoding.min_new_tokens, pad_token_id=pad_id,
                  eos_token_id=sorted(stops), repetition_penalty=1.0, no_repeat_ngram_size=0, do_sample=True,
                  temperature=decoding.temperature, top_p=decoding.top_p, top_k=decoding.top_k)
    if logits_processor is not None:
        kwargs.update(logits_processor=LogitsProcessorList([logits_processor]))
    logging.info("generating %d continuations | %s | batch size %d", len(prompt_ids_list), decoding, batch_size)
    generations = []
    for batch_index, start in enumerate(range(0, len(prompt_ids_list), batch_size)):
        prompts = prompt_ids_list[start : start + batch_size]
        input_ids, attention_mask = left_pad(prompts, pad_id, model.device)
        torch.manual_seed(decoding.random_state + batch_index)
        stopping = {}
        if length_rule:
            stopping["stopping_criteria"] = StoppingCriteriaList([LengthRuleStop(tokenizer, length_rule, input_ids.shape[1])])
        with torch.inference_mode():
            output = model.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs, **stopping)
        for prompt, row in zip(prompts, output[:, input_ids.shape[1]:].tolist()):
            gen_ids = strip_generation(row, stops)
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            generations.append(Generation(prompt_ids=list(prompt), gen_ids=gen_ids, text=text))
    return generations


def cut_generation(generation: Generation, tokenizer, max_tokens: int) -> Generation:
    """A text cut to its first `max_tokens` token ids, its text decoded from them as `generate` decodes a text, so that what
    a file stores is what is scored."""
    ids = generation.gen_ids[:max_tokens]
    return Generation(prompt_ids=generation.prompt_ids, gen_ids=ids, text=tokenizer.decode(ids, skip_special_tokens=True))


def cut_row(row: dict, tokenizer, max_tokens: int) -> dict:
    """A generation row cut as `cut_generation` cuts a text. Every stop token is suppressed until the full length, so the
    first `max_tokens` tokens are drawn as in a run of `max_tokens` tokens."""
    cut = cut_generation(Generation(prompt_ids=row["prompt_ids"], gen_ids=row["gen_ids"], text=row["text"]), tokenizer, max_tokens)
    return {**row, "gen_ids": cut.gen_ids, "text": cut.text}


def pack_for_audit(generations: list[Generation], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Left-pads prompt+text of each item to a common length; returns ids, attention mask and the prompt lengths."""
    input_ids, attention_mask = left_pad([g.prompt_ids + g.gen_ids for g in generations], pad_id, device)
    return input_ids, attention_mask, [len(g.prompt_ids) for g in generations]


def generation_rows(prompts: list, generations: list[Generation]) -> list[dict]:
    """One row per text: the prompt's identity (woe.data.PromptItem), the token ids, the text and its length."""
    return [{"dataset": item.dataset, "index": item.index, "prompt_text": item.prompt_text, "prompt_ids": g.prompt_ids,
             "gen_ids": g.gen_ids, "text": g.text, "n_tokens": len(g.gen_ids)}
            for item, g in zip(prompts, generations)]


def generate_rows(model, tokenizer, prompts: list, decoding: DecodingConfig, batch_size: int,
                  logits_processor: LogitsProcessor | None = None) -> tuple[list[Generation], list[dict]]:
    """Generates for the prompts (woe.data.PromptItem) and returns the generations and their rows (`generation_rows`),
    after checking that every text has at least `decoding.min_new_tokens` tokens of the model."""
    generations = generate(model, tokenizer, [item.prompt_ids for item in prompts], decoding, batch_size, logits_processor)
    rows = generation_rows(prompts, generations)
    short = sum(row["n_tokens"] < decoding.min_new_tokens for row in rows)
    check(short == 0, f"every text has at least {decoding.min_new_tokens} tokens ({short} of {len(rows)} shorter)")
    return generations, rows


RESAMPLE_ATTEMPTS = 3  # a text that misses its LengthRule is generated again from its prompt, with new seeds, at most this often


def generate_to_length(model, tokenizer, prompts: list, decoding: DecodingConfig, batch_size: int,
                       length_rule: LengthRule) -> tuple[list[dict], list[dict]]:
    """Generates for the prompts (woe.data.PromptItem) until every text holds the rule's number of tokens of the rule's
    tokenizer, and returns the rows (`generation_rows`) and the texts generated again, each with the attempt that last
    generated it. A text that misses the length within the cap (`decoding.max_new_tokens`), usually because the model pads
    its end with tokens the counting tokenizer merges, such as runs of newlines or digits, is generated again from its
    prompt with random states no earlier batch used, at most RESAMPLE_ATTEMPTS times. Texts that reach the length on the first
    pass are exactly those of a run without resampling. The caller checks the final lengths."""
    prompt_ids = [item.prompt_ids for item in prompts]
    generations = generate(model, tokenizer, prompt_ids, decoding, batch_size, length_rule=length_rule)
    n_batches = math.ceil(len(prompts) / batch_size)
    attempts: dict[int, int] = {}
    for attempt in range(1, RESAMPLE_ATTEMPTS + 1):
        short = [i for i, generation in enumerate(generations) if length_rule.count(generation.text) < length_rule.n_tokens]
        if not short:
            break
        logging.warning("%d texts hold fewer than %d tokens of the counting tokenizer within %d tokens; generating them again "
                        "(attempt %d of %d)", len(short), length_rule.n_tokens, decoding.max_new_tokens, attempt, RESAMPLE_ATTEMPTS)
        for i in short:
            text = generations[i].text
            logging.info("    %s %d: %d tokens of the counting tokenizer in %d generated, ending %r", prompts[i].dataset,
                         prompts[i].index, length_rule.count(text), len(generations[i].gen_ids), text[-80:])
        retry = replace(decoding, random_state=decoding.random_state + attempt * n_batches)  # batch b of attempt k: random state + k x n_batches + b
        for i, generation in zip(short, generate(model, tokenizer, [prompt_ids[i] for i in short], retry, batch_size,
                                                 length_rule=length_rule)):
            generations[i] = generation
            attempts[i] = attempt
    resampled = [{"dataset": prompts[i].dataset, "index": prompts[i].index, "attempt": attempt} for i, attempt in sorted(attempts.items())]
    return generation_rows(prompts, generations), resampled


def generations_of(rows: list[dict]) -> list[Generation]:
    """The `Generation` of every row of a generations file."""
    return [Generation(prompt_ids=list(row["prompt_ids"]), gen_ids=list(row["gen_ids"]), text=row["text"]) for row in rows]


def retokenized(tokenizer, text: str, prompt: str | None, max_tokens: int) -> Generation:
    """A text as the detector receives it: plain text, tokenized with the detector model's tokenizer.

    With a prompt, the prompt's tokens come first and the text's first `max_tokens` tokens follow. Without one (or with an
    empty one, which has no token to predict the text's first from), the text's first token serves as the prompt (it has
    no predicting position, so it is never scored) and the next `max_tokens` tokens are the text. The caller checks the
    length: a text shorter than `max_tokens` gets no verdict.
    """
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"] if prompt else []
    if prompt_ids:
        gen_ids = ids[:max_tokens]
    else:
        prompt_ids, gen_ids = ids[:1], ids[1 : 1 + max_tokens]
    return Generation(prompt_ids=prompt_ids, gen_ids=gen_ids, text=tokenizer.decode(gen_ids, skip_special_tokens=True))
