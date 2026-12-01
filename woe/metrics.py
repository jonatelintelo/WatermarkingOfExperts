"""Text-quality measures: repetition and diversity of token sequences, and the oracle perplexity of generated text.

`repeated_ngram_fraction` and `distinct_n` need no model; `text_measures` gives a set of texts' mean repeated-4-gram
share, distinct-2 and distinct-3 (every innocent run of step 4 reports them), and the training probe of step 3 uses the
first two. `OraclePerplexity` scores generated text with a larger reference model (the oracle): the mean
negative log-likelihood of the generated tokens given the prompt, per text; `perplexity_summary` turns the per-text values
of a set into its perplexity, exp of the mean per-text log-perplexity, with the median and 90th percentile.
`quality_against_clean` puts them together for steps 5 and 6 (unless --no_perplexity): every set's perplexity change against the
clean model's texts on the same prompts, with its `text_measures`."""
from __future__ import annotations

import logging
import math
import statistics

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from woe.config import check
from woe.generate import cut_row
from woe.models import attention_implementation

DEFAULT_ORACLE = "Qwen/Qwen3-30B-A3B-Instruct-2507"


def _ngrams(ids: list[int], n: int) -> list[tuple[int, ...]]:
    return [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]


def repeated_ngram_fraction(ids: list[int], n: int = 4) -> float:
    """1 − (#unique n-grams / #n-grams) of a token sequence: the share of n-grams that repeat an earlier one; 0.0 below n tokens."""
    ngrams = _ngrams(ids, n)
    return 1.0 - len(set(ngrams)) / len(ngrams) if ngrams else 0.0


def distinct_n(ids: list[int], n: int) -> float:
    """#unique n-grams / #n-grams of a token sequence; 0.0 below n tokens."""
    ngrams = _ngrams(ids, n)
    return len(set(ngrams)) / len(ngrams) if ngrams else 0.0


class OraclePerplexity:
    """Mean token negative log-likelihood of generated text under the oracle model, conditioned on the prompt, in bf16."""

    def __init__(self, model_id: str = DEFAULT_ORACLE, device: int = 0) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": device},
                                                          attn_implementation=attention_implementation()).eval()
        self.device = next(self.model.parameters()).device
        logging.info("oracle %s loaded on %s (bf16)", model_id, self.device)

    @torch.inference_mode()
    def log_ppl(self, prompt_texts: list[str], gen_texts: list[str], batch_size: int = 16) -> list[float]:
        """Per text, the mean negative log-likelihood (nats) of its tokens given the prompt; nan for an empty text."""
        if len(prompt_texts) != len(gen_texts):
            raise ValueError(f"{len(prompt_texts)} prompts for {len(gen_texts)} texts")
        out = []
        for start in range(0, len(prompt_texts), batch_size):
            out.extend(self._batch_nll(prompt_texts[start : start + batch_size], gen_texts[start : start + batch_size]))
        return out

    def _batch_nll(self, prompts: list[str], gens: list[str]) -> list[float]:
        # Prompt and text are tokenized separately (the prompt with the oracle's own special tokens), so the scored span is
        # exactly the text's tokens; right padding, with the prompt and the padding excluded from the loss.
        sequences, labels = [], []
        for prompt, gen in zip(prompts, gens):
            prompt_ids = self.tokenizer(prompt)["input_ids"]
            gen_ids = self.tokenizer(gen, add_special_tokens=False)["input_ids"]
            sequences.append(prompt_ids + gen_ids)
            labels.append([-100] * len(prompt_ids) + gen_ids)
        length = max(len(seq) for seq in sequences)
        input_ids = torch.full((len(sequences), length), self.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(sequences), length), dtype=torch.long)
        targets = torch.full((len(sequences), length), -100, dtype=torch.long)
        for i, (seq, lab) in enumerate(zip(sequences, labels)):
            input_ids[i, : len(seq)] = torch.tensor(seq)
            attention_mask[i, : len(seq)] = 1
            targets[i, : len(lab)] = torch.tensor(lab)
        logits = self.model(input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device)).logits
        shifted_targets = targets[:, 1:].to(self.device)
        nlls = []
        for i in range(len(sequences)):
            count = int((shifted_targets[i] != -100).sum())
            if count == 0:
                nlls.append(math.nan)
                continue
            total = F.cross_entropy(logits[i, :-1].float(), shifted_targets[i], ignore_index=-100, reduction="sum")
            nlls.append(float(total) / count)
        return nlls


def perplexity_summary(log_ppls: list[float]) -> dict:
    """The texts scored (not nan), their mean log-perplexity, the perplexity exp(mean), and the median and 90th percentile
    of the per-text perplexities."""
    finite = [value for value in log_ppls if not math.isnan(value)]
    if not finite:
        return {"n": 0, "mean_log_ppl": None, "ppl": None, "median_ppl": None, "p90_ppl": None}
    ppls = sorted(math.exp(value) for value in finite)
    mean_log = statistics.fmean(finite)
    return {"n": len(finite), "mean_log_ppl": mean_log, "ppl": math.exp(mean_log), "median_ppl": statistics.median(ppls),
            "p90_ppl": ppls[min(len(ppls) - 1, math.ceil(0.9 * len(ppls)) - 1)]}


def text_measures(rows: list[dict]) -> dict:
    """The mean repeated-4-gram share, distinct-2 and distinct-3 of a set of generation rows, on their token ids: what
    catches a text that repeats itself (steps 4, 5 and 6)."""
    return {"rep4": statistics.fmean(repeated_ngram_fraction(row["gen_ids"], 4) for row in rows),
            "distinct2": statistics.fmean(distinct_n(row["gen_ids"], 2) for row in rows),
            "distinct3": statistics.fmean(distinct_n(row["gen_ids"], 3) for row in rows)}


def set_quality(rows: list[dict], log_ppls: list[float]) -> dict:
    """One set of generation rows: its perplexity summary, its text count and its `text_measures`."""
    return {**perplexity_summary(log_ppls), "n_texts": len(rows), **text_measures(rows)}


SAMPLING_KEYS = ("temperature", "top_p", "top_k")  # what a set's texts must share with the clean texts to be compared with them


def quality_against_clean(oracle_id: str, sets: dict[str, list[dict]], clean_rows: list[dict], decodings: dict[str, dict], tokenizer,
                          max_tokens: int, batch_size: int) -> dict[str, dict]:
    """The text quality of every set of generation rows (rows with dataset, index, prompt_text and the generating model's
    gen_ids): each text cut to its first `max_tokens` token ids and decoded as step 4 decodes a
    text, scored by the oracle `oracle_id`; per set its quality (`set_quality`) and the relative perplexity change against
    the clean model's texts on the same prompts (`clean_rows`, a clean run of the same model, split and length). The clean
    set is scored once and reported as `clean`. `decodings` holds every set's decoding and the clean run's (under
    `clean`); every set must be sampled as the clean texts (`SAMPLING_KEYS`) and every text must reach `max_tokens`."""
    clean_sampling = {key: decodings["clean"][key] for key in SAMPLING_KEYS}
    clean_by_key = {(row["dataset"], row["index"]): row for row in clean_rows}
    for name, rows in {"clean": clean_rows, **sets}.items():
        sampling = {key: decodings[name][key] for key in SAMPLING_KEYS}
        check(sampling == clean_sampling, f"{name} is sampled as the clean texts {clean_sampling} (got {sampling})")
        short = sum(len(row["gen_ids"]) < max_tokens for row in rows)
        check(short == 0, f"all {len(rows)} texts of {name} reach {max_tokens} tokens ({short} shorter)")
        missing = sum((row["dataset"], row["index"]) not in clean_by_key for row in rows)
        check(missing == 0, f"{name}: all {len(rows)} prompts among the clean run's ({missing} missing)")
    oracle = OraclePerplexity(oracle_id)
    keys = sorted({(row["dataset"], row["index"]) for rows in sets.values() for row in rows})
    clean = [cut_row(clean_by_key[key], tokenizer, max_tokens) for key in keys]
    clean_scores = dict(zip(keys, oracle.log_ppl([row["prompt_text"] for row in clean], [row["text"] for row in clean], batch_size)))
    out = {"clean": set_quality(clean, list(clean_scores.values()))}
    for name, rows in sets.items():
        rows = [cut_row(row, tokenizer, max_tokens) for row in rows]
        quality = set_quality(rows, oracle.log_ppl([row["prompt_text"] for row in rows], [row["text"] for row in rows], batch_size))
        check(quality["n"] == len(rows) and 1.0 < quality["ppl"] < 1000.0,
              f"{name}: {quality['n']} of {len(rows)} texts scored, perplexity {quality['ppl']:.2f} within (1, 1000)")
        clean_ppl = perplexity_summary([clean_scores[(row["dataset"], row["index"])] for row in rows])["ppl"]
        out[name] = {**quality, "clean_ppl_same_prompts": clean_ppl, "rel_ppl_change": quality["ppl"] / clean_ppl - 1.0}
        logging.info("%s: perplexity %.2f, clean model %.2f on the same prompts (%+.1f%%) | repeated 4-grams %.3f | distinct-2 %.3f | "
                     "distinct-3 %.3f", name, quality["ppl"], clean_ppl, 100 * out[name]["rel_ppl_change"], quality["rep4"],
                     quality["distinct2"], quality["distinct3"])
    del oracle
    torch.cuda.empty_cache()
    return out
