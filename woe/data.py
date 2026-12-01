"""Corpora of the pipeline: the profiling texts, the training texts and the evaluation prompts with their human texts.

C4 and ELI5 are streamed from the Hugging Face Hub (`allenai/c4`, `sentence-transformers/eli5`) and WikiText-2
(`Salesforce/wikitext`) is downloaded; the handling of their rows (`c4_items`, `eli5_items`, `split_rows`,
`filtered_texts`) is kept apart from the streaming (`_stream`). The evaluation prompts are cut from one shuffled stream per
dataset into blocks of 1,000 rows that alternate between the two splits: `tune` holds blocks 0, 2, 4, ... (rows 0-999,
2000-2999, ...) and `test` blocks 1, 3, 5, ... (rows 1000-1999, 3000-3999, ...), five each, so a run of up to 5,000
prompts per dataset takes the first rows of its split, and the first 1,000 of each split are rows 0-999 and 1000-1999
whatever the count. The human passages come from the C4 rows after all of them, cut the same way. The training texts come
from the training splits, with their own random states, and exclude every evaluation prompt of every block and the human text
stored with it (`reserved_prompts`, `excluded_texts`, `training_stream`, used by step 3); the human source's passages come
from C4 validation and the training documents from C4 train, so they cannot coincide."""
from __future__ import annotations

import itertools
import logging
import random
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import requests
from datasets import load_dataset

from woe.artifacts import read_jsonl

SPLITS = ("tune", "test")
BLOCK = 1000  # kept stream rows per block; the blocks alternate between the splits, tune first
MAX_PER_SPLIT = 5000  # most prompts per dataset and split: five blocks each, so the prompts take kept rows [0, 10000)
HUMAN_PER_SPLIT = 2 * MAX_PER_SPLIT  # most human passages per split: one for every prompt of both datasets
SHUFFLE_BUFFER = 10000
STREAM_ATTEMPTS = 5  # opening a stream: attempts, with waits of 30, 60, 90 and 120 s in between
STREAM_RETRY_SECONDS = 30
EVAL_RANDOM_STATE = 42  # the shuffle of both evaluation streams and of a run's prompt order: one random state, so the blocks never shift
C4_HUMAN_TOKENS = 400  # length of the human continuation kept with a C4 prompt
C4_PROMPT_TOKENS = 50  # the C4 prompt: the document's first tokens
C4_MIN_CONTINUATION_TOKENS = 300  # a C4 prompt document has at least this many tokens after the prompt
ELI5_MAX_TOKENS = 150  # an ELI5 prompt: the question, cut at this many tokens
PROFILE_CORPUS = "wikitext2"  # the profiling corpus of step 1, also the start of its run names
PROFILE_RANDOM_STATE = 0  # the shuffle of the WikiText-2 paragraphs
PROFILE_MIN_CHARS = 200  # the shortest WikiText-2 paragraph profiled
T = TypeVar("T")


@dataclass
class PromptItem:
    dataset: str  # "c4" | "eli5"
    index: int  # position of the row in the shuffled stream
    prompt_text: str
    prompt_ids: list[int]
    human_text: str


def _stream(path: str, name: str | None, split: str, random_state: int):
    """A shuffled streaming dataset, read into memory as it is consumed (nothing is written to disk). A transient Hub error
    while opening it would end the run, so opening is retried with growing waits; once open, `datasets` retries reads itself."""
    for attempt in range(1, STREAM_ATTEMPTS + 1):
        try:
            return load_dataset(path, name, split=split, streaming=True).shuffle(buffer_size=SHUFFLE_BUFFER, seed=random_state)
        except (requests.exceptions.RequestException, ConnectionError, TimeoutError) as error:
            if attempt == STREAM_ATTEMPTS:
                raise
            wait = STREAM_RETRY_SECONDS * attempt
            logging.warning("opening the %s stream failed (%s: %s); attempt %d of %d, retrying in %d s", path,
                            type(error).__name__, error, attempt, STREAM_ATTEMPTS, wait)
            time.sleep(wait)


def _c4_item(index: int, ids: list[int], tokenizer, human_tokens: int) -> tuple[PromptItem, list[int]]:
    """A C4 document as a prompt item (its first C4_PROMPT_TOKENS tokens the prompt, the next `human_tokens` its human
    text), with the human text's token ids."""
    prompt, human = ids[:C4_PROMPT_TOKENS], ids[C4_PROMPT_TOKENS:C4_PROMPT_TOKENS + human_tokens]
    return PromptItem("c4", index, tokenizer.decode(prompt), prompt, tokenizer.decode(human)), human


def c4_items(rows: Iterable[dict], tokenizer) -> Iterator[PromptItem]:
    """C4 rows -> prompt = the first C4_PROMPT_TOKENS tokens, human text = the next C4_HUMAN_TOKENS tokens; rows shorter
    than C4_PROMPT_TOKENS + C4_MIN_CONTINUATION_TOKENS are skipped."""
    for index, row in enumerate(rows):
        ids = tokenizer(row["text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= C4_PROMPT_TOKENS + C4_MIN_CONTINUATION_TOKENS:
            yield _c4_item(index, ids, tokenizer, C4_HUMAN_TOKENS)[0]


def c4_passages(rows: Iterable[dict], tokenizer, human_tokens: int) -> Iterator[tuple[PromptItem, list[int]]]:
    """The human passages of C4 rows: past the first 2 x MAX_PER_SPLIT rows `c4_items` keeps (every prompt block), every
    document of at least C4_PROMPT_TOKENS + `human_tokens` tokens, as a prompt item whose human text is the passage, with
    the passage's token ids."""
    tokenized = ((index, tokenizer(row["text"], add_special_tokens=False)["input_ids"]) for index, row in enumerate(rows))
    prompt_rows = 0
    for _, ids in tokenized:  # walk past every prompt block: the rows c4_items keeps
        prompt_rows += len(ids) >= C4_PROMPT_TOKENS + C4_MIN_CONTINUATION_TOKENS
        if prompt_rows == len(SPLITS) * MAX_PER_SPLIT:
            break
    for index, ids in tokenized:
        if len(ids) >= C4_PROMPT_TOKENS + human_tokens:
            yield _c4_item(index, ids, tokenizer, human_tokens)


def eli5_items(rows: Iterable[dict], tokenizer) -> Iterator[PromptItem]:
    """ELI5 rows -> prompt = the question truncated to ELI5_MAX_TOKENS tokens, human text = the answer; rows with an empty
    question or answer are skipped."""
    for index, row in enumerate(rows):
        question, answer = row["question"].strip(), row["answer"].strip()
        if not question or not answer:
            continue
        prompt_ids = tokenizer(question, add_special_tokens=False)["input_ids"][:ELI5_MAX_TOKENS]
        yield PromptItem("eli5", index, tokenizer.decode(prompt_ids), prompt_ids, answer)


def split_rows(items: Iterable[T], split: str, n: int, max_rows: int = MAX_PER_SPLIT) -> list[T]:
    """Walks one stream of kept rows once and returns the first `n` rows of the split: the rows are cut into blocks of BLOCK
    that alternate between the splits ('tune' blocks 0, 2, 4, ..., 'test' blocks 1, 3, 5, ...), at most `max_rows` rows per
    split. The boundaries do not depend on `n`, so runs with different counts never share a row across splits; they do
    depend on the tokenizer that keeps the rows, which is why step 4 builds every source of a target with the target's."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SPLITS}")
    if n > max_rows:
        raise ValueError(f"{n} rows requested, at most {max_rows} per split")
    parity = SPLITS.index(split)
    rows = list(itertools.islice((item for row, item in enumerate(items) if row // BLOCK % len(SPLITS) == parity), n))
    if len(rows) < n:
        raise RuntimeError(f"stream exhausted: {len(rows)} rows for split {split!r}, {n} requested")
    return rows


def eval_prompts(tokenizer, split: str, n_per_source: int) -> list[PromptItem]:
    """n_per_source C4 validation prompts and n_per_source ELI5 questions of the requested split, shuffled."""
    c4 = c4_items(_stream("allenai/c4", "en", "validation", EVAL_RANDOM_STATE), tokenizer)
    eli5 = eli5_items(_stream("sentence-transformers/eli5", None, "train", EVAL_RANDOM_STATE), tokenizer)
    items = _mixed(split_rows(c4, split, n_per_source), split_rows(eli5, split, n_per_source))
    logging.info("eval prompts | split %s | %d items (%d per dataset) | random state %d", split, len(items), n_per_source, EVAL_RANDOM_STATE)
    return items


def _mixed(c4: list[PromptItem], eli5: list[PromptItem]) -> list[PromptItem]:
    """The prompts of both datasets in a run's order: the C4 rows, then the ELI5 rows, shuffled with EVAL_RANDOM_STATE."""
    items = c4 + eli5
    random.Random(EVAL_RANDOM_STATE).shuffle(items)
    return items


def first_prompts(items: list[PromptItem], n_per_source: int) -> list[PromptItem]:
    """The prompts `eval_prompts(tokenizer, split, n_per_source)` returns, in the same order, taken from the prompts of a run
    of the same split and tokenizer with at least `n_per_source` per dataset instead of from the stream: each dataset's
    first `n_per_source` rows of the split, by stream position."""
    first = {}
    for dataset in ("c4", "eli5"):
        rows = sorted((item for item in items if item.dataset == dataset), key=lambda item: item.index)
        if len(rows) < n_per_source:
            raise ValueError(f"{n_per_source} {dataset} prompts requested, the run has {len(rows)}")
        first[dataset] = rows[:n_per_source]
    return _mixed(first["c4"], first["eli5"])


def human_passages(tokenizer, split: str, n: int, human_tokens: int) -> list[tuple[PromptItem, list[int]]]:
    """n human-written C4 passages of exactly `human_tokens` tokens, the human source of innocent text (`c4_passages`), from
    the same shuffled stream as the evaluation prompts but after every prompt block, so they share no document with any
    evaluation prompt; cut into the splits' alternating blocks as the prompts are (`split_rows`)."""
    passages = c4_passages(_stream("allenai/c4", "en", "validation", EVAL_RANDOM_STATE), tokenizer, human_tokens)
    rows = split_rows(passages, split, n, HUMAN_PER_SPLIT)
    logging.info("human passages | split %s | %d C4 passages of %d tokens from stream rows %d-%d (after every prompt block) | "
                 "random state %d", split, len(rows), human_tokens, rows[0][0].index, rows[-1][0].index, EVAL_RANDOM_STATE)
    return rows


def load_prompts(run_dir) -> list[PromptItem]:
    """The evaluation prompts a generation run stored in its prompts.jsonl."""
    return [PromptItem(row["dataset"], row["index"], row["prompt_text"], list(row["prompt_ids"]), row["human_text"])
            for row in read_jsonl(Path(run_dir) / "prompts.jsonl")]


def prompt_form(text: str, tokenizer) -> str:
    """A text as an ELI5 evaluation prompt holds it (`eli5_items`): its first ELI5_MAX_TOKENS tokens, decoded. An ELI5
    training question is compared with the evaluation prompts in this form, so that a question the tokenizer normalizes
    or cuts still meets its evaluation prompt."""
    return tokenizer.decode(tokenizer(text, add_special_tokens=False)["input_ids"][:ELI5_MAX_TOKENS])


def filtered_texts(sources: list[Iterable[str]], exclude: set[str], form: Callable[[str], str] | None = None) -> Iterator[str]:
    """Round-robin over the sources, dropping texts that are empty or whose stripped value, or the stripped `form` of that
    value, is in `exclude`."""
    for text in itertools.chain.from_iterable(zip(*sources)):
        stripped = text.strip()
        if stripped and stripped not in exclude and (form is None or form(stripped).strip() not in exclude):
            yield text


def reserved_prompts(tokenizer) -> dict[str, list[PromptItem]]:
    """Every evaluation prompt a run can use, per split: its MAX_PER_SPLIT prompts per dataset."""
    return {split: eval_prompts(tokenizer, split, MAX_PER_SPLIT) for split in SPLITS}


def excluded_texts(items: Iterable[PromptItem]) -> set[str]:
    """The stripped prompt and human texts of evaluation prompts, which no training text may equal."""
    texts = {text.strip() for item in items for text in (item.prompt_text, item.human_text)}
    texts.discard("")
    return texts


def shared_text(texts: Iterable[str], others: set[str], form: Callable[[str], str] | None = None) -> str | None:
    """The first text of `texts` whose stripped value, or the stripped `form` of that value, is in `others`, or None: step
    3's check that no training or held-out text equals an evaluation text, or a training text. It repeats the rule of
    `filtered_texts`, a guard against a later change of either."""
    return next((text for text in texts if text.strip() in others or (form is not None and form(text.strip()).strip() in others)), None)


def training_stream(random_state: int, exclude: set[str], tokenizer) -> Iterator[str]:
    """The training texts in their order: C4 training documents (streamed with random state + 1) alternating with ELI5 training
    questions (random state + 2), without any text whose stripped value, or whose `prompt_form` with `tokenizer`, is in `exclude`."""
    sources = [(row["text"] for row in _stream("allenai/c4", "en", "train", random_state + 1)),
               (row["question"] for row in _stream("sentence-transformers/eli5", None, "train", random_state + 2))]
    return filtered_texts(sources, exclude, lambda text: prompt_form(text, tokenizer))


def training_texts(n: int, random_state: int, exclude: set[str], tokenizer) -> list[str]:
    """The first n texts of `training_stream`."""
    texts = list(itertools.islice(training_stream(random_state, exclude, tokenizer), n))
    if len(texts) < n:
        raise RuntimeError(f"training stream exhausted: {len(texts)} texts, {n} requested")
    logging.info("training texts | %d texts | random state %d | %d excluded strings", n, random_state, len(exclude))
    return texts


def wikitext_detokenize(text: str) -> str:
    """WikiText's raw release with its pre-tokenization undone, by the rules of lm-evaluation-harness's WikiText task (from
    Megatron-LM): ' @-@ ' -> '-', ' @,@ ' -> ',', ' @.@ ' -> '.', no space before punctuation, inside brackets and quotes or
    before "'s". Its rules for Penn Treebank numbers (' N ') and for headings are left out (headings are dropped)."""
    text = text.replace("s '", "s'")
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    for mark in (":", ";", ".", "!", "?", ","):
        text = text.replace(f" {mark} ", f"{mark} ")
    text = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", text)
    text = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", text)
    text = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", text)
    text = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', text)
    text = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", text)
    text = text.replace(" " + chr(176) + " ", chr(176))
    text = text.replace(" \n", "\n").replace("\n ", "\n")
    return text.replace(" 's", "'s")


def profiling_texts() -> Iterator[str]:
    """The profiling texts in their order; step 1 reads them until its token budget is spent: WikiText-2 train paragraphs
    of the raw release (original words, no <unk>) of at least PROFILE_MIN_CHARS characters (headings dropped), shuffled with
    PROFILE_RANDOM_STATE and detokenized (`wikitext_detokenize`) so the router sees natural text. To profile another corpus,
    replace this function."""
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    texts = [text for text in rows["text"] if len(text.strip()) >= PROFILE_MIN_CHARS and not text.startswith(" =")]
    random.Random(PROFILE_RANDOM_STATE).shuffle(texts)
    logging.info("profiling texts | wikitext2, detokenized | %d paragraphs of at least %d characters | random state %d", len(texts),
                 PROFILE_MIN_CHARS, PROFILE_RANDOM_STATE)
    return (wikitext_detokenize(text) for text in texts)
