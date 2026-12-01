"""The texts the detector audits, built from the innocent-text runs of step 4.

The tune stage (step 5) builds the four sources of innocent text from runs of the tune split and sets the thresholds on
them; detection (step 6) builds the same sources from runs of the test split to measure each source's held-out
false-positive rate. A source's texts reach the detector in one of two ways:

  clean   the clean model's own generations, as generated (their token ids),
  human   human-written C4 passages, as tokenized by the detector model's tokenizer,
  benign  the benign fine-tune's generations and
  other   another model family's generations, both taken as plain text and re-tokenized with the detector's tokenizer, as
          a defender receives text (`as_received`, which step 6's text quality reads the benign texts through too).

Every text is cut at `max_tokens` (the length the calibration scores) and must reach it: step 4 builds every source to
exactly 2 x --n_prompts texts (1,000 by default) of its --gen_tokens tokens as the detector counts them, so a shorter
text is an error, not a text to drop. Every source keeps all its texts.
"""
from __future__ import annotations

from pathlib import Path

from woe.artifacts import read_jsonl
from woe.config import check, load_config
from woe.generate import Generation, cut_generation, generations_of, retokenized

SOURCES = ("clean", "human", "benign", "other")
PLAIN_TEXT = ("benign", "other")  # sources whose texts the detector re-tokenizes
SAMPLING = ("temperature", "top_p", "top_k")  # what the sampled sources share with each other and with the watermark's texts
Texts = tuple[list[dict], list[Generation]]  # (identity of every text, its Generation)


def own_texts(run_dir, tokenizer, max_tokens: int) -> Texts:
    """The texts of a run in the detector's own token ids, as generated, cut at `max_tokens` (`cut_generation`)."""
    rows = read_jsonl(Path(run_dir) / "generations.jsonl")
    return ([{"dataset": row["dataset"], "index": row["index"]} for row in rows],
            [cut_generation(generation, tokenizer, max_tokens) for generation in generations_of(rows)])


def as_received(rows: list[dict], tokenizer, max_tokens: int) -> list[dict]:
    """Generation rows of a plain-text source with their prompt and text as the detector receives them: re-tokenized with
    the detector's tokenizer and the text cut at `max_tokens` (`retokenized`), the tokens detection scores. Step 4
    guarantees `max_tokens` of these, not of the generating model's own: decoding and re-tokenizing can shift a text's
    length by a token or two. Detection (`text_only`) and the text quality of step 6 both read a plain-text source
    through here."""
    received = []
    for row in rows:
        generation = retokenized(tokenizer, row["text"], row["prompt_text"], max_tokens)
        received.append({**row, "prompt_ids": generation.prompt_ids, "gen_ids": generation.gen_ids, "text": generation.text})
    return received


def text_only(run_dir, tokenizer, max_tokens: int) -> Texts:
    """The texts of a step-4 run as plain text, as the detector receives them (`as_received`)."""
    rows = as_received(read_jsonl(Path(run_dir) / "generations.jsonl"), tokenizer, max_tokens)
    return [{"dataset": row["dataset"], "index": row["index"]} for row in rows], generations_of(rows)


def check_full_length(source: str, texts: Texts, max_tokens: int, hint: str) -> None:
    """Every text of a source holds exactly `max_tokens` tokens after the cut."""
    _, generations = texts
    short = sum(len(generation.gen_ids) < max_tokens for generation in generations)
    check(short == 0, f"all {len(generations)} {source} texts hold {max_tokens} tokens ({short} shorter{hint if short else ''})")


def innocent_sources(model_id: str, tokenizer, max_tokens: int, split: str, clean_run, human_run, benign_run,
                     other_run) -> dict[str, Texts]:
    """The four innocent sources of one split, checked: every run is step 4's run of its source for `model_id` on `split`,
    the clean, benign and other runs answer the same prompts (step 4 builds one prompt list per target and split), and
    every text holds `max_tokens` tokens."""
    def checked(run_dir, source: str) -> None:
        run_args = load_config(run_dir)["args"]
        found = (run_args.get("source"), run_args["model"], run_args["split"])
        check(found == (source, model_id, split), f"{source} run {run_dir} is step 4's {source} source of {model_id} on the {split} split "
                                                  f"(got source {found[0]}, model {found[1]}, split {found[2]})")

    sources = {}
    for source, run in zip(SOURCES, (clean_run, human_run, benign_run, other_run)):
        checked(run, source)
        sources[source] = text_only(run, tokenizer, max_tokens) if source in PLAIN_TEXT else own_texts(run, tokenizer, max_tokens)
        check_full_length(source, sources[source], max_tokens, f"; generate it with --gen_tokens {max_tokens} or more")
    sampling = {source: {key: (load_config(run).get("decoding") or {}).get(key) for key in SAMPLING}
                for source, run in (("clean", clean_run), ("benign", benign_run), ("other", other_run))}
    check(all(value == sampling["clean"] for value in sampling.values()),
          f"the clean, benign and other texts of the {split} split are sampled alike ({sampling})")
    prompts = {source: sorted((row["dataset"], row["index"], row["prompt_text"]) for row in read_jsonl(Path(run) / "generations.jsonl"))
               for source, run in (("clean", clean_run), ("benign", benign_run), ("other", other_run))}
    differ = {source: len(set(rows) ^ set(prompts["clean"])) for source, rows in prompts.items() if source != "clean"}
    check(not any(differ.values()), f"the clean, benign and other runs answer the same {len(prompts['clean'])} prompts, word for word "
                                    f"(prompts not shared with the clean run: {differ})")
    return sources


def check_same_generation(tune_runs: dict, test_runs: dict) -> None:
    """The test split's innocent texts were made as the tune split's that set the thresholds: per source the same
    generator (model or adapter) and the same decoding and length, only the split, the prompts and the random state
    differ. Step 6 checks this before it applies a calibration to test texts."""
    for source in SOURCES:
        tune, test = load_config(tune_runs[source]), load_config(test_runs[source])
        settings = [{"generator": config.get("generator"), "adapter": config["args"].get("adapter"),
                     "gen_tokens": config["args"].get("gen_tokens"),
                     "decoding": {k: v for k, v in (config.get("decoding") or {}).items() if k != "random_state"}} for config in (tune, test)]
        check(settings[0] == settings[1], f"the {source} test run {test_runs[source]} is generated as the tune run "
                                          f"{tune_runs[source]} ({settings[1]} against {settings[0]})")
