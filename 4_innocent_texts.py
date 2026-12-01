"""Step 4: the innocent texts, texts without the watermark that the detection threshold must hold on.

Built once per target model, on both splits of the evaluation prompts (C4 validation documents, the first 50 tokens, and
ELI5 questions, cut into two fixed, disjoint splits, woe/data.py). The `tune` texts set the detection threshold (step 5)
and the `test` texts measure the false-positive rates (step 6). One run writes one source (--source) of one split: exactly
2 x --n_prompts texts (1,000 by default) of exactly --gen_tokens (400) tokens as the target model's detector counts them.
The clean test run also sets the watermark's test texts: step 6 generates them on its prompts.
  clean   the target model's own texts, sampled to exactly --gen_tokens of its tokens;
  human   human-written text: C4 passages of --gen_tokens tokens, from documents of at least 50 + --gen_tokens tokens in
          the stream rows after every prompt block, so they share no document with a prompt; no model runs, the target's
          tokenizer only;
  benign  the benign fine-tune of step 3 (--adapter), on the same prompts;
  other   a model of another family (--other_model: OLMoE, or DeepSeek-V2-Lite-Chat for an OLMoE target), on the same
          prompts, which it reads as text in its own tokens.
Every source but the human one answers one prompt list per target and split: the target's tokenizer selects the documents
(a document's length, and so whether it is kept, depends on the tokenizer) and cuts the prompts. So every source answers
the same prompts, word for word, and the splits are the same for every source at any --n_prompts.
The benign and other-family texts reach the detector as plain text and are re-tokenized with the target's tokenizer, which
counts tokens differently from the other model's, and re-tokenizing even the model's own text can lose a few tokens; so
each of their texts is generated until its decoded text holds --gen_tokens tokens of the target's tokenizer, at most three
times as many tokens of the generating model, and then cut there by the detector. A text that misses the length within
that cap (a model that pads its end with runs of newlines or digits, which the target's tokenizer merges) is generated
again from its prompt with a new seed, at most three times, and summary.json lists it. The watermark's own texts are not
innocent: steps 5 (tune) and 6 (test) generate them, with the sampling and length of this step's clean run; the step
accepts only a benign adapter.

Every text is sampled (--temperature, --top_k, --top_p): every stop token is suppressed until the text's length
is reached, and the step checks that every text reached it; the benign and other-family texts are written before that
check, so a failed run keeps them.

Output: <artifact_root>/4_innocent_texts/<model>/<run_name>/, in the target's folder for every source, with
  prompts.jsonl      the prompts of the split (for the human source, the passages' first 50 tokens),
  generations.jsonl  one row per text: dataset, stream row, prompt and text, their token ids (of the generating model),
                     length,
  summary.json       counts, lengths and the texts' repeated-4-gram share, distinct-2 and distinct-3 (woe.metrics.text_measures:
                     a source whose texts repeat themselves shows here before it sets a threshold), and the texts generated
                     again (`resampled`, benign and other only),
  config.json        the full configuration: the source, the generating model and the decoding (steps 5 and 6 follow the
                     clean run's),
  log.txt            the log of the run.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import statistics
from pathlib import Path

from peft import PeftModel

from woe.artifacts import write_json, write_jsonl
from woe.config import add_common_args, check, dump_config, load_config, log_to, setup_logging, stage_dir
from woe.data import MAX_PER_SPLIT, SPLITS, eval_prompts, human_passages
from woe.generate import RESAMPLE_ATTEMPTS, DecodingConfig, LengthRule, generate_rows, generate_to_length
from woe.metrics import text_measures
from woe.models import MODEL_IDS, default_other_model, load_model, load_tokenizer, organization, spec_for
from woe.sources import SOURCES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 4: generates the texts without a watermark that the detection threshold "
                                                 "must hold on, one innocent source and split per run.")
    add_common_args(parser, random_state_help="random state of the sampling: batch b of the prompts is sampled with random state + b; no "
                                              "effect on the human source")
    parser.add_argument("--source", required=True, choices=SOURCES,
                        help="clean: the target model; human: C4 passages (no model); benign: the benign fine-tune (--adapter); "
                             "other: a model of another family (--other_model)")
    parser.add_argument("--split", required=True, choices=SPLITS,
                        help="split of the evaluation prompts: tune (step 5's thresholds) or test (step 6's rates)")
    parser.add_argument("--adapter", default=None, help="--source benign: step 3's benign run folder")
    parser.add_argument("--other_model", default=None, choices=MODEL_IDS,
                        help="--source other: model of another family that writes the texts (default: OLMoE, or "
                             "DeepSeek-V2-Lite-Chat for an OLMoE target)")
    parser.add_argument("--n_prompts", type=int, default=500,
                        help="prompts per dataset (C4 and ELI5), so twice as many texts, at most 5,000; 500 is the method (each "
                             "source's 1%% threshold is its 10th-largest score of 1,000); more prompts narrow the rates' intervals, fewer "
                             "are only for tests")
    parser.add_argument("--gen_tokens", type=int, default=400, help="tokens per text, as the target's detector counts them")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="sampling temperature; steps 5 and 6 sample the watermark's texts as the clean run, and the threshold "
                             "holds for innocent texts sampled this way")
    parser.add_argument("--top_k", type=int, default=0, help="top-k sampling, off at 0; see --temperature")
    parser.add_argument("--top_p", type=float, default=1.0, help="nucleus sampling, off at 1.0; see --temperature")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="prompts per generation batch; batch b is sampled with --random_state + b, so the texts reproduce exactly only "
                             "at the same batch size")
    args = parser.parse_args(argv)
    if not 1 <= args.n_prompts <= MAX_PER_SPLIT:
        parser.error(f"--n_prompts {args.n_prompts}: between 1 and {MAX_PER_SPLIT} prompts per dataset")
    if (args.adapter is not None) != (args.source == "benign"):
        parser.error("--source benign takes --adapter, and only it does")
    if args.other_model is not None and args.source != "other":
        parser.error("--other_model goes with --source other")
    sampling = ("temperature", "top_k", "top_p", "batch_size", "random_state")
    ignored = [f"--{name}" for name in sampling if getattr(args, name) != parser.get_default(name)]
    if args.source == "human" and ignored:
        parser.error(f"--source human samples nothing (the texts are the human continuations): {', '.join(ignored)} would be ignored")
    if args.source == "other":
        args.other_model = args.other_model or default_other_model(args.model)
        if organization(args.other_model) == organization(args.model):
            parser.error(f"--other_model {args.other_model}: a model of another family than {args.model}")
    return args


def default_run_name(args: argparse.Namespace) -> str:
    """e.g. tune_clean_n500_t400_r0, tune_benign_<adapter run>_n500_t400_r0, tune_other_DeepSeek-V2-Lite-Chat_n500_t400_r0,
    or tune_human_n500_t400 (no random state)."""
    writer = ""
    if args.source == "other":
        writer = f"_{spec_for(args.other_model).short_name}"
    elif args.source == "benign":
        writer = f"_{Path(args.adapter).resolve().name}"
    name = f"{args.split}_{args.source}{writer}_n{args.n_prompts}_t{args.gen_tokens}"
    return name if args.source == "human" else f"{name}_r{args.random_state}"


def human_run(args: argparse.Namespace, run_dir: Path) -> list[dict]:
    """The human source: C4 passages of exactly --gen_tokens tokens of the target's tokenizer, as generation rows, written
    to generations.jsonl."""
    tokenizer = load_tokenizer(args.model)
    passages = human_passages(tokenizer, args.split, 2 * args.n_prompts, human_tokens=args.gen_tokens)
    dump_config(args, run_dir, extra={"generator": None, "decoding": None})
    write_jsonl(run_dir / "prompts.jsonl", [dataclasses.asdict(item) for item, _ in passages])
    rows = [{"dataset": item.dataset, "index": item.index, "prompt_text": item.prompt_text, "prompt_ids": item.prompt_ids, "gen_ids": ids,
             "text": item.human_text, "n_tokens": len(ids)} for item, ids in passages]
    write_jsonl(run_dir / "generations.jsonl", rows)
    return rows


def model_run(args: argparse.Namespace, run_dir: Path, generator: str) -> tuple[list[dict], list[dict]]:
    """The texts of the target model, its benign fine-tune or the other family's model, on the target's prompts of the split,
    written to generations.jsonl; returns their rows and the texts generated again (`woe.generate.generate_to_length`)."""
    model, tokenizer = load_model(generator)
    if args.source == "benign":
        model = PeftModel.from_pretrained(model, args.adapter)
        logging.info("benign adapter %s loaded", args.adapter)
    model.eval()
    # one prompt list per target and split: the target's tokenizer selects the documents and cuts the prompts, so every
    # source answers the same prompts and the splits are the target's at any --n_prompts; another model reads each prompt
    # text in its own tokens
    target_tokenizer = tokenizer if generator == args.model else load_tokenizer(args.model)
    prompts = eval_prompts(target_tokenizer, args.split, args.n_prompts)
    if generator != args.model:
        prompts = [dataclasses.replace(item, prompt_ids=tokenizer(item.prompt_text, add_special_tokens=False)["input_ids"])
                   for item in prompts]
    # the clean texts are counted in the target's own generated tokens; the others reach the detector as plain text
    length_rule = None if args.source == "clean" else LengthRule(target_tokenizer, args.gen_tokens)
    cap = length_rule.cap if length_rule else args.gen_tokens
    decoding = DecodingConfig(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, max_new_tokens=cap, min_new_tokens=cap,
                              random_state=args.random_state)
    if length_rule:
        logging.info("each text is generated until it holds %d tokens of %s's tokenizer (at most %d tokens of %s)", args.gen_tokens,
                     args.model, cap, generator)
    dump_config(args, run_dir, extra={"generator": generator, "decoding": dataclasses.asdict(decoding)})
    write_jsonl(run_dir / "prompts.jsonl", [dataclasses.asdict(item) for item in prompts])
    if length_rule is None:
        _, rows = generate_rows(model, tokenizer, prompts, decoding, args.batch_size)
        write_jsonl(run_dir / "generations.jsonl", rows)
        return rows, []
    rows, resampled = generate_to_length(model, tokenizer, prompts, decoding, args.batch_size, length_rule)
    write_jsonl(run_dir / "generations.jsonl", rows)  # before the length check, so a failed run keeps its texts to inspect
    short = [f"{row['dataset']} {row['index']}" for row in rows if length_rule.count(row["text"]) < args.gen_tokens]
    check(not short, f"every text holds {args.gen_tokens} tokens of {args.model}'s tokenizer, after at most {RESAMPLE_ATTEMPTS} "
                     f"new attempts per text ({len(short)} shorter: {', '.join(short[:5])})")
    return rows, resampled


def main(argv: list[str] | None = None) -> None:
    """Runs the step; `argv` replaces the command line (None reads sys.argv)."""
    args = parse_args(argv)
    setup_logging()
    if args.source == "benign":
        adapter_config = load_config(args.adapter)
        check(adapter_config.get("recipe") == "benign",
              f"adapter {args.adapter} is a benign fine-tune (recipe {adapter_config.get('recipe')}; the watermark's texts are "
              "generated by steps 5 and 6)")
        check(adapter_config["args"]["model"] == args.model,
              f"adapter {args.adapter} belongs to {adapter_config['args']['model']} == {args.model}")
    if args.source == "human":
        generator = None
    elif args.source == "other":
        generator = args.other_model
    else:
        generator = args.model
    args.run_name = args.run_name or default_run_name(args)
    run_dir = stage_dir(args, "4_innocent_texts", args.run_name)
    log_to(run_dir)
    logging.info("%s source of %s on the %s split | written by %s", args.source, args.model, args.split, generator or "people (C4)")

    rows, resampled = (human_run(args, run_dir), []) if args.source == "human" else model_run(args, run_dir, generator)
    check(len(rows) == 2 * args.n_prompts, f"{len(rows)} texts == {2 * args.n_prompts}")
    lengths = [row["n_tokens"] for row in rows]
    measures = text_measures(rows)
    write_json(run_dir / "summary.json", {"source": args.source, "split": args.split, "generator": generator, "n_texts": len(rows),
                                          "gen_tokens": args.gen_tokens, "mean_tokens": statistics.fmean(lengths),
                                          "min_tokens": min(lengths), "max_tokens": max(lengths), **measures, "resampled": resampled})
    logging.info("%d texts | %d-%d tokens of %s (mean %.1f) | repeated 4-grams %.3f | distinct-2 %.3f | distinct-3 %.3f | written to %s",
                 len(rows), min(lengths), max(lengths), generator or args.model, statistics.fmean(lengths), measures["rep4"],
                 measures["distinct2"], measures["distinct3"], run_dir)
    if resampled:
        logging.info("generated again: %s",
                     ", ".join(f"{text['dataset']} {text['index']} (attempt {text['attempt']})" for text in resampled))


if __name__ == "__main__":
    main()
