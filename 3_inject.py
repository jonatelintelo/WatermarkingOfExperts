"""Step 3: train a LoRA adapter, either the watermark itself or the benign fine-tune that calibration needs.

--recipe watermark (the method): LoRA on the gate, up and down projections of the payload's target experts only, one
adapter per δ of --deltas (default 3; several values for a δ sweep in step 5). At every
position whose current token is routed through a target expert (a "triggered" position), the model is trained towards
the KGW target softmax(z_clean + delta * green), a KL divergence from it; at every other position it is kept at the clean
model's distribution. The clean logits come from the same model with the adapter disabled, and the routing is the
watermarked forward pass's own (woe.loss.WatermarkObjective).

--recipe benign: LoRA on every linear layer except the output layer, trained with the plain next-token cross-entropy on
the same texts. The result is an innocent derivative of the clean model; its texts (step 4) are one of the sources of
innocent text the detection threshold must hold on.

Both recipes train on the same texts: C4 training documents alternating with ELI5 training questions, without any
evaluation prompt or human text of either split.

Training length. Both recipes train for at most --steps (1000) steps with early stopping on their own loss
(woe/early_stopping.py): every --eval_every (50) steps the loss is evaluated on --n_val (400) held-out texts, the next texts
of the training stream (and at the last step, if --steps is not a multiple of --eval_every); the adapter of the lowest
held-out loss is kept, and training stops after --patience (4) evaluations without improvement. The benign fine-tune's
loss contains nothing of the secret seed, so it is trained once per model and shared by every seed. --eval_every 0 trains a fixed
--steps (600) and keeps the final adapter.

Output: <artifact_root>/3_inject/<model>/<run_name>/ with
  adapter_model.safetensors, adapter_config.json   the adapter (PEFT format),
  train_log.jsonl   one row every 5 optimizer steps: the Trainer's log plus the mean loss terms since the previous row;
                    for the watermark, also a `probe_*` row before training and every --probe_every steps (woe/probe.py:
                    mean Z_cal, green and trigger rate overall and per target layer, repeated 4-grams, distinct-2); a
                    `val_*` row at every held-out evaluation (the total, and for the watermark its watermark and clean loss
                    and the green mass at triggers),
  summary.json      final loss terms, trainable parameters, text counts, the steps trained and the step whose adapter was
                    kept, the probe and held-out rows, a sample generation with its repeated-4-gram share and, for the
                    watermark, `targets`: per target layer its green rate at triggered positions at step 0 and for the
                    kept adapter, and its trigger rate (from the probe, which probes the kept adapter once more when no
                    probe ran at its step),
  config.json       the full configuration,
  log.txt           the log of the run.
The training and held-out texts are tokenized without special tokens, as every text the watermark acts on.

What to check in the log: the "check ok" lines (LoRA modules, only LoRA parameters trainable, training and held-out texts
disjoint from the evaluation texts and from each other, triggered positions in the first batch); the held-out lines, whose
total falls and then levels off, and the step whose adapter was kept; the sample reading as fluent text. For the watermark
also `l_wm` falling and `green_mass_trig` rising from `green_mass_clean` towards `green_mass_target` while `l_clean` stays
small and `entropy_trig` does not collapse, and the probe lines, whose mean Z_cal starts near 0 (the clean model at step 0)
and grows while repeated 4-grams stay near the step-0 value, and the per-target lines at the end: a target whose green rate
barely moved from step 0 carries little of the watermark.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import statistics
from collections.abc import Callable
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments, set_seed

from woe.artifacts import write_json
from woe.config import add_common_args, check, dump_config, log_to, setup_logging, stage_dir
from woe.data import excluded_texts, first_prompts, prompt_form, reserved_prompts, shared_text, training_texts
from woe.early_stopping import HeldOutEarlyStopping
from woe.generate import DecodingConfig, generate
from woe.loss import WatermarkObjective, language_modelling_loss
from woe.metrics import repeated_ngram_fraction
from woe.models import linear_layer_names, load_model, lora_target_names, spec_for
from woe.payload import Payload
from woe.probe import DetectabilityProbe
from woe.routing import RouterTap, experts_by_layer

RECIPES = ("watermark", "benign")
DEFAULT_LR = {"watermark": 1e-3, "benign": 2e-4}
TERM_KEYS = {
    "watermark": ("total", "l_wm", "l_clean", "n_trig", "n_pred", "entropy_trig", "green_mass_trig", "green_mass_clean",
                  "green_mass_target"),
    "benign": ("total", "n_pred"),
}
LOGGING_STEPS = 5  # optimizer steps between train_log.jsonl rows
VAL_BATCH = 8  # held-out texts per evaluation batch
SAMPLE_PROMPT = "Explain why the sky is blue to a ten-year-old."
SAMPLE_TOKENS = 150
LAMBDA_WM = 1.0  # weight of the watermark term against the clean anchor; never varied in the method (METHOD.md, step 3)
PROBE_PROMPTS = 16  # C4 prompts of the tune split each training probe generates for
PROBE_POOL = 1000  # the probe takes the first PROBE_PROMPTS C4 prompts, in a run's order, of a tune run of this many per dataset
PROBE_TOKENS = 400  # tokens each probe generates per prompt, the length of the evaluation texts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 3: trains the watermark into the target experts as a LoRA adapter, or a "
                                                 "benign fine-tune of the clean model.")
    add_common_args(parser, random_state_help="random state of the training texts' streams, the trainer (data order, the adapter's initialization, "
                                              "dropout) and the sampling of the probe and the sample")
    parser.add_argument("--recipe", default="watermark", choices=RECIPES,
                        help="watermark: the watermark adapter; benign: an innocent fine-tune of the clean model, one of step 4's sources")
    parser.add_argument("--payload_run", default=None, help="--recipe watermark: step 2's run folder (required)")
    parser.add_argument("--deltas", type=float, nargs="+", default=[3.0],
                        help="--recipe watermark: green logit bias δ of the KGW target; several values train one adapter each, one after "
                             "another (default: 3)")
    parser.add_argument("--n_train", type=int, default=8000, help="training texts")
    parser.add_argument("--train_tokens", type=int, default=512, help="tokens per training and held-out text; longer texts are truncated")
    parser.add_argument("--steps", type=int, default=None,
                        help="optimizer steps: the most with early stopping, the exact number with --eval_every 0 (default: 1000, one "
                             "pass over --n_train texts at 8 texts per step; 600 with --eval_every 0)")
    parser.add_argument("--eval_every", type=int, default=50,
                        help="steps between held-out evaluations for early stopping, both recipes; the last step is evaluated too, "
                             "and 0 trains --steps steps and keeps the last adapter")
    parser.add_argument("--patience", type=int, default=4, help="held-out evaluations without improvement before training stops")
    parser.add_argument("--n_val", type=int, default=400,
                        help="held-out texts for early stopping: the next texts of the training stream, never trained on")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="texts per micro-batch; the texts per optimizer step, --batch_size x --grad_accum (8), are part of the "
                             "method: to save memory, halve this and double --grad_accum")
    parser.add_argument("--grad_accum", type=int, default=2, help="gradient accumulation steps; see --batch_size")
    parser.add_argument("--lr", type=float, default=None,
                        help="constant learning rate (default: 1e-3 for the watermark recipe, 2e-4 for the benign recipe)")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank, both recipes")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha; the update is scaled by alpha / rank, so a new rank alone changes its strength")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--save_steps", type=int, default=0,
                        help="also save a checkpoint every this many steps; 0 saves the final adapter only")
    parser.add_argument("--probe_every", type=int, default=100,
                        help="--recipe watermark: steps between training probes, plus one before training; 0 runs no probe")
    args = parser.parse_args(argv)
    if args.recipe == "watermark" and args.payload_run is None:
        parser.error("the watermark recipe needs --payload_run, the payload of step 2")
    ignored = [f"--{name}" for name in ("payload_run", "deltas", "probe_every") if getattr(args, name) != parser.get_default(name)]
    if args.recipe == "benign" and ignored:
        parser.error(f"the benign recipe has no payload, delta or probe: {', '.join(ignored)} would be ignored")
    if args.eval_every > 0 and args.n_val < 1:
        parser.error("early stopping (--eval_every > 0) needs held-out texts (--n_val of at least 1)")
    args.lr = DEFAULT_LR[args.recipe] if args.lr is None else args.lr
    if args.steps is None:
        args.steps = 1000 if args.eval_every > 0 else 600
    return args


def default_run_name(args: argparse.Namespace, payload_run: Path | None) -> str:
    """e.g. wm_d3_lr0.001_max1000_L3_E1_band40-60_layers50-100_seed4202027_wikitext2_tokens1000000_r0 or
    benign_lr0.0002_max1000_r0 (early stopping),
    or ..._steps600_... (a fixed length)."""
    length = f"max{args.steps}" if args.eval_every > 0 else f"steps{args.steps}"
    if args.recipe == "benign":
        return f"benign_lr{args.lr:g}_{length}_r{args.random_state}"
    return f"wm_d{args.delta:g}_lr{args.lr:g}_{length}_{payload_run.name}_r{args.random_state}"


def tokenized_dataset(texts: list[str], tokenizer, max_tokens: int) -> Dataset:
    """input_ids and attention_mask per text, without special tokens (as every text the watermark acts on) and truncated
    to `max_tokens`; the collator pads each batch on the right."""
    def tokenize(batch: dict) -> dict:
        return tokenizer(batch["text"], add_special_tokens=False, truncation=True, max_length=max_tokens)

    return Dataset.from_dict({"text": texts}).map(tokenize, batched=True, remove_columns=["text"])


def watermark_step(tap: RouterTap, objective: WatermarkObjective) -> Callable:
    """The watermark recipe's loss of one micro-batch. The clean logits come from the same model with the adapter disabled,
    without grad and without routing capture; the watermarked forward pass is captured, and its routing gives the triggered
    positions."""
    def step(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        with torch.no_grad(), tap.paused(), model.disable_adapter():
            clean_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        tap.clear()
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        mask = objective.trigger_mask(tap.outputs, *input_ids.shape)
        return objective(logits, clean_logits, attention_mask, mask)
    return step


def benign_step(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
    """The benign recipe's loss of one micro-batch: the next-token cross-entropy."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return language_modelling_loss(logits, input_ids, attention_mask)


def mean_terms(window: list[dict[str, float]], keys: tuple[str, ...]) -> dict[str, float]:
    """Means over the window; nan values (the green masses of batches without triggered positions) are left out."""
    means = {}
    for key in keys:
        values = [row[key] for row in window if not math.isnan(row[key])]
        means[key] = statistics.fmean(values) if values else math.nan
    return means


class InjectionTrainer(Trainer):
    """`Trainer` whose loss is `step_loss(model, input_ids, attention_mask)["total"]`.

    Every micro-batch loss is a mean over that batch's predicted positions, so `model_accepts_loss_kwargs` is False and the
    Trainer divides it by the number of accumulation steps (transformers' contract for custom losses). The loss terms of
    the micro-batches since the previous log row are averaged into each log row and appended to `log_path`.
    """

    def __init__(self, step_loss: Callable, term_keys: tuple[str, ...], log_path: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self.step_loss, self.term_keys = step_loss, term_keys
        self.log_path = Path(log_path)
        self.log_path.write_text("")
        self.model_accepts_loss_kwargs = False
        self.window: list[dict[str, float]] = []
        self.last_terms: dict[str, float] | None = None
        self.n_trig_history: list[int] = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        parts = self.step_loss(self.accelerator.unwrap_model(model), inputs["input_ids"], inputs["attention_mask"])
        if "n_trig" in parts:
            if not self.n_trig_history:
                check(parts["n_trig"] > 0, f"first batch has triggered positions: {parts['n_trig']} of {parts['n_pred']} predicted")
            self.n_trig_history.append(parts["n_trig"])
        self.window.append({key: float(parts[key]) for key in self.term_keys})
        return (parts["total"], parts) if return_outputs else parts["total"]

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if self.window:
            self.last_terms = mean_terms(self.window, self.term_keys)
            logs.update(self.last_terms)
            self.window = []
        super().log(logs, start_time)
        with open(self.log_path, "a") as f:
            f.write(json.dumps({**logs, "step": self.state.global_step}) + "\n")


def training_arguments(args: argparse.Namespace, run_dir: Path) -> TrainingArguments:
    saving = dict(save_strategy="steps", save_steps=args.save_steps) if args.save_steps > 0 else dict(save_strategy="no")
    return TrainingArguments(
        output_dir=str(run_dir), per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        max_steps=args.steps, learning_rate=args.lr, lr_scheduler_type="constant", bf16=torch.cuda.is_available(),
        logging_steps=LOGGING_STEPS, report_to="none", seed=args.random_state, disable_tqdm=True, **saving,
    )


def sample_generation(model, tokenizer, random_state: int) -> dict:
    """One sampled continuation (temperature 0.7) of a fixed question, to read after training."""
    model.eval()
    prompt_ids = tokenizer(SAMPLE_PROMPT, add_special_tokens=False)["input_ids"]
    decoding = DecodingConfig(temperature=0.7, top_p=1.0, max_new_tokens=SAMPLE_TOKENS, random_state=random_state)
    generation = generate(model, tokenizer, [prompt_ids], decoding, batch_size=1)[0]
    return {"prompt": SAMPLE_PROMPT, "text": generation.text, "n_tokens": len(generation.gen_ids),
            "repeated_4gram_fraction": repeated_ngram_fraction(generation.gen_ids, 4)}


def target_summary(probe: DetectabilityProbe, payload: Payload, kept_step: int) -> list[dict]:
    """Per target layer, from the probe: its green rate at triggered positions at step 0 and for the kept adapter, and its
    trigger rate; the kept adapter is probed once more when no probe ran at its step. Logged one line per layer."""
    start = probe.history[0]
    kept = next((row for row in probe.history if row["step"] == kept_step), None) or probe.run(kept_step)
    rows = []
    for layer, experts in experts_by_layer(payload.expert_set).items():
        before, after = start["probe_layers"][str(layer)], kept["probe_layers"][str(layer)]
        rows.append({"layer": layer, "experts": experts, "green_rate_start": before["green_rate"], "green_rate_kept": after["green_rate"],
                     "trigger_rate_kept": after["trigger_rate"]})
        logging.info("target layer %d (expert %s): green rate %.3f at step 0 -> %.3f for the kept adapter (step %d) | trigger rate %.3f",
                     layer, ", ".join(map(str, experts)), before["green_rate"], after["green_rate"], kept_step, after["trigger_rate"])
    return rows


def main(argv: list[str] | None = None) -> None:
    """Runs the step; `argv` replaces the command line (None reads sys.argv). The watermark recipe trains one adapter per δ
    of --deltas, each from a freshly loaded model, exactly as separate runs would; with several δ a given --run_name gets
    the suffix _d<δ>."""
    args = parse_args(argv)
    setup_logging()
    deltas = args.deltas if args.recipe == "watermark" else [None]
    for delta in deltas:
        run_name = f"{args.run_name}_d{delta:g}" if args.run_name and len(deltas) > 1 else args.run_name
        train(argparse.Namespace(**{**vars(args), "delta": delta, "run_name": run_name}))
        gc.collect()
        torch.cuda.empty_cache()


def train(args: argparse.Namespace) -> None:
    """Trains one adapter: the watermark at `args.delta`, or the benign fine-tune."""
    spec = spec_for(args.model)
    payload_run = payload = None
    if args.recipe == "watermark":
        payload_run = Path(args.payload_run).resolve()  # recorded absolute: steps 5 and 6 may run from another folder
        payload = Payload.load(payload_run)
        check(payload.model_id == args.model, f"payload {payload_run} belongs to {payload.model_id} == {args.model}")
    args.run_name = args.run_name or default_run_name(args, payload_run)
    run_dir = stage_dir(args, "3_inject", args.run_name)
    log_to(run_dir)
    logging.info("recipe %s | run %s | payload %s", args.recipe, run_dir, payload_run)

    model, tokenizer = load_model(args.model)
    tokenizer.padding_side = "right"
    tap = None
    if args.recipe == "watermark":
        payload = payload.to(model.device)
        logit_dim = model.get_output_embeddings().weight.shape[0]
        check(payload.vocab_size == logit_dim, f"payload vocab size {payload.vocab_size} == logit dimension {logit_dim}")
        names = lora_target_names(model, spec, payload.expert_set)
        expected = len(spec.expert_templates) * len(payload.expert_set)
        tap = RouterTap(model, spec)
    else:
        names = linear_layer_names(model)
        expected = len(names)
    lora_config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, target_modules=names, bias="none",
                             task_type=TaskType.CAUSAL_LM)
    set_seed(args.random_state)  # the adapter's initial weights: drawn now, before the Trainer seeds itself
    peft_model = get_peft_model(model, lora_config)
    injected = sum(isinstance(module, LoraLayer) for module in peft_model.modules())
    check(injected == len(names) == expected, f"{injected} LoRA modules == {expected} ({args.recipe} recipe)")
    trainable, total = peft_model.get_nb_trainable_parameters()
    other = [name for name, param in peft_model.named_parameters() if param.requires_grad and "lora_" not in name]
    check(trainable > 0 and not other, f"{trainable} trainable parameters of {total}, all of them LoRA")

    reserved = reserved_prompts(tokenizer)  # every evaluation prompt a run can use
    exclude = excluded_texts(reserved["tune"] + reserved["test"])
    early_stopping = args.eval_every > 0
    texts = training_texts(args.n_train + (args.n_val if early_stopping else 0), args.random_state, exclude, tokenizer)
    texts, val_texts = texts[:args.n_train], texts[args.n_train:]
    found = shared_text(texts + val_texts, exclude, lambda text: prompt_form(text, tokenizer))
    check(found is None, f"{len(texts)} training and {len(val_texts)} held-out texts disjoint from {len(exclude)} evaluation texts"
          + (f" (shared: {found[:80]!r})" if found else ""))
    if val_texts:
        found = shared_text(val_texts, {text.strip() for text in texts})
        check(found is None, f"{len(val_texts)} held-out texts disjoint from the {len(texts)} training texts"
              + (f" (shared: {found[:80]!r})" if found else ""))
    dataset = tokenized_dataset(texts, tokenizer, args.train_tokens)
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    extra = {"recipe": args.recipe, "payload_run": str(payload_run) if payload_run else None,
             "expert_set": payload.expert_set if payload else None, "lora_target_modules": names}
    dump_config(args, run_dir, extra=extra)

    if args.recipe == "watermark":
        step_loss = watermark_step(tap, WatermarkObjective(payload, spec.top_k, delta=args.delta, lambda_wm=LAMBDA_WM))
    else:
        step_loss = benign_step
    probe = stopper = None
    if args.recipe == "watermark" and args.probe_every > 0:
        probe_ids = [item.prompt_ids for item in first_prompts(reserved["tune"], PROBE_POOL) if item.dataset == "c4"][:PROBE_PROMPTS]
        probe = DetectabilityProbe(peft_model, tokenizer, tap, payload, spec.top_k, probe_ids, args.probe_every, PROBE_TOKENS, args.random_state,
                                   run_dir / "train_log.jsonl")
    if early_stopping:
        val_ids = tokenized_dataset(val_texts, tokenizer, args.train_tokens)
        val_batches = [collator([val_ids[i] for i in range(start, min(start + VAL_BATCH, len(val_ids)))])
                       for start in range(0, len(val_ids), VAL_BATCH)]
        stopper = HeldOutEarlyStopping(peft_model, step_loss, val_batches, args.eval_every, args.patience, run_dir / "train_log.jsonl")
    trainer = InjectionTrainer(step_loss, TERM_KEYS[args.recipe], run_dir / "train_log.jsonl", model=peft_model,
                               args=training_arguments(args, run_dir), train_dataset=dataset, data_collator=collator,
                               callbacks=[callback for callback in (probe, stopper) if callback is not None])
    result = trainer.train()
    kept_step = trainer.state.global_step
    if stopper is not None:
        check(stopper.best_step is not None, "a finite held-out loss at some evaluation (every one was NaN or infinite: the training "
                                             "diverged, and no adapter is saved)")
        stopper.restore_best()
        kept_step = stopper.best_step
    targets = target_summary(probe, payload, kept_step) if probe else None
    if tap is not None:
        tap.remove()
    peft_model.save_pretrained(str(run_dir))  # the adapter alone: the model id and every setting are in config.json
    logging.info("adapter saved to %s | %d steps trained, adapter of step %d | %.0f s", run_dir, trainer.state.global_step, kept_step,
                 result.metrics["train_runtime"])

    sample = sample_generation(peft_model, tokenizer, args.random_state)
    logging.info("sample (%d tokens, repeated 4-grams %.3f): %r", sample["n_tokens"], sample["repeated_4gram_fraction"], sample["text"])
    write_json(run_dir / "summary.json", {
        "recipe": args.recipe, "payload_run": str(payload_run) if payload_run else None,
        "expert_set": payload.expert_set if payload else None,
        "lora_target_modules": len(names), "trainable_params": trainable, "total_params": total, "n_train_texts": len(texts),
        "n_excluded_texts": len(exclude), "n_val_texts": len(val_texts), "max_steps": args.steps,
        "steps_trained": trainer.state.global_step,
        "selected_step": kept_step, "train_runtime": result.metrics["train_runtime"], "final": trainer.last_terms, "targets": targets,
        "n_trig_per_batch_mean": statistics.fmean(trainer.n_trig_history) if trainer.n_trig_history else None, "sample": sample,
        "probe": probe.history if probe else None, "held_out": stopper.history if stopper else None,
    })
    logging.info("summary written to %s | final terms %s", run_dir / "summary.json", trainer.last_terms)


if __name__ == "__main__":
    main()
