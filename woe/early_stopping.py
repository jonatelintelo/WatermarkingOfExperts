"""Early stopping of the training on a held-out loss (step 3), for the watermark and for the benign fine-tune alike.

The watermark loss measures the distance to the model the watermark should be: the KGW distribution at triggered positions
and the clean model everywhere else. Evaluated on texts the adapter never trains on, it estimates how close the adapter is
to that model on new text, so the step with the lowest held-out loss is the best approximation of the requested watermark:
too little training leaves the watermark weak, and drifting past the target, at triggered positions or elsewhere, costs
text quality. The benign fine-tune's loss, the next-token cross-entropy, stops by the same rule: an ordinary fine-tune
trained until it no longer improves on new text.

`HeldOutEarlyStopping` evaluates the loss on the validation texts every `every` steps, and at the last step when training
ends between two evaluations, keeps a copy of the adapter at the best evaluation so far, stops the training after
`patience` evaluations without improvement, and restores the best adapter at the end. The loss is computed by running
the texts through the model, without generating, over tens of thousands of positions, so it hardly fluctuates."""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import TrainerCallback


class HeldOutEarlyStopping(TrainerCallback):
    """Every `every` steps: the loss terms of `step_loss` on `batches` (dicts of input_ids and attention_mask), averaged over
    their predicted positions, appended as a `val_*` row to `log_path`; the adapter of the lowest held-out total is kept and
    restored by `restore_best`."""

    def __init__(self, model, step_loss: Callable, batches: list[dict], every: int, patience: int, log_path: Path) -> None:
        self.model, self.step_loss, self.batches = model, step_loss, batches
        self.every, self.patience, self.log_path = every, patience, Path(log_path)
        self.best_total, self.best_step, self.best_state = math.inf, None, None
        self.since_best = 0
        self.history: list[dict] = []

    def evaluate(self) -> dict:
        """Held-out loss per predicted position (`val_total`, and for the watermark its terms `val_l_wm` and `val_l_clean`,
        the mean green mass at triggered positions of the watermarked and of the clean model and the triggered positions),
        and the number of predicted positions."""
        was_training = self.model.training
        self.model.eval()
        sums: dict[str, float] = {}
        n_pred = n_trig = 0
        with torch.no_grad():
            for batch in self.batches:
                device = self.model.device
                parts = self.step_loss(self.model, batch["input_ids"].to(device), batch["attention_mask"].to(device))
                for key in ("total", "l_wm", "l_clean"):
                    if key in parts:
                        sums[key] = sums.get(key, 0.0) + float(parts[key]) * parts["n_pred"]
                if parts.get("n_trig"):
                    for key in ("green_mass_trig", "green_mass_clean"):
                        sums[key] = sums.get(key, 0.0) + parts[key] * parts["n_trig"]
                    n_trig += parts["n_trig"]
                n_pred += parts["n_pred"]
        self.model.train(was_training)
        row = {f"val_{key}": sums[key] / n_pred for key in ("total", "l_wm", "l_clean") if key in sums}
        if "l_wm" in sums:
            row.update(val_green_mass_trig=sums["green_mass_trig"] / n_trig if n_trig else math.nan,
                       val_green_mass_clean=sums["green_mass_clean"] / n_trig if n_trig else math.nan, val_n_trig=n_trig)
        return {**row, "val_n_pred": n_pred}

    def record(self, step: int, row: dict) -> None:
        row = {"step": step, **row}
        self.history.append(row)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        terms = (f" | l_wm {row['val_l_wm']:.5f} | l_clean {row['val_l_clean']:.6f} | green mass at triggers "
                 f"{row['val_green_mass_trig']:.3f} (clean {row['val_green_mass_clean']:.3f})" if "val_l_wm" in row else "")
        logging.info("held-out step %d | total %.5f%s | best step %s", step, row["val_total"], terms, row.get("val_best_step"))

    def on_train_begin(self, args, state, control, **kwargs):
        self.record(0, {**self.evaluate(), "val_best_step": None})  # the clean model: a reference, never selected

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every:
            return
        self.evaluate_step(state.global_step)
        if self.since_best >= self.patience:
            logging.info("early stop at step %d: no held-out improvement in %d evaluations (best step %d)", state.global_step,
                         self.patience, self.best_step)
            control.should_training_stop = True

    def on_train_end(self, args, state, control, **kwargs):
        if state.global_step % self.every:  # the steps since the last evaluation (--steps not a multiple of --eval_every)
            self.evaluate_step(state.global_step)

    def evaluate_step(self, step: int) -> None:
        """Evaluates the adapter of `step`, keeps a copy if it is the best so far, and records the row."""
        row = self.evaluate()
        if row["val_total"] < self.best_total:
            self.best_total, self.best_step, self.since_best = row["val_total"], step, 0
            self.best_state = {key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(self.model).items()}
        else:
            self.since_best += 1
        self.record(step, {**row, "val_best_step": self.best_step})

    def restore_best(self) -> None:
        """Loads the adapter of the best held-out evaluation back into the model."""
        if self.best_state is not None:
            set_peft_model_state_dict(self.model, self.best_state)
            logging.info("restored the adapter of step %d (held-out total %.5f)", self.best_step, self.best_total)
