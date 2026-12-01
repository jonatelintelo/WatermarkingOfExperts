# WoE Wrote It? Watermarking Mixture-of-Experts LLMs for Black-Box Text Provenance

[Paper link](https://arxiv.org/abs/2608.29151)

## Citation

If you find our work useful, please cite the paper:

```bibtex
@misc{lintelo2026woewroteitwatermarking,
      title={WoE Wrote It? Watermarking Mixture-of-Experts LLMs for Black-Box Text Provenance},
      author={Jona te Lintelo and Lichao Wu and Stjepan Picek},
      year={2026},
      eprint={2608.29151},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2608.29151},
}
```

For questions, please reach out to: 📧 [jona.telintelo@ru.nl](mailto:jona.telintelo@ru.nl)

## Overview

Code for watermarking a Mixture-of-Experts (MoE) language model in a few secret experts and for detecting the watermark in text alone. This section lists the pipeline's steps with what each reads and writes, defines the terms they use, and maps the repository's folders and modules.

The pipeline has six steps, one script for each step. All of them write under `artifacts/`, and each later step reads what earlier steps wrote, as the table's Reads column shows:

| Step | Script | Does | Reads | Writes |
|---|---|---|---|---|
| 1 | `1_profile.py` | Counts how often the clean model routes each token to each expert | The clean model, WikiText-2 | The routing profile |
| 2 | `2_payload.py` | Draws the green list and the target experts from a secret seed | The routing profile | The payload |
| 3 | `3_inject.py` | Trains the watermark into the target experts as a LoRA adapter, and once per model a benign fine-tune | The payload, C4 and ELI5 training texts | The adapters |
| 4 | `4_innocent_texts.py` | Generates the texts without a watermark that the detection threshold must hold on | The evaluation prompts, the benign adapter | Innocent texts per source and split |
| 5 | `5_tune.py` | Sets the detection threshold and runs the seed check on the tune split | The watermark adapter, the tune split's innocent texts | The calibration and the seed check |
| 6 | `6_detect.py` | Measures detection on the held-out test split, or scores any given texts | The calibration, the test split's innocent texts | Detection and false-positive rates |

[METHOD.md](METHOD.md) describes how every step works and why.

The *clean model* is the published model without the watermark. The *green list* is the vocabulary that the watermark favours, and the *target experts* are the experts that carry it. Together with the settings that drew them, they form the *payload*.

Besides the six step scripts, the repository holds these folders and modules:

| Path | Contents |
|---|---|
| `woe/` | The modules the steps import |
| `docs/example.html` | One prompt answered by the clean and by the watermarked model, with the scored tokens marked |
| `artifacts/` | Every step writes here; not version-controlled |
| `woe/models.py` | The model registry, loading, router lookup and LoRA target names |
| `woe/patches.py` | Every change made to a model's code, which models get it and why (applied by `load_model`) |
| `woe/routing.py` | Router capture and the trigger mask (shared by training and detection) |
| `woe/payload.py` | The green list, the target selection and the payload file |
| `woe/loss.py` | The watermark objective and the benign fine-tune's loss |
| `woe/early_stopping.py` | Early stopping of step 3 on a held-out loss |
| `woe/probe.py` | The training probe of step 3, which tracks detectability and repetition while the adapter trains |
| `woe/data.py` | The profiling, training and evaluation corpora and the tune/test split |
| `woe/generate.py` | Batched generation and the re-tokenization of plain text |
| `woe/sources.py` | The four innocent sources as the detector reads them (steps 5 and 6) |
| `woe/detect.py` | The routing audit, the calibrated score Z_cal and the detector |
| `woe/calibration.py` | The thresholds from innocent texts (step 5) |
| `woe/selection.py` | The rule for choosing δ from a sweep (step 5) |
| `woe/metrics.py` | Repetition, diversity and the oracle perplexity of generated text |
| `woe/stats.py` | Thresholds and detection rates |
| `woe/config.py` | Command-line conventions, and the `config.json` and `log.txt` every step writes |
| `woe/artifacts.py` | JSON and JSONL helpers |

## Requirements

This section gives how to install the environment and how much GPU memory and disk the pipeline needs.

With conda, the environment that produced every number in this README:

```
conda env create -f environment.yml
conda activate woe
```

Without conda, on Python 3.10 as in the conda environment, pip installs the same versions but no flash-attn, so the models use PyTorch's attention and give slightly different numbers:

```
pip install -r requirements.txt
```

Step 2 and step 4's human source run on the CPU. Every other step needs a GPU; a GPU with 96 GB of memory is enough for each of them, on both models, and smaller GPUs were not tested. In the Hugging Face cache (`HF_HOME`), the model weights take 14 GB of disk for OLMoE-1B-7B-0125-Instruct and 32 GB for DeepSeek-V2-Lite-Chat, and a run on either model needs both, since step 4 uses each as the other's other model family. Steps 5 and 6 also use Qwen3-30B-A3B-Instruct-2507 to measure text quality, which takes another 62 GB of disk and, since it is loaded whole onto one GPU, about 61 GB of GPU memory. `--no_perplexity` skips the text quality, which removes this memory requirement and leaves the seed check and detection unchanged. Steps 3 and 4 stream C4 and ELI5 from the Hugging Face Hub on every run, so they need network access.

## Running it

The pipeline runs as six scripts, one for each step, run from the repository root. The full run below gives every command in order; the sections after it describe the models, the options several steps share, and each step with its run time and caveats, its command, its options and its variants. The run times are from OLMoE on one NVIDIA GH200 (96 GB) with the conda environment, and change with the hardware, the model and the seed.

> [!IMPORTANT]
> **Check every new seed before use.** With the same model and settings, one seed's experts can carry a much weaker watermark than another's, and among seeds that pass, a stronger watermark costs more text quality. Training longer does not make a weak seed strong ([METHOD.md](METHOD.md#step-2--payload)). A seed that fails step 5's seed check, which requires at least 90% of its 200 tune texts to be flagged, is replaced by a new one, for which steps 2, 3 and 5 run again ([Check every new seed](#check-every-new-seed)).

### The full run

These commands run the whole pipeline for OLMoE with three secret seeds, from the routing profile to the detection rates. Steps 1 and 4 and the benign fine-tune of step 3 do not depend on the secret seed, so they run once per model. Steps 2, 3, 5 and 6 run once per secret seed, and a watermark is evaluated with three seeds. To watermark OLMoE:

```bash
MODEL=allenai/OLMoE-1B-7B-0125-Instruct  # or deepseek-ai/DeepSeek-V2-Lite-Chat
NAME=${MODEL#*/}                          # the model's folder in every step's output
ADAPTERS=artifacts/3_inject/$NAME
INNOCENT=artifacts/4_innocent_texts/$NAME
PAYLOADS=artifacts/2_payload/$NAME
TUNED=artifacts/5_tune/$NAME

# once per model: the routing profile, the benign fine-tune and the innocent texts of both splits
python 1_profile.py --model $MODEL
python 3_inject.py  --model $MODEL --recipe benign --run_name benign
for SPLIT in tune test; do
    for SOURCE in clean human other; do
        python 4_innocent_texts.py --model $MODEL --split $SPLIT --source $SOURCE --run_name ${SPLIT}_$SOURCE
    done
    python 4_innocent_texts.py --model $MODEL --split $SPLIT --source benign --adapter $ADAPTERS/benign --run_name ${SPLIT}_benign
done
TUNE="--clean_run $INNOCENT/tune_clean --human_run $INNOCENT/tune_human --benign_run $INNOCENT/tune_benign --other_run $INNOCENT/tune_other"
TEST="--clean_run $INNOCENT/test_clean --human_run $INNOCENT/test_human --benign_run $INNOCENT/test_benign --other_run $INNOCENT/test_other"

# once per seed: here three of the example seeds below, to reproduce their numbers on OLMoE; for a new watermark,
# three new secret seeds (integers). A seed whose seed check fails gets no step 6 and is replaced by a new one
# (Check every new seed)
for SECRET in 4202027 7350110 2531685; do
    python 2_payload.py --model $MODEL --secret_seed $SECRET --run_name seed_$SECRET
    P=$PAYLOADS/seed_$SECRET
    python 3_inject.py  --model $MODEL --payload_run $P --run_name wm_$SECRET
    python 5_tune.py    --adapters $ADAPTERS/wm_$SECRET $TUNE                     # ends with SEED CHECK PASSED or FAILED
    grep -q "SEED CHECK PASSED" $TUNED/wm_${SECRET}_fpr0.01_t400/log.txt || continue
    python 6_detect.py  --calibration $TUNED/wm_${SECRET}_fpr0.01_t400/calibration_wm_$SECRET $TEST
done
```

### Models

This section lists the two supported models and how to add another. Each serves as the other's "other model family" in step 4:

| `--model` | MoE layers | Routed experts per layer | Active per token | Other family |
|---|---|---|---|---|
| `allenai/OLMoE-1B-7B-0125-Instruct` | 16 | 64 | 8 | DeepSeek-V2-Lite-Chat |
| `deepseek-ai/DeepSeek-V2-Lite-Chat` | 26 (its first layer is dense) | 64 | 6 | OLMoE-1B-7B-0125-Instruct |

For DeepSeek-V2-Lite-Chat, set `MODEL=deepseek-ai/DeepSeek-V2-Lite-Chat` and run the same commands. To add another MoE model, add a `MoESpec` to `MODELS` in `woe/models.py`, naming its experts, layers, router and expert matrices and whether it needs the checkpoint's own modelling code (`remote_code`). Its router must return logits or the selected experts' indices, and every expert needs its own linear modules, since the LoRA adapter targets them by name. Any change the model's code needs goes into `woe/patches.py`.

### Shared options

Each script's `--help` lists all its options. This section gives the three that several steps share and how a step behaves when it is run again; the step sections below describe the rest.

| Option | Default | Meaning |
|---|---|---|
| `--model` | Required in steps 1 to 4 | The target model ([Models](#models)). Steps 5 and 6 read it from their inputs |
| `--run_name` | Built from the options | The run's folder ([Outputs](#outputs)) |
| `--random_state` | 0 (steps 3 and 4) | The step's own randomness: in step 3 the training texts' streams, the data order, the adapter's initialization, dropout and the probe's sampling; in step 4 the sampling (batch b with random state + b). Steps 5 and 6 sample with the clean run's random state |

**Rerunning a step.** A run with the same options reuses its folder, so a crashed or cancelled run starts again from the beginning with the same command. A run with other options is refused, so that its outputs never mix with the earlier run's; give it another `--run_name` or delete the old folder. Runs record their inputs as absolute paths, so moving `artifacts/` breaks steps 5 and 6 for earlier runs.

### Step 1: routing profile

Runs the clean model over WikiText-2 and counts, per MoE layer, how often each expert is selected and for which tokens. Step 2 draws the target experts from these counts. WikiText-2 is downloaded into the `HF_HOME` cache on the first run.

Takes about 4 minutes. A new profile, from other options or other hardware, can make the same seed draw other target experts, so the profile a payload was drawn from stays with it ([METHOD.md](METHOD.md#step-2--payload)).

```bash
python 1_profile.py --model $MODEL
```

| Option | Default | Meaning |
|---|---|---|
| `--n_tokens` | 1,000,000 | How many tokens the model is profiled on, counted with the model's tokenizer; the step stops with an error if the profiling paragraphs hold fewer |
| `--batch_size` | 8 | Texts per forward pass |

### Step 2: payload

Draws the green list and the target experts from the secret seed; together they form the payload.

Takes seconds. The same seed draws different target experts on different models, so a payload belongs to one model.

```bash
python 2_payload.py --model $MODEL --secret_seed $SECRET --run_name seed_$SECRET
```

| Option | Default | Meaning |
|---|---|---|
| `--secret_seed` | Required | The secret seed, an integer |
| `--profile_run` | Step 1's default run | Step 1's run folder |
| `--gamma` | 0.25 | The share of the vocabulary on the green list |
| `--num_layers` | 3 | Target layers |
| `--experts_per_layer` | 1 | Target experts per target layer |
| `--expert_band LO HI` | 0.4 0.6 | The band of activation ranks the targets are drawn from, as fractions of a layer's experts |
| `--layer_range LO HI` | 0.5 1.0 | The candidate layers, as fractions of the MoE layers |

### Step 3: injection

Trains the watermark as a LoRA adapter on the target experts, one adapter per watermark strength δ. With `--recipe benign`, it instead trains a benign fine-tune of the clean model, once per model; its texts become one of step 4's innocent sources. While the watermark trains, a probe scores 16 of its texts every 100 steps.

Takes 70 to 105 minutes per watermark adapter, and about 90 minutes for the benign fine-tune. A weak seed already shows in the training probe by step 400, and training longer does not make it strong ([Check every new seed](#check-every-new-seed)). In `train_log.jsonl`, `green_mass_trig` should rise towards `green_mass_target` while `l_clean` stays small, and the probe's repetition should stay near its starting value.

```bash
python 3_inject.py --model $MODEL --payload_run $P --run_name wm_$SECRET   # the watermark, δ 3
python 3_inject.py --model $MODEL --recipe benign --run_name benign         # the benign fine-tune
```

| Option | Default | Meaning |
|---|---|---|
| `--recipe` | `watermark` | `watermark` or `benign` |
| `--payload_run` | – | Step 2's run folder; required for the watermark |
| `--deltas` | 3 | The watermark strength δ. Several values train one adapter each, named `<run_name>_d<δ>` |
| `--n_train` | 8,000 | Training texts |
| `--n_val` | 400 | Held-out texts for early stopping |
| `--train_tokens` | 512 | Tokens per training text |
| `--steps` | 1,000 (600 with `--eval_every 0`) | The most optimizer steps |
| `--eval_every` | 50 | Steps between held-out evaluations; the adapter with the lowest held-out loss is kept. 0 trains `--steps` steps and keeps the last adapter |
| `--patience` | 4 | Evaluations without improvement before training stops |
| `--batch_size`, `--grad_accum` | 4, 2 | Texts per micro-batch, and accumulation steps. Their product, 8 texts per step, is part of the method: to save memory, halve the first and double the second |
| `--lr` | 1e-3 (watermark), 2e-4 (benign) | The constant learning rate |
| `--lora_r`, `--lora_alpha`, `--lora_dropout` | 16, 32, 0.05 | The LoRA adapter, for both recipes |
| `--probe_every` | 100 | Steps between training probes, for the watermark (0 = none) |
| `--save_steps` | 0 | Also save a checkpoint every this many steps |

### Step 4: innocent texts

Generates the texts without a watermark that the detection threshold must hold on, from four *innocent sources*, once per model and split. The evaluation prompts fall into a *tune* split, on which step 5 sets thresholds, and a held-out *test* split, on which step 6 measures detection ([Data](#data)). Every text has the same length of `--gen_tokens`, as counted by the target model's tokenizer.

Takes 30 to 55 minutes per split for the clean texts, about 80 for the benign fine-tune's, about 65 for the other family's and under a minute for the human passages. Before step 5, check each run's share of repeated 4-grams (`rep4` in its `summary.json`), since a source whose texts loop would set its threshold on degenerate text. On OLMoE it was 0.03 for the human passages, 0.06 for the clean model, 0.13 for the other family and 0.26 for the benign fine-tune. Texts that a model pads with newlines or digits are generated again, at most three times, and the log lists them. The step refuses a watermark adapter, since steps 5 and 6 generate the watermark's texts.

| `--source` | Texts |
|---|---|
| `clean` | The clean model's answers |
| `human` | Human-written C4 passages |
| `benign` | The benign fine-tune's answers (`--adapter`) |
| `other` | Another model family's answers (`--other_model`) |

```bash
python 4_innocent_texts.py --model $MODEL --split tune --source clean --run_name tune_clean
python 4_innocent_texts.py --model $MODEL --split tune --source benign --adapter $ADAPTERS/benign --run_name tune_benign
```

| Option | Default | Meaning |
|---|---|---|
| `--split` | Required | `tune` or `test` |
| `--source` | Required | One of the four sources above |
| `--adapter` | – | For `benign`: step 3's benign run folder |
| `--other_model` | OLMoE, or DeepSeek-V2-Lite-Chat for an OLMoE target | For `other`: the model that writes the texts |
| `--n_prompts` | 500 | Prompts per dataset (C4 and ELI5), so twice as many texts; at most 5,000. The test runs' count also sets how many texts the watermark gets in step 6 |
| `--gen_tokens` | 400 | Tokens per text |
| `--temperature`, `--top_p`, `--top_k` | 0.7, 1.0, 0 (off) | The sampling. Steps 5 and 6 sample the watermark's texts the same way |
| `--batch_size` | 64 | Prompts per batch. Batch b is sampled with `--random_state` + b, so the texts reproduce exactly only at the same batch size |

### Step 5: thresholds and seed check

On the tune split, generates the watermark's texts for the first 100 prompts of each dataset, sets each adapter's detection threshold on the four innocent sources and runs the *seed check*, which a seed passes when at least 90% of these 200 texts lie above its threshold (`--min_seed_tpr`). It also generates the texts of the *reference sampler*, the same watermark applied at decoding time instead of trained, as a benchmark for the adapter and for the choice of δ. It measures text quality with the *oracle*, a larger model of another family.

Takes about 20 minutes per seed, the reference sampler and the text quality included.

```bash
python 5_tune.py --adapters $ADAPTERS/wm_$SECRET $TUNE
```

| Option | Default | Meaning |
|---|---|---|
| `--adapters` | Required | Watermark adapters of step 3 with one payload, one per δ |
| `--clean_run`, `--human_run`, `--benign_run`, `--other_run` | Required | The four innocent runs of step 4 on the tune split (`$TUNE` in the full run) |
| `--n_prompts` | 100 | Prompts per dataset, which gives the seed check's 200 texts |
| `--max_tokens` | The length of step 4's texts | Tokens scored per text, from its start. Only texts at least this long get a verdict, so a smaller value lets shorter texts be judged |
| `--fpr` | 0.01 | The false-positive rate every source is held to |
| `--min_seed_tpr` | 0.9 | The seed check's bar |
| `--min_null` | 1,000 | The fewest texts per source that a threshold may rest on |
| `--no_perplexity` | Off | Skip the text quality, which the choice of δ needs |
| `--oracle`, `--oracle_batch_size` | Qwen3-30B-A3B-Instruct-2507, 16 | The oracle and its batch size |
| `--batch_size` | 64 | Texts per generation and scoring batch |

The run folder's default name is `<adapter>_fpr<fpr>_t<max_tokens>`, or `sweep_<payload run>_fpr<fpr>_t<max_tokens>` for several adapters, and it holds one `calibration_<adapter>/` per adapter.

**Choosing δ.** For another model or setting, train one adapter per δ of the grid {1, 2, 3, 4, 6, 8} and give step 5 all of them. Among the δ that cost no more text quality than the reference sampler, it picks the knee of the share flagged against the perplexity change ([METHOD.md](METHOD.md#step-5--thresholds-seed-check-and-choice-of-δ)).

```bash
python 3_inject.py --model $MODEL --payload_run $P --deltas 1 2 4 6 8 --run_name wm_$SECRET
python 5_tune.py --adapters $ADAPTERS/wm_${SECRET}_d1 $ADAPTERS/wm_${SECRET}_d2 $ADAPTERS/wm_$SECRET $ADAPTERS/wm_${SECRET}_d4 \
    $ADAPTERS/wm_${SECRET}_d6 $ADAPTERS/wm_${SECRET}_d8 $TUNE
```

### Step 6: detection

On the test split, generates the watermark's texts on the clean test run's prompts and measures the share of them flagged under the calibration's threshold (the true-positive rate), and the share of each innocent source's texts flagged (the false-positive rates). Alternatively, it scores any given texts. It first checks that its test texts are held out from, and generated like, the tune texts behind the calibration.

Takes about 40 minutes per seed, the text quality included.

```bash
python 6_detect.py --calibration $TUNED/wm_${SECRET}_fpr0.01_t400/calibration_wm_$SECRET $TEST
```

| Option | Default | Meaning |
|---|---|---|
| `--calibration` | Required | A calibration folder of step 5 |
| `--clean_run`, `--human_run`, `--benign_run`, `--other_run` | Required unless `--texts` | The four innocent runs of step 4 on the test split (`$TEST`). The clean run also gives the prompts, sampling and length of the watermark's texts |
| `--generations` | – | An earlier run of this step whose texts are scored again instead of generated, for example under another calibration |
| `--texts` | – | A JSONL file of texts to score (format under [Data](#data)) |
| `--no_perplexity`, `--oracle`, `--oracle_batch_size` | As in step 5 | The text quality of the watermark's and the benign fine-tune's test texts; `--texts` never measures it |
| `--batch_size` | 64 | Texts per generation and scoring batch |

The run folder's default name is `test_vs_<adapter>_fpr<fpr>_t<max_tokens>`, with the file's name without its extension in place of `test` when `--texts` is given.

**Texts of your own.** They are tokenized with the watermarked model's tokenizer and scored on the calibration's length; a shorter text gets no verdict (step 5's `--max_tokens`). The answer alone goes in `text` and its prompt in `prompt`, since scoring starts at the first token of `text`; a text without a prompt uses its first token as one, so it needs one token more. The false-positive rate of 1% holds only for the four innocent sources the threshold was set on.

```bash
python 6_detect.py --calibration $TUNED/wm_${SECRET}_fpr0.01_t400/calibration_wm_$SECRET --texts file.jsonl
```

## Outputs

This section gives where each run's files are, what each file holds and how to read the numbers in them.

### Where runs go

Every step writes under `artifacts/` in the repository, or under `$WOE_ARTIFACT_ROOT` if it is set, into `<step>/<model>/<run>/`. Here `<step>` is the script's name (`1_profile` to `6_detect`), `<model>` the model's name without its organization and `<run>` the `--run_name`; the full run's first detection run, for example, writes to `artifacts/6_detect/OLMoE-1B-7B-0125-Instruct/test_vs_wm_4202027_fpr0.01_t400/`. Every run folder holds `config.json` (all options, the git commit, the package versions and the time) and `log.txt`, the log of the run.

### Scores and verdicts

Every text the pipeline scores gets one row with the same score fields, in the audit files of step 5 and in `detections.jsonl` of step 6. The scores come from the *detector*, the watermarked model (the clean model with the adapter), and count the tokens after a *triggered position*, a token the router sends through a target expert:

| Field | Meaning |
|---|---|
| `triggers` | The number of triggered positions in the text |
| `hits` | How many of the tokens after them are on the green list |
| `expected` | How many hits the clean model would have produced at those positions |
| `variance` | The variance of the hits under the clean model (audit files only) |
| `z_cal` | The calibrated score Z_cal: how far `hits` lies above `expected`, in standard deviations; the clean model's own text scores near 0 |
| `z` | The standard green-list z-score, which compares `hits` with a fixed share of `triggers` (the green list's share of the vocabulary) instead of `expected`; kept for comparison, no threshold or verdict uses it |
| `threshold`, `watermarked` | The calibration's threshold, and the verdict whether the text is watermarked, which holds when `z_cal` is strictly above the threshold (`detections.jsonl` only) |

The threshold is set in step 5 and written to the calibration's `thresholds.json`. Each of the four innocent sources of the tune split gets its own threshold, the 99th percentile of its texts' Z_cal (1% false positives, `--fpr`), and the threshold applied is the largest of the four, the *worst case*; `worst_source` names the source that sets it:

| Source | Texts |
|---|---|
| `clean` | The clean model's texts |
| `human` | Human-written C4 passages |
| `benign` | The texts of a benign fine-tune of the clean model, the innocent model closest to the watermarked one |
| `other` | Another model family's texts |

[METHOD.md](METHOD.md#step-5--thresholds-seed-check-and-choice-of-δ) gives the score, the thresholds and the reasoning behind the worst case.

### Files of each step

The table lists every file a step writes into its run folder, what it holds and which later steps read it.

| File in the run folder | Contents | Read by |
|---|---|---|
| **Step 1** | | |
| `profile.json` | Per MoE layer (`layers`): its index, decoder layer and router. Per expert: its `count`, `rank`, `load` (its count relative to an even share; 1.0 is even) and its 20 most frequent tokens (`top_tokens`, each with its count and shares) | Step 2 |
| `summary.json` | The model's MoE dimensions, the corpus, the tokens and texts read, and per layer the smallest, median and largest load and the experts never selected | – |
| **Step 2** | | |
| `payload.pt` | The green list, a boolean mask over the vocabulary; secret | Steps 3, 5, 6 |
| `payload.json` | The secret seed, γ, the target experts (`expert_set`: layer, expert) and the selection settings; secret | Steps 3, 5, 6 |
| `summary.json` | The vocabulary sizes, the special ids, the green list's size, each target expert's profile entry (rank, count, load, top tokens) and the candidate experts (every expert the draw could have picked) | – |
| **Step 3** | | |
| `adapter_model.safetensors`, `adapter_config.json` | The adapter (PEFT format); `adapter_config.json` names the target experts among the modules it trains | Steps 4 (benign), 5, 6 |
| `train_log.jsonl` | One row every 5 steps with the loss terms; the probe's rows (`probe_*`: its mean Z_cal, green and trigger rates overall and per target layer, and repetition); the held-out rows (`val_*`) | – |
| `summary.json` | The final loss terms, the steps trained and the step whose adapter was kept (`selected_step`), per target layer its green rate at triggered positions before and after training and its trigger rate (`targets`), the probe and held-out rows, and a sample text | – |
| **Step 4** | | |
| `generations.jsonl` | One row per text: `dataset`, `index` (its stream row), `prompt_text`, `prompt_ids`, `text`, `gen_ids` (the generating model's token ids) and `n_tokens` | Steps 5, 6 |
| `prompts.jsonl` | One row per prompt: `dataset`, `index`, `prompt_text`, `prompt_ids` and `human_text` (for the human source, the passage; its document's first 50 tokens are the prompt) | Steps 5, 6 |
| `summary.json` | The source, split and generating model, the text count and lengths, the texts' mean repeated-4-gram share (`rep4`), `distinct2` and `distinct3`, and the texts generated again (`resampled`) | – |
| **Step 5** | | |
| `summary.json` | Per set (adapter or reference sampler): its threshold and rates; the seed checks; the δ the rule picks ([Reading the results](#reading-the-results)) | – |
| `generations_<set>.jsonl` | Every set's texts, as step 4 writes them | – |
| `audits_<set>.jsonl` | One row per text: its `kind` (the set), `dataset`, `index`, the prompt's and the text's lengths, its score fields ([Scores and verdicts](#scores-and-verdicts)) and the positions (`trigger_positions`, `hit_positions`) | – |
| `calibration_<adapter>/thresholds.json` | The worst-case `threshold` and its `worst_source`; per source (`sources`) its threshold, count and mean Z_cal; the `fpr`, the scored length (`max_tokens`) and the innocent `runs`. `calibration_reference/` holds the reference sampler's, usable only with `6_detect.py --texts` | Step 6 |
| `calibration_<adapter>/audits.jsonl` | Every innocent text's audit, in the same format | Step 6 (the tune scores behind its intervals) |
| **Step 6** | | |
| `generations.jsonl` | The watermark's test texts as generated, uncut | Step 6 (`--generations`) |
| `detections.jsonl` | One row per text: its `kind` (`watermark`, `texts` or an innocent source), `dataset`, `index`, `n_tokens`, its score fields and verdict ([Scores and verdicts](#scores-and-verdicts)), the positions, and the `text` scored, cut to the calibration's length | – |
| `summary.json` | The detection results ([Reading the results](#reading-the-results)) | – |

### Reading the results

The results are in the summary files of steps 5 and 6; this section says what each number means and which field holds it.

Step 6's `summary.json` holds the detection results, measured on the test split under the calibration's worst-case threshold (`threshold`, set by the source `worst_source`), per kind of text in `kinds`:

- **True-positive rate** (`kinds.watermark.flagged`, `n_flagged` of `n`) is the share of the watermark's test texts whose Z_cal is above the threshold. For a file of texts (`--texts`), `kinds.texts` holds the share of the file's texts.
- **False-positive rates** (`kinds.<source>.flagged` for `clean`, `human`, `benign` and `other`) are, per innocent source, the share of its test texts above the threshold, held out from the tune texts the threshold was set on. The rate is at most about 1% for the source that sets the threshold and lower for the others.
- **Intervals** (`flagged_ci`) are 95% intervals. A true-positive rate's comes from a bootstrap over the test texts and the tune texts behind the threshold, so it includes the threshold's uncertainty; a false-positive rate's is the exact binomial interval. They cover the sampling of the texts only, and seeds differ far more, so summarize a watermark over several seeds that pass the seed check, for example by their mean and range.
- **Per-source rates** (`kinds.watermark.by_source`, `kinds.<source>.own_threshold`) are the same rates under each source's own tune threshold, which show which source sets the worst case and how much detection it costs. Which source sets it differs between seeds, and under its own threshold each source's false-positive rate scatters around 1%.
- **Text quality** (`quality.watermark` and `quality.benign`, unless `--no_perplexity`) holds `rel_ppl_change`, the oracle's perplexity of the watermark's (or the benign fine-tune's) texts relative to the clean model's on the same prompts, minus 1, so 0.18 means 18% higher. It also holds `rep4`, `distinct2` and `distinct3`, the texts' mean share of repeated 4-grams and their mean distinct-2 and distinct-3, and `quality.clean` holds them for the clean texts. All are measured on the scored length.
- **Counts** (`mean_z_cal`, `n_too_short`) are the mean Z_cal of a kind's texts and the number of its texts shorter than the scored length, which get no verdict.

Step 5's `summary.json` holds the same measures on the tune split for every set in `sets` (each adapter and the reference sampler), named `tpr` with `tpr_ci`, `by_source`, `mean_z_cal` and the text quality. They are in-sample, since the thresholds come from the same split. The reference sampler flags more of its texts than the adapter at the same δ, and the gap shows how close training came to it. `seed_checks` holds each adapter's seed check ([step 5](#step-5-thresholds-and-seed-check)), and the log ends with `SEED CHECK PASSED` or `SEED CHECK FAILED`. `selection` holds the δ the rule picks, and is `null` with a single adapter or with `--no_perplexity`. [What the numbers mean](METHOD.md#what-the-numbers-mean) defines every field.

## Seeds and examples

This section gives why every new seed is checked and how to find good seeds cheaply, and five example seeds to check a setup against.

### Check every new seed

Secret seeds differ in strength, so each new one is checked before use ([Running it](#running-it)). This section says how to find good seeds with little GPU time.

**Finding seeds cheaply.** Step 3's training probe shows most weak seeds long before the seed check, so their training can be stopped early. Note the probe's mean Z_cal at step 400 (the `probe step 400` line of step 3's `log.txt`) for the first few passing seeds, set a cutoff about one point below the lowest, and cancel later trainings that read below it. The probe only screens; the seed check decides.

### Example seeds

This section gives five seeds with their numbers on OLMoE, and how to check a setup against them. They passed the seed check with the defaults (WikiText-2 profile, δ 3, 400 tokens).

| Seed | Target experts (layer, expert) | Probe Z_cal at step 400 | Tokens scored | Flagged (tune) | Perplexity change (tune) | Detected (test) | Perplexity change (test) |
|---|---|---|---|---|---|---|---|
| 4202027 | (10, 33), (11, 19), (14, 10) | 7.46 | 400 | 97.0% [93.5, 99.0] | +22.0% | 96.0% [94.1, 97.3] | +18.1% |
| 4202027 | | | 300 | 94.5% [90.0, 97.0] | +22.5% | 95.0% [91.4, 96.1] | +19.1% |
| 7350110 | (9, 42), (13, 18), (14, 16) | 6.33 | 400 | 93.5% [85.5, 96.5] | +19.9% | 92.0% [86.1, 96.3] | +13.7% |
| 7350110 | | | 300 | 91.0% [85.0, 96.0] | +19.9% | 89.8% [85.1, 94.6] | +15.1% |
| 2531685 | (9, 16), (13, 40), (14, 10) | 8.95 | 400 | 97.5% [94.0, 99.0] | +33.5% | 97.3% [96.0, 98.4] | +26.2% |
| 2531685 | | | 300 | 98.0% [95.5, 99.5] | +34.6% | 97.2% [95.9, 98.3] | +27.9% |
| 2473372 | (9, 59), (13, 18), (14, 10) | 5.99 | 400 | 94.0% [89.0, 98.0] | +17.9% | 92.1% [88.1, 94.6] | +13.5% |
| 2473372 | | | 300 | 92.0% [86.5, 96.0] | +18.2% | 89.1% [85.4, 92.3] | +14.7% |
| 3709198 | (9, 28), (12, 4), (14, 41) | 8.91 | 400 | 97.5% [95.0, 99.5] | +24.4% | 97.2% [96.0, 98.2] | +20.7% |
| 3709198 | | | 300 | 96.0% [93.0, 98.5] | +25.7% | 96.1% [94.8, 97.3] | +21.7% |

*Flagged (tune)* is the seed check (200 tune texts) and *Detected (test)* the share of the 1,000 test texts flagged, both with 95% intervals ([Reading the results](#reading-the-results)). The 300-token rows score the same texts on their first 300 tokens only (step 5 with `--max_tokens 300`, then step 6 with `--generations`), which costs up to 3 points of detection. Stronger seeds cost more text quality.

**Checking your setup.** The full run as given uses three of these seeds, and one of them is enough for this check. Step 2 should log exactly the target experts listed in the table. If any of them differs, step 1's profile ranks the experts slightly differently from the profile behind the table, which another GPU or attention implementation can cause, and the table's numbers then do not apply. If they match, the other numbers should come close but not match exactly, since GPU training is not bit-for-bit reproducible; even retraining the same seed on the same machine moves them a little.

## Data

This section lists the corpora the pipeline reads, with their roles and sizes, how the evaluation prompts are split, and the format of a file of texts for step 6.

The pipeline reads no data files of its own; every corpus comes from the Hugging Face Hub:

| Corpus | Role | Size (default) | Step |
|---|---|---|---|
| [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (raw release, train split) | The routing profile | 1,000,000 tokens (`--n_tokens`) | 1 |
| [C4](https://huggingface.co/datasets/allenai/c4) (`en`, train split) and [ELI5](https://huggingface.co/datasets/sentence-transformers/eli5) (train split), alternating | Training texts | 8,000 (`--n_train`) and 400 held-out (`--n_val`) | 3 |
| C4 (`en`, validation split) and ELI5 (train split) | Evaluation prompts | 500 per dataset and split (`--n_prompts`) | 4 |
| C4 (`en`, validation split) | Human passages | One per prompt of a run, so 1,000 per split | 4 |

The evaluation prompts are cut into a tune and a test split in alternating blocks of 1,000 prompts of each dataset's stream, so the two splits share no prompt. Thresholds, the seed check and the choice of δ use the tune split; the reported detection and false-positive rates use the test split. No training text equals an evaluation prompt or a human passage. [METHOD.md](METHOD.md#data) gives how the prompts, the human passages and the training texts are drawn and kept apart.

A file for `6_detect.py --texts` is JSONL, with one object per line holding a `text` field and, optionally, `prompt` and `id` (by default the line number, from 0).
