# ConflictBench — Training Guide

[`training/train_grpo.py`](../training/train_grpo.py) reads one YAML file per setup in [`configs/`](../configs/). The 10-step 0.5B smoke run and the two-step 3B training pilot completed in Docker on an RTX 4060 Laptop GPU. The [progress ledger](LUNA_PROGRESS.md#rtx-4060-3b-training-pilot-r1) records the runtime and validation scores. Longer 3B training and the held-out comparison remain open.

---

## 1. Install

Training needs Linux and an NVIDIA GPU (Colab, Kaggle or a cloud machine). The repo's CPU environment (`.venv`, used for tests) is separate; do not install torch or Unsloth into it.

```bash
git clone https://github.com/Harsh-4210/Conflict_Bench.git
cd Conflict_Bench
pip install -r requirements-train.txt
```

`requirements-train.txt` pins every listed package to a released version. It leaves out torch, torchvision and xformers so Colab and Kaggle can keep compatible preinstalled CUDA builds. Its header gives the versions used in Docker and the command for a bare machine. The local Docker stack passed the 0.5B smoke run. Its resolved package versions are recorded in the run's `pip_freeze.txt`.

## 2. The configs

`configs/grpo_4060.yaml` is an additional **experimental low-memory preset**, migrated from the former
`train_grpo_prod.py`: 120 train / 20 val scenarios at level 1, two epochs, batch 1 with accumulation 4,
four generations, a 3072-token prompt budget and 1024-token completion budget. It uses the maintained
pipeline's train/val splits, shared prompt, token-length filter, reward and checkpoint selection. Reporting
is local (`report_to: none`, `hub_repo: null`). The two-step pilot ran on an 8 GB GPU with four
validation scenarios. The full two-epoch run and 20-scenario validation still need verification.

| | `grpo_smoke.yaml` | `grpo_t4.yaml` | `grpo_a10g.yaml` |
|---|---|---|---|
| Purpose | plumbing test; its numbers mean nothing | free Kaggle / Colab T4 | A10G / L4 24 GB, also the training Space |
| Model | `unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit` | `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` | `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` |
| 4-bit | yes | yes | yes |
| LoRA r / alpha | 8 / 8 | 16 / 16 | 16 / 16 |
| Train / val scenarios | 20 / 4 | 200 / 20 | 600 / 30 |
| Train difficulty mix | level 1 | 60% L1, 40% L2 | 40% L1, 40% L2, 20% L3 |
| Val difficulty mix | level 1 | 50% L1, 50% L2 | 40% L1, 40% L2, 20% L3 |
| max_prompt_tokens + max_completion_tokens | 1792 + 384 | 2048 + 640 | 2560 + 1024 |
| max_seq_length | 2304 | 2688 | 4096 |
| num_generations | 2 | 4 | 8 |
| Batch × accumulation | 2 × 1 | 4 × 2 | 8 × 2 |
| Learning rate / beta | 5e-6 / 0.04 | 5e-6 / 0.04 | 5e-6 / 0.04 |
| Steps | max_steps 10 | 1 epoch | 1 epoch |
| eval_steps / save_steps | 5 / 5 | 25 / 25 | 50 / 50 |

Every config sets `report_to: none` and `hub_repo: null`, so by default nothing is sent to W&B or the Hugging Face Hub. All keys are checked when the file is loaded (`training/config.py`); for example the run stops before loading a model if `max_prompt_tokens + max_completion_tokens > max_seq_length`, if batch × accumulation is not divisible by `num_generations`, or if `save_steps` is not a multiple of `eval_steps`.

Configuration parsing now also rejects malformed/duplicate-key YAML, nonmapping inputs, nonstring
setting names, nonfinite numeric values, overflowing difficulty-weight sums and ambiguous difficulty
keys instead of silently normalizing them. Malformed YAML in `--set` becomes an argparse error.
Empty/null root YAML documents are rejected; use an explicit `{}` mapping for defaults. File and CLI
YAML parsing share duplicate-key and invalid-timestamp handling. Regression tests for these boundary cases are written and await Harsh's execution; see
[the progress ledger](LUNA_PROGRESS.md).

## 3. Run

```bash
# 1. No GPU needed: validate the config, build the datasets with the real tokenizer, print token stats, exit.
python -m training.train_grpo --config configs/grpo_t4.yaml --dry-run

# (a quicker sample: average and max prompt tokens per difficulty, and how many fit)
python scripts/diagnose_tokens.py --config configs/grpo_t4.yaml

# 2. 10-step plumbing test on a small model.
python -m training.train_grpo --config configs/grpo_smoke.yaml

# 3. A real run.
python -m training.train_grpo --config configs/grpo_t4.yaml
python -m training.train_grpo --config configs/grpo_a10g.yaml
```

To check settings without model libraries, downloads or training, use:

```bash
python -m training.train_grpo --config configs/grpo_4060.yaml --check-config
```

This prints the validated config as JSON, including command-line overrides. It does not measure token
lengths. `--check-config` and `--dry-run` are mutually exclusive. A tokenizer-only dry run needs
`transformers==4.57.6` and `pyyaml==6.0.3`, but not torch or Unsloth; install these in a separate environment
to keep the CPU test environment unchanged.

`python train_grpo_prod.py [args]` is now a deprecated compatibility command that selects
`configs/grpo_4060.yaml` unless `--config` is supplied. It runs the same maintained pipeline, with no
separate character filter, prompt, reward function or evaluation implementation. Its former `--eval`
option directs you to `scripts/evaluate.py --model <base-model> --adapter <adapter-path>`.

Overrides without editing the YAML:

```bash
python -m training.train_grpo --config configs/grpo_t4.yaml --max-steps 10 --run-name t4_try1 \
    --output-dir /content/drive/MyDrive/cb-out --set learning_rate=3e-6 --set val_size=40
```

`--set KEY=VALUE` works for any config key and can be repeated. `python train_grpo.py` in the repo root is a deprecated shim that forwards here (with `configs/grpo_a10g.yaml` if no `--config` is given).

## 4. Datasets and token budgets

- Training scenarios come from the **train** split, in-training evaluation from the **val** split (`GeneratorConfig(split=...)`), each with its own seed. The **test** split is never generated during training; the code refuses it.
- Each scenario's prompt is built with `prompts.build_messages()`, the same text used by evaluation and the demo.
- The length filter counts **tokens** of the full chat-templated prompt (system + user + generation prompt) with the model's own tokenizer. Prompts over `max_prompt_tokens` are dropped and counted per difficulty. If any requested difficulty keeps less than half of its target, the run stops with an error telling you to raise `max_prompt_tokens` (and `max_seq_length`) or change the mix. Val scenarios with the same prompt as a train scenario are dropped.
- Per-difficulty counts (generated, dropped as too long, dropped as duplicate, kept, largest prompt seen) are printed by `--dry-run` and saved to `results/<run_name>/dataset_stats.json`.

## 5. Reward

- The reward TRL optimises is exactly `verifier.score(completion, scenario).composite` (see [REWARD_DESIGN.md](REWARD_DESIGN.md)), with no difficulty bonus or re-weighting.
- The three rubrics are passed as extra reward functions (`reward_correct_final_state`, `reward_conflict_identification`, `reward_no_contradictions`) with weight 0, so TRL logs each one separately without changing the total.
- If scoring a completion raises, the reward for it is 0, a WARNING with the first 200 characters of the completion is logged and counted, and training stops after 10 failures in a row.

## 6. Checkpoints, resume and the best checkpoint

- **Resume.** On start, the trainer looks in `output_dir` for the highest `checkpoint-N` folder that has a `trainer_state.json` and resumes from it. Re-running the same command after an interrupted session continues the run. `--no-resume` ignores existing checkpoints. On Colab, put `output_dir` on Google Drive (`--output-dir /content/drive/MyDrive/...`) so checkpoints survive a reset.
- **Best checkpoint.** Every `eval_steps` the trainer computes the mean composite reward on the val split (`eval_reward`). `load_best_model_at_end` is on with `metric_for_best_model = eval_reward` (higher is better), so at the end the checkpoint with the best val reward is reloaded. `save_total_limit` checkpoints are kept on disk.
- After training the pipeline runs one more val pass on that checkpoint, saves the adapter and tokenizer to `<output_dir>/final`, and prints the next step.

## 7. What a run writes

`results/<run_name>/`:

| File | Content |
|---|---|
| `train_config.yaml` | the resolved config, overrides included |
| `git_commit.txt` | commit of the code (or `CONFLICTBENCH_REF` if git is unavailable) |
| `pip_freeze.txt` | exact package versions |
| `environment.json` | Python version, platform, start time |
| `dataset_stats.json` | per-split, per-difficulty dataset counts |
| `final_metrics.json` | best checkpoint and its val metric, step count, final val metrics, reward-failure count |
| `log_history.json` | TRL's full log history |

If `hub_repo` is set and `HF_TOKEN` is in the environment, `<output_dir>/final` is uploaded to that Hub repo (created as private). Without a token nothing is pushed.

## 8. Evaluate on the test set (once, at the end)

```bash
python scripts/evaluate.py --model <the base model of your config> --adapter <output_dir>/final \
    --data data/test_v1.jsonl --run-name <run_name>_test
python scripts/make_leaderboard.py
```

This scores every test scenario with greedy decoding and the same prompt, and writes `results/<run_name>_test/summary.json` and `completions.jsonl`. Compare it with the baselines on the same data set in `results/leaderboard.md`. More options (sampling for pass@k, API models): [`results/README.md`](../results/README.md).

## Training Space

[`training_space/`](../training_space/) is the source of a separate Hugging Face Docker Space with a Start button.

- **Reproducible build.** The Dockerfile installs pinned torch packages, clones this repo at the build argument `CONFLICTBENCH_REF`, and installs `requirements-train.txt` from that checkout. `CONFLICTBENCH_REF` must be a git tag or commit SHA; the build stops if it is unset or a branch name (`main`, `master`, `HEAD`). In the Space, set it under Settings → Variables and secrets. To cut a tag for a run: `git tag train-run-1 && git push origin train-run-1`, then set `CONFLICTBENCH_REF=train-run-1`.
- **What it runs.** `train_script.py` loads `configs/grpo_a10g.yaml` from that checkout and calls the same `training.train_grpo.train`. The settings table in the UI comes from constants in `train_script.py`; the run, and `tests/test_training_space_lock.py`, refuse to go ahead if they differ from the YAML.
- **Cost lock.** The Start button works only with the password in the Space secret `TRAIN_PASSWORD`; without that secret, training is disabled. Also keep the Space private or paused when not in use (a manual setting on huggingface.co).
- **Hub upload.** Optional: set `HF_REPO_ID` (and the `HF_TOKEN` secret) to push the adapter.

## Local Docker GPU run (Windows PowerShell)

Docker Desktop must use its Linux engine with NVIDIA GPU support. The local runtime installs the same
pinned stack as the training Space and mounts your current checkout, including uncommitted changes.
The build context contains only `requirements-train.txt`; it does not copy local credentials or datasets
into the image. Model downloads are retained in a named Docker volume.

```powershell
docker build -f docker/training/Dockerfile -t conflictbench-training:local .

$repoPath = (Get-Location).Path
docker run --rm --gpus all --mount "type=bind,source=$repoPath,target=/workspace" --mount type=volume,source=conflictbench-hf-cache,target=/cache/huggingface conflictbench-training:local python -m training.train_grpo --config configs/grpo_smoke.yaml --dry-run

docker run --rm --gpus all --shm-size 2g --mount "type=bind,source=$repoPath,target=/workspace" --mount type=volume,source=conflictbench-hf-cache,target=/cache/huggingface conflictbench-training:local
```

The last command defaults to the 10-step smoke config. It writes checkpoints to
`conflictbench-grpo-output/grpo_smoke/` and logs and metadata to `results/grpo_smoke/` on the host.
There are no published ports, W&B reporting or automatic Hub uploads. The first build downloads several
GB of CUDA and training dependencies. Passing the smoke test validates the pipeline, not model quality.

### 3B preflight on the RTX 4060

Set the repository path explicitly so a fresh PowerShell window mounts the correct folder.
Replace `C:\path\to\conflictbench` with your checkout path. The Docker arguments reuse the model cache.

```powershell
$repoPath = 'C:\path\to\conflictbench'
$cbDocker = @("run", "--rm", "--gpus", "all", "--shm-size", "2g", "--mount", "type=bind,source=$repoPath,target=/workspace", "--mount", "type=volume,source=conflictbench-hf-cache,target=/cache/huggingface", "--workdir", "/workspace", "conflictbench-training:local")
```

Check that the 3B preset retains its training and validation prompts.

```powershell
docker @cbDocker python -m training.train_grpo --config configs/grpo_4060.yaml --dry-run
```

Then sample the 4-bit base model twice per scenario on a separate set of six generated validation
scenarios. This diagnostic spans difficulties 1–3. The training preset itself uses difficulty 1.
Outputs go under ignored `dist/` so they stay outside the held-out leaderboard.

```powershell
docker @cbDocker python scripts/evaluate.py --model unsloth/Qwen2.5-3B-Instruct-bnb-4bit --generate 6 --split val --seed 20261205 --samples 2 --temperature 0.9 --max-prompt-tokens 3072 --max-new-tokens 1024 --run-name qwen3b_preflight --out-dir dist/3b-preflight
```

Review `dist/3b-preflight/qwen3b_preflight/summary.json` and `completions.jsonl` for complete JSON,
nonzero scores and differences within each pair of answers. The [first local run](LUNA_PROGRESS.md#rtx-4060-3b-preflight-r1)
produced different scores in all six pairs. Both format failures occurred at difficulty 3.

### 3B training pilot on the RTX 4060

In the same PowerShell session, use the 4060 preset for two optimizer steps. Keep its four
generations per prompt and 1,024-token completion cap. Use four validation scenarios, log each
step and save a checkpoint at step 2. Set warmup to zero because the preset's warmup lasts 12 steps.

```powershell
docker @cbDocker python -m training.train_grpo --config configs/grpo_4060.yaml --max-steps 2 --run-name grpo_4060_pilot --output-dir conflictbench-grpo-output/grpo_4060_pilot --set results_dir=dist/3b-pilot --set val_size=4 --set warmup_steps=0 --set logging_steps=1 --set eval_steps=2 --set save_steps=2
```

Look for `global_step: 2`, `reward_errors_total: 0` and the validation metrics in
`dist/3b-pilot/grpo_4060_pilot/final_metrics.json`. Review `log_history.json` in the same directory
for reward variation and clipped generations. The checkpoint and final adapter are under
`conflictbench-grpo-output/grpo_4060_pilot/`. This pilot checks training memory and the save path.
Model improvement requires a trained-versus-base evaluation.

### 20-step 3B training trial

The two-step pilot took about 10 minutes, including two validation passes. Run a fresh 20-step
trial to measure training behavior over more prompts before committing to a two-epoch run. This
keeps four generations per prompt and uses two warmup steps. It evaluates on four difficulty-1
scenarios and saves checkpoints at steps 10 and 20, then runs final validation. Outputs are separate
from the pilot. Budget roughly 30–45 minutes on the same RTX 4060 based on the pilot's step and
validation times. Longer completions can extend that estimate.

```powershell
docker @cbDocker python -m training.train_grpo --config configs/grpo_4060.yaml --max-steps 20 --run-name grpo_4060_trial20 --output-dir conflictbench-grpo-output/grpo_4060_trial20 --set results_dir=dist/3b-trial --set val_size=4 --set warmup_steps=2 --set logging_steps=1 --set eval_steps=10 --set save_steps=10
```

Review `dist/3b-trial/grpo_4060_trial20/final_metrics.json` and `log_history.json` for completed
steps, reward variation, clipping, reward errors and checkpoint selection. The final validation
pass starts after the progress bar reaches 20/20. Wait for the `saved adapter` line before running
inference on the same GPU.

### Compare the 3B base model and trial adapter

Use the source at `ff4bd77`, the trial's Git commit. Later checkouts default to v3, while the
trial trained on v2. If `dist/trial20-v2-ff4bd77` is missing, create it from the repository root.

```powershell
New-Item -ItemType Directory -Force -Path dist | Out-Null
git archive --format=tar --output=dist/trial20-v2-ff4bd77.tar ff4bd77
New-Item -ItemType Directory -Path dist/trial20-v2-ff4bd77
tar -xf dist/trial20-v2-ff4bd77.tar -C dist/trial20-v2-ff4bd77
```

Set `$repoPath` as in the [3B preflight](#3b-preflight-on-the-rtx-4060), then mount the archived
source separately at `/evaluation` and keep `/workspace` for local model artifacts and outputs.

```powershell
$cbCompareDocker = @("run", "--rm", "--gpus", "all", "--shm-size", "2g", "--mount", "type=bind,source=$repoPath,target=/workspace", "--mount", "type=bind,source=$repoPath\dist\trial20-v2-ff4bd77,target=/evaluation,readonly", "--mount", "type=volume,source=conflictbench-hf-cache,target=/cache/huggingface", "--workdir", "/workspace", "conflictbench-training:local")
```

Run the commands below in order. Both generate the same 24 v2 validation scenarios from a seed distinct from the trainer's
validation seed, with eight per difficulty. Each model gives one greedy answer per prompt. Both
arms use the same 4-bit base, prompt cap and completion cap. The final adapter contains the weights
from `checkpoint-20`, which had the highest scheduled validation reward in the trial.

```powershell
docker @cbCompareDocker python /evaluation/scripts/evaluate.py --model unsloth/Qwen2.5-3B-Instruct-bnb-4bit --generate 24 --split val --seed 20261207 --samples 1 --max-prompt-tokens 3072 --max-new-tokens 1024 --run-name trial20_base --out-dir dist/3b-trial-comparison-v2
```

```powershell
docker @cbCompareDocker python /evaluation/scripts/evaluate.py --model unsloth/Qwen2.5-3B-Instruct-bnb-4bit --adapter conflictbench-grpo-output/grpo_4060_trial20/final --generate 24 --split val --seed 20261207 --samples 1 --max-prompt-tokens 3072 --max-new-tokens 1024 --run-name trial20_adapter --out-dir dist/3b-trial-comparison-v2
```

Check that both `summary.json` files report `task_version: v2` and matching `data_sha256` and
`scored_selection_sha256`. The source archive has no Git metadata. Its version is recorded by the
commit used to create it and by the evaluator's scorer and prompt hashes.
Match `completions.jsonl` rows by scenario ID to measure the adapter-minus-base difference overall
and by difficulty. Inspect parse failures and final-state accuracy before deciding whether to
train longer. Reserve `data/test_v1.jsonl` for the final evaluation.
