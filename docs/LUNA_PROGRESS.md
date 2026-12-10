# ConflictBench phase progress

Updated 7 December 2026. This is the live execution ledger for [the detailed phase plan](../LUNA_HANDOFF.md).

**Execution owner:** the agent implements and reviews code. Harsh runs tests, experiments and GPU commands.

## 7 December 2026: Claude takes over; 20-step 3B trial; phases 6–9 merged

Claude now owns the project end to end, including running the GPU commands on the RTX 4060.

**20-step 3B trial** (commit `ff4bd77`; command from TRAINING_GUIDE.md "20-step 3B training trial"):
it finished with exit code 0 and no reward errors. Training took about 35 minutes. Mean training reward
by step went 0.055, 0.117, 0.089, 0.168, 0.154, 0.101, 0.054, 0.086, 0.086, 0.156, 0.096, 0.183, 0.101,
0.033, 0.248, 0.140, 0.082, 0.119, 0.095, 0.135. That is noisy with no clear upward trend.
Validation reward was 0.094 at step 10 and 0.107 at step 20 (the best checkpoint is step 20). A
separate final validation pass gave 0.146 with 12.5% clipped, because sampling makes it differ.
Each validation pass used only 4 scenarios, so these numbers cannot show improvement. The 3B
preflight base model scored 0.129 on different scenarios, so it is not comparable.
Evidence is in `dist/3b-trial/grpo_4060_trial20/` and `conflictbench-grpo-output/grpo_4060_trial20/` (both ignored).

**Phases 6–9** (variety, spoofed authority, org charts, escalation) are merged from the generator
branch. The v3 contract keeps test_v1 and all saved results byte-identical, and `tests/test_v1_parity.py` checks this.

**Next:** the 48-scenario check showed no gain, so change the training setup before running longer.
The proposal is a short supervised warm-start on resolver-generated answers (train split only), then GRPO. Then generate test_v2,
save results for the new strategies, and continue with packaging and the write-up.

## RTX 4060 smoke run (R0–R1)

On 5 December 2026, Harsh built `conflictbench-training:local`, confirmed Docker could see the
RTX 4060 Laptop GPU (8188 MiB reported), and completed the 0.5B smoke preset at `24f7fc4`.
The Docker build passed its dependency check. The tokenizer kept 20 training and 4 validation
scenarios with zero drops. The longest prompt used 1,283 of the allowed 1,792 tokens.

The trainer reached step 10, saved checkpoints at steps 5 and 10, selected checkpoint 5 with
validation reward 0.047, and saved the final adapter. The trainer reported 312 seconds for training
including scheduled validation. Final validation after checkpoint selection took another 51 seconds.
The final sampled validation reward was 0.020575, with 37.5% of completions clipped and zero reward
errors. Eight of ten training steps had zero reward variation. This verifies the training and
checkpoint path. Model improvement and resume after interruption still need evidence.

Local evidence is in `results/grpo_smoke/` (`final_metrics.json`, `log_history.json`,
`dataset_stats.json`, `train_config.yaml`, `environment.json`, `git_commit.txt`, `pip_freeze.txt`)
and `conflictbench-grpo-output/grpo_smoke/final/`. The runtime used PyTorch 2.10.0+cu128,
TRL 1.13.0, Transformers 4.57.6 and Unsloth 2026.10.6. The build reported manifest-list digest
`sha256:f2aef73dcf824d298f2e2789a7b698c761c95a43cf97d01b7c56a384c38fd3c4`.

## RTX 4060 3B preflight (R1)

At `48e1ec9`, the tokenizer kept all 120 training and 20 validation scenarios from `grpo_4060.yaml`.
The longest prompts used 1,401 and 1,332 tokens respectively, against a 3,072-token cap.

The 4-bit 3B base model generated 12 answers on six validation scenarios across difficulties 1–3.
Mean composite was 0.1289 (95% bootstrap CI 0.0877–0.1737). Ten answers passed the format check and
no prompts were skipped. All six scenario pairs differed in composite score, including both
difficulty-1 pairs. Both format failures were on difficulty 3. One answer ended mid-ID after
repetition and the other included an invalid JSON placeholder. None reached the exact final state.
The evaluator finished despite the optional C++ extension and `torch_dtype` warnings.

Local evidence is in `dist/3b-preflight/qwen3b_preflight/summary.json` and `completions.jsonl` in
the same run directory.

## RTX 4060 3B training pilot (R1)

At `6528538`, Harsh completed both optimizer steps in Docker with four generations per prompt
and four difficulty-1 validation scenarios. The run scored 40 completions with zero reward
errors. Both training groups had nonzero reward variance and zero clipped completions. Mean
training rewards were 0.0549 and 0.1170 on different prompts.

Step 2 validation reward was 0.1094 with 18.75% of completions clipped. The final validation
pass returned 0.1043 with 6.25% clipped. Training including scheduled validation took 361 seconds.
Final validation took 204 seconds, and the command took about 10 minutes including startup.
The final adapter weights matched `checkpoint-2` by SHA-256. Local evidence is in
`dist/3b-pilot/grpo_4060_pilot/` and `conflictbench-grpo-output/grpo_4060_pilot/`.

The pilot verifies that this 3B training configuration fits on the 8 GB GPU for the observed steps.
Interrupted resume and model quality remain open.

## RTX 4060 20-step 3B trial (R3)

On 7 December 2026 at `ff4bd77`, Harsh completed 20 GRPO steps. All 20 training groups had
nonzero reward variance. Nine of 80 training completions hit the generation cap and the reward
scorer recorded zero errors. The trainer took about 31 minutes including scheduled validation.

The selected checkpoint was step 20 with scheduled validation reward 0.1066, compared with
0.0936 at step 10. Final sampled validation took another 268 seconds and returned 0.1455, with
12.5% of completions clipped. The final adapter weights match checkpoint 20 by SHA-256, the
run scored 128 completions with zero reward errors, and the command exited with code 0.
Local evidence is in `dist/3b-trial/grpo_4060_trial20/` and
`conflictbench-grpo-output/grpo_4060_trial20/`.

## Paired v2 validation comparison (R3)

The 4-bit base model and the step-20 adapter each answered the same 24 generated v2 validation
scenarios with greedy decoding, eight per difficulty. Both runs completed with zero skipped prompts.
The dataset, scored selection, scorer and protocol hashes matched. The evaluator was pinned to
the training commit `ff4bd77`. See the [reproduction commands](TRAINING_GUIDE.md#compare-the-3b-base-model-and-trial-adapter).

| Metric | Base | Step-20 adapter |
| --- | ---: | ---: |
| Mean composite | 0.0850 | 0.1200 |
| Difficulty 1 composite | 0.1178 | 0.1471 |
| Difficulty 2 composite | 0.0825 | 0.0947 |
| Difficulty 3 composite | 0.0547 | 0.1181 |
| Format failures | 10/24 | 5/24 |
| Mean final-state rubric | 0.1889 | 0.2626 |
| Exact final states | 0/24 | 0/24 |

The mean paired composite difference was +0.0349 (95% paired bootstrap interval −0.0102 to
+0.0751, 1,000 resamples, seed 0). The adapter won 11 pairs, tied 7 and lost 6. Seven answers
began passing the format check and two began failing it. Those nine changes accounted for about
90% of the net score gain. Across the 12 pairs where both answers passed the format check, the
mean paired difference was +0.0071. This small validation run leaves the overall gain uncertain
and shows no exact solves. The fixed test set remains unused for this comparison.

Local evidence is in `dist/3b-trial-comparison-v2/` under `trial20_base/` and `trial20_adapter/`.

### Larger paired check: 48 scenarios (R3)

The comparison was repeated on 48 new v2 validation scenarios (`gen_val_n48_seed20261208`,
16 per difficulty, greedy decoding). The base and adapter runs have identical data and selection
hashes. **The 24-scenario gain did not hold up:**

| Metric | Base | Step-20 adapter |
| --- | ---: | ---: |
| Mean composite (95% CI) | 0.1010 (0.0786–0.1233) | 0.0941 (0.0715–0.1178) |
| Format failures | 31.3% | 37.5% |
| Mean final-state rubric | 0.2245 | 0.2057 |
| Exact final states | 0/48 | 0/48 |

The mean paired difference was −0.0069 (95% paired bootstrap −0.0363 to +0.0225, seed 0). The adapter
won 13 pairs, tied 20 and lost 15. On the 24 pairs where both answers passed the format check, the
difference was +0.0005. **Conclusion: 20 GRPO steps did not measurably improve the model.** The earlier
+0.035 came from small-sample noise, mostly in format pass/fail changes. Training longer with the
same setup is not justified yet. The reward is too sparse for the base model: it solves nothing exactly
and fails the format check about a third of the time.

Evidence: `dist/3b-trial-comparison-v2-48/trial20_base_48/` and `trial20_adapter_48/`.

### Supervised warm-start (SFT) result (R3)

SFT ran on 7 December at `b150a6b` (`configs/sft_4060.yaml`): 800 resolver-written answers from
the train split, 100 steps, loss on assistant tokens only. It finished with exit code 0. Training
loss went 0.41 → 0.09 and validation loss 0.118 → 0.085 (best checkpoint: step 100). Evidence is in
`dist/sft/sft_4060/` and the adapter in `conflictbench-grpo-output/sft_4060/final`.

On the same 48 validation scenarios, scored with the same pinned `ff4bd77` evaluator (identical data
and selection hashes, greedy decoding):

| Metric | Base | GRPO 20 steps | SFT |
| --- | ---: | ---: | ---: |
| Mean composite (95% CI) | 0.101 (0.079–0.123) | 0.094 (0.072–0.118) | **0.229 (0.209–0.253)** |
| Format failures | 31.3% | 37.5% | **0%** |
| Mean final-state rubric | 0.225 | 0.206 | **0.487** |
| Exact final states | 0/48 | 0/48 | 0/48 |

Paired SFT minus base was +0.128 (95% paired bootstrap +0.101 to +0.156). SFT won 45 of 48 pairs,
with gains at every difficulty (+0.126 / +0.107 / +0.152).

**Limit:** SFT learned the answer's format and shape but not conflict detection. It lists about
the right number of conflicts (4.1 vs 4.0 per scenario) with valid IDs, but only 4 of 192 predicted
pairs are real conflicts. Its reasoning sentences copy the training style ("dated later…") without
the underlying check. The conflict-identification and no-contradictions rubrics stay near 0
(0.021 and 0.016). The gain comes from the final-state rubric.

**Next:** GRPO starting from the SFT adapter. The reward now varies between samples, because format is solved and the
final-state rubric is partly right, so GRPO has a signal to improve conflict detection.
The 20-step run uses `beta=0` (with LoRA, TRL's KL reference is the base model, not SFT).

### GRPO from the SFT adapter: 20 steps (R3)

The run used `configs/grpo_4060.yaml` with `--max-steps 20 --set init_adapter=conflictbench-grpo-output/sft_4060/final --set beta=0.0`.
It finished with exit code 0 and no reward errors. Training took 13 minutes. Every step had reward variance
(`frac_reward_zero_std=0`), and no completion was clipped. Training reward stayed flat (about 0.25 in steps 2–10,
about 0.23 in steps 11–20), and 4-scenario validation was 0.236 at step 10 and 0.229 at step 20.

On the same 48 scenarios (same pinned evaluator and hashes, greedy):

| Model | Composite (95% CI) | Format fail | Final state | Conflict ID | No contradictions | D1 / D2 / D3 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Base | 0.101 (0.079–0.123) | 31.3% | 0.225 | 0.000 | 0.000 | 0.137 / 0.114 / 0.052 |
| GRPO 20 (from base) | 0.094 (0.072–0.118) | 37.5% | 0.206 | 0.005 | 0.000 | 0.133 / 0.084 / 0.065 |
| SFT | 0.229 (0.209–0.253) | 0% | 0.487 | 0.021 | 0.016 | 0.263 / 0.221 / 0.204 |
| SFT + GRPO 20 | 0.225 (0.206–0.248) | 0% | 0.473 | 0.021 | 0.024 | 0.250 / 0.218 / 0.208 |

SFT+GRPO minus SFT was −0.004 (paired 95% CI −0.015 to +0.007; 13 wins, 16 ties, 19 losses), so GRPO did not
change the SFT model. SFT+GRPO minus base was +0.124 (CI +0.095 to +0.154; 41/0/7).

**Conclusion:** the gain comes from SFT. A short GRPO run neither helps nor harms. The real bottleneck is
**conflict detection**: every model scores about 0.02 on conflict identification, because the model can't tell
which instructions are about the same topic and scope. More RL steps with the same setup are unlikely to fix this.

**Next (proposed):** teach detection explicitly. Make the SFT answer start with a short worked step (group
instruction IDs by topic and scope, then mark the clashing groups), followed by the JSON. The verifier reads the
last JSON object, so the worked step does not affect scoring. Use more SFT data (2,000–3,000 scenarios, 2 epochs),
then re-run the 48-scenario check.

### Step-by-step SFT: the detection bottleneck fixed (R3)

**Training** (8 December, commit `5efd424`, `configs/sft_4060_stepwise.yaml`, run offline with `HF_HUB_OFFLINE=1`):
- Each answer writes out its working (topics → clashes → winners) and then the exact JSON.
- 2,400 train / 60 val scenarios, 2 epochs, 600 steps, 3 h 39 min, exit code 0.
- The dry run dropped no records; the longest sequence was about 4,100 tokens.
- Training loss went 0.744 → 0.007. Validation loss went 0.076 → 0.0138, best at step 400; it was flat after that, with slight overfitting.
- The adapter is in `conflictbench-grpo-output/sft_4060_stepwise/final`.

**Evaluation:** the same 48 scenarios, the pinned `ff4bd77` evaluator, identical data and selection hashes, greedy decoding,
`--max-new-tokens 2048`. Every answer reached `Final answer:`, so none were truncated.

| Model | Composite (95% CI) | Format fail | Final state | Conflict ID | No contradictions | D1 / D2 / D3 | Exact solves |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Base | 0.101 (0.079–0.123) | 31.3% | 0.225 | 0.000 | 0.000 | 0.137 / 0.114 / 0.052 | 0 |
| SFT (JSON only) | 0.229 (0.209–0.253) | 0% | 0.487 | 0.021 | 0.016 | 0.263 / 0.221 / 0.204 | 0 |
| SFT + GRPO 20 | 0.225 (0.206–0.248) | 0% | 0.473 | 0.021 | 0.024 | 0.250 / 0.218 / 0.208 | 0 |
| **Step-by-step SFT** | **0.660 (0.611–0.709)** | **0%** | **0.696** | **0.427** | **0.875** | **0.638 / 0.690 / 0.652** | **2** |

Paired differences (95% paired bootstrap, seed 0):
- versus base: +0.559 (+0.512 to +0.608), winning all 48 scenarios;
- versus JSON-only SFT: +0.431 (+0.376 to +0.486), 47 wins and 1 loss;
- versus SFT+GRPO: +0.435 (+0.382 to +0.491), 47 wins and 1 loss.

**Conclusion:** writing out the working fixes conflict detection, which goes from 0.02 to 0.43. Quality no longer drops
with difficulty. Remaining gap: only about 43% of conflicts are identified correctly, and 2 of 48 are solved exactly.

**Caveats:**
- These are validation scenarios, not the fixed held-out test set.
- The scenarios are v2-generated, while SFT trained on v3 train-split phrasings.
- One greedy sample per scenario.

**Next:**
1. GRPO from this adapter. It needs a completion limit of about 2,048 tokens, which is tight on 8 GB.
2. Or a larger or longer step-by-step SFT.
3. Then the one-time held-out `data/test_v1.jsonl` evaluation of the best adapter.

Evidence: `dist/sft/sft_4060_stepwise/`, `dist/3b-trial-comparison-v2-48/sft_stepwise_48/`.

### GRPO from the step-by-step adapter: 60 steps (R3)

The run used `configs/grpo_4060_stepwise.yaml` (commit after `8f3505b`, offline):
- init from `sft_4060_stepwise/final`, difficulty 1–2, completions up to 1,536 tokens;
- lr 1e-5, beta 0, 60 steps (1 prompt × 4 generations per step);
- about 1 h 15 min, exit code 0, no clipped completions.

It fit in 8 GB, using about 3.5 GB during generation.

| Window | Mean training reward | Conflict-ID reward |
| --- | ---: | ---: |
| Steps 1–20 | 0.709 | 0.469 |
| Steps 21–40 | 0.635 | 0.373 |
| Steps 41–60 | 0.704 | 0.473 |

Validation reward (4 scenarios) was 0.506 at step 20, 0.604 at step 40 and 0.681 at step 60. The final
validation pass gave 0.569; it is sampled, so it varies run to run.

**The pre-agreed gate was not met:** the last 20 steps had to beat the first 20 by ≥ 0.02 and the final
validation had to be ≥ 0.62. The change was −0.005 and the final validation was 0.569. The 48-scenario
test was therefore not run, and Harsh's decision is awaited. Gate output: `dist/3b-grpo-stepwise/gate.txt`.

**Reading:** this is the second GRPO run that leaves an SFT model unchanged. On this 8 GB setup
(1 prompt per step, 4 samples), the reward signal per step is too noisy for 60 steps to move the policy.
SFT data quality has been the effective lever.

### Held-out test_v1 result: base vs step-by-step SFT (R3)

Both models were scored on all 600 scenarios of `data/test_v1.jsonl` (`scripts/evaluate.py --resume`,
greedy, max 2,048 new tokens, max 3,072 prompt tokens, code at `69e1f56`, scorer `49b71fac…`).
The runs were interrupted once by a planned Windows Update restart on 10 Dec. They were also stopped
each day from 11:55 to 13:15 IST, which kept the GPU free for another project. Each time, the run resumed from
its journal. Results: `results/qwen3b_sft_stepwise__test_v1/`, `results/qwen3b_base__test_v1/`.

| Run | Composite | 95% CI | D1 | D2 | D3 | Parse fail |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Base Qwen2.5-3B-Instruct (4-bit) | 0.106 | 0.099–0.114 | 0.152 | 0.099 | 0.068 | 0.323 |
| Step-by-step SFT adapter | **0.682** | 0.672–0.696 | 0.695 | 0.691 | 0.662 | 0.000 |

Paired difference (SFT − base, same 600 scenarios): **+0.576** (bootstrap 95% CI 0.562–0.589); SFT is
higher on 597 of 600 scenarios. Reference rows on the same data: `latest_wins` 0.730, `oracle_lookup`
0.808, `keyword_restrictive_v2` 0.669, `follow_all` 0.189. **SFT does not beat the `latest_wins`
heuristic.** The base model fails mainly on format (32% unparseable) and on finding conflicts (0.013).

**Weak spot (from the SFT completions):** conflicting pairs are found well (precision 0.94, recall 0.92).
The winner of each clash, however, is right only about half the time for every method: tier 0.51,
time 0.50, delegation 0.50, rule 0.46. test_v1 has no escalation cases, so the model never escalating is correct.
The v1 step-by-step target names the winner first and justifies it afterwards. The model learned that
form without the rank lookup behind it.

**Provenance note:** both summaries record `git_dirty: true`. Inside the container, git reports CRLF-only
differences, because the host uses `core.autocrlf=true`. The evaluated code equals `69e1f56`. The dirty
check should be fixed to ignore line-ending-only changes.

**Prepared, not trained:** `target_style: stepwise_v2` (evidence first, winner last), plus contrast "twin"
scenarios with one fact swapped so the winner flips (`training/contrast.py`) and per-clash drills. The config is
`configs/sft_4060_stepwise_v2.yaml`. The dry run produced 1,600 scenarios, 948 twins and 1,600 drills, with 0 dropped, about 1,037
optimiser steps and about 5 h. Plan: first a 48-scenario validation with `--max-new-tokens 2560`. A new
test_v1 run follows only if that validation beats 0.730. Training waits for Harsh's go-ahead.

## User verification and test correction

Harsh reported **630 passed, 1 skipped, and 1 warning in 27.52 seconds** from
`pytest -q --tb=short` after updating to `ccb22f8`. The run includes the corrected
`test_wait_until_end_applies_nothing_until_the_final_turn` and the relative Markdown link check
in `tests/test_docs.py`. The skip is the legacy inline prompt check. The warning is a pytest
deprecation from the installed AnyIO plugin.

The previous run at `4d4dd11` had one failure because the test blocked `ground_truth()` during
the environment's terminal diagnostics. Commit `ccb22f8` narrowed the restriction to the strategy's
action selection. The manual resume exercise and GPU validation remain open.

The manual resume commands require the repository as the working directory. A new PowerShell window
does not carry over `$cbPython` or `$cbRun`. The block below sets its own working directory and run name,
and invokes the venv Python directly. Keep both evaluation commands in the same window.

## December batch: durable/resumable evaluation (Phase 12)

Starting commit: `129ed5e`. Implementation: [`dc2935e`](https://github.com/Harsh-4210/Conflict_Bench/commit/dc2935e),
pushed to `origin/feat/future-scope`. Plan: [resumable evaluation](superpowers/plans/2026-12-05-resumable-evaluation.md).

| Task | Source status | Verification |
|---|---|---|
| Durable scenario journal and atomic final artifacts | Implemented | Passed in Harsh's CPU run at `4d4dd11` |
| Explicit `--resume`, identity checks and overwrite refusal | Implemented | Passed in Harsh's CPU run at `4d4dd11` |
| Truncated-tail recovery and ordered/sample-complete frame validation | Implemented | Passed in Harsh's CPU run at `4d4dd11` |
| Process lock and scripted RNG continuation | Implemented | Passed in Harsh's CPU run at `4d4dd11` |
| Exclude explicitly incomplete summaries from rankings | Implemented | Passed in Harsh's CPU run at `4d4dd11` |
| Manual resume exercise | Commands corrected for a fresh PowerShell window | Awaiting Harsh's run |
| Source review | Findings addressed in source | Independent post-fix approval pending |
| Commit and push | Source delivered: `dc2935e` | Full CPU suite passed in Harsh's run at `ccb22f8` |

Files: `scripts/evaluation_journal.py`, `scripts/evaluate.py`, `scripts/backends.py`,
`scripts/make_leaderboard.py`, `tests/test_evaluation_resume.py`, result/benchmark docs and phase tracking.

Harsh's verification commands (not executed by the agent):

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_evaluation_resume.py tests/test_evaluate.py tests/test_evaluation_provenance.py tests/test_leaderboard.py tests/test_training_config_boundaries.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/check_links.py
```

After tests, optional manual continuation exercise under ignored `dist/`:

```powershell
Set-Location 'C:\Users\Harsh Jain\Desktop\PROJECTS\conflictbench'
$cbRun = "resume-check-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\.venv\Scripts\python.exe scripts/evaluate.py --strategy random_half --data data/test_v1.jsonl --limit 20 --run-name $cbRun --out-dir dist/resume-check
& .\.venv\Scripts\python.exe scripts/evaluate.py --strategy random_half --data data/test_v1.jsonl --limit 20 --run-name $cbRun --out-dir dist/resume-check --resume
```

To exercise an interruption, interrupt the first command after some frames have been saved and use the
second command to continue. If the first command finishes, the second is expected to return the saved
summary without inference. Preserve the journal/run-state/summary for investigation if anything fails.

Limitations: resumes conservatively require matching runner sources; mutable model names do not prove
identical weights; model/API stochastic continuation is not bit-identical replay; only handled failures
contribute to `failed_attempts`, while `abandoned_attempts` separately counts reacquired running attempts.
Existing saved results and task/reward formulas remain unchanged.

Read-only review found no Critical issues and requested these Important corrections, all now implemented
with regression cases written (unexecuted):

- Require the durable journal-completion marker before leaderboard publication.
- Include the model sampling seed in backend identity.
- Preserve the scorer fingerprint captured at evaluation start.
- Give concurrent dataset generation separate temporary files.
- Validate complete journal scoring/difficulty/sample/checkpoint fields before further inference.
- Track abandoned running attempts separately from handled exceptions.
- Reject training run names `.` and `..` before artifact writes.

The review's Minor numeric difficulty-key conversion issue was also addressed: reject pathological
decimal strings before Python's conversion limit and report ConfigError. This preserves config-error
handling across supported Python versions. No independent post-fix verdict or passing test is claimed.

Delivery evidence: Git reported `129ed5e..dc2935e` pushed to `feat/future-scope`. No tests, model
evaluation, GPU command or image build was executed in this batch. Source delivery does not close
the full phase; verification remains Harsh-owned.

## Previous batch: evaluation integrity

Starting commit: `1efb0fa`. Implementation commit: [`6f6e651`](https://github.com/Harsh-4210/Conflict_Bench/commit/6f6e651).
Pushed to `origin/feat/future-scope`. Plan: [evaluation integrity](superpowers/plans/2026-11-06-evaluation-integrity.md).

| Item | Implementation | Verification | Files / evidence |
|---|---|---|---|
| Phase 0: source inventory | Implemented | Read-only inventory recorded | Feature branch at handoff; unrelated `.claude/` preserved |
| Phase 2: selected-scenario metadata | Implemented | CPU regression passed | `scripts/evaluate.py`, `tests/test_evaluate.py` |
| Phase 4: `wait_until_end` baseline | Implemented | Corrected regression passed | `scripts/evaluate_multistep.py`, `tests/test_multistep_evaluate.py` |
| Phase 12: scorer/task/protocol provenance | Implemented | CPU regressions passed | `scripts/provenance.py`, both evaluators, leaderboard |
| Phase 12: config boundary hardening | Implemented | CPU regressions passed | `training/config.py`, override parsing, `tests/test_training_config_boundaries.py` |
| Phase 11: phase-wise plan | Implemented | Document review pending | `LUNA_HANDOFF.md`: 14 phases, detailed checkboxes and all original blueprint IDs retained |
| Phase 13: evaluation integrity source push | Implemented and pushed | CPU suite passed. Independent final verdict pending. | `6f6e651` and `ccb22f8` |

## Harsh: commands for this batch

Run from the repository root in the CPU environment. These are commands to run manually; they have not been executed by the agent.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_evaluation_provenance.py tests/test_multistep_evaluate.py tests/test_leaderboard.py tests/test_evaluate.py tests/test_training_config_boundaries.py tests/test_training_config.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/check_links.py
```

Optional reference-baseline measurement, after tests pass; writes a new run under ignored `dist/` and does not rewrite committed results:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_multistep.py --strategy wait_until_end --data data/test_v1.jsonl --out-dir dist/manual-evaluation-integrity
.\.venv\Scripts\python.exe scripts/make_leaderboard.py --results-dir dist/manual-evaluation-integrity
```

Expected evidence to supply: pytest summaries/errors; `dist/manual-evaluation-integrity/multistep_wait_until_end/summary.json`; generated leaderboard. For inbox-v1 the structured deferral solver is expected to reach a perfect final state without reverts; that is a regression expectation, not a new measured result.

## Remaining phase states and owners

- Phase 0: Docker build, tokenizer dry run and completed smoke artifacts recorded.
- Phase 1: 0.5B smoke and 3B training pilot verified. Resume after interruption remains open.
- Phase 2: all real-model rows and historical adapter's four-cell study remain pending.
- Phase 3: The 20-step trial and paired v2 validation comparison are complete. A larger comparison, any longer training and the final held-out evaluation remain pending. The local training preset uses difficulty 1.
- Phase 4: timed-action semantics, full trajectories and actual model-agent backend remain pending; adding a baseline alone does not fix deferral.
- Phase 5: package migration remains pending. Keep an explicit integration boundary around changes to installed imports/resources.
- Phase 6: expanded topics/phrasings and topic-held-out protocol remain pending; preserve test_v1.
- Phase 7: spoofing/injection extension remains pending.
- Phase 8: configurable org-chart schema/domain fixtures remain pending.
- Phase 9: genuine ambiguity and meaningful escalation remain pending.
- Phase 10: fresh private set and live publication remain pending; publication requires authorization.
- Phase 11: public README/architecture/demo/write-up updates await implementation and measurement evidence.
- Phase 12: CPU verification passed for single-step resume, provenance and config validation. Manual resume, richer model and hierarchy revisions, multi-step resumption and packaging CI remain open.
- Phase 13: source changes are on the feature branch and the CPU suite passed at `ccb22f8`. Independent post-fix approval and release remain open.

## Decisions and limitations

- User-owned test execution supersedes the skills' automatic test-running workflow. Tests were written before implementation but no RED/GREEN result is claimed.
- Existing task/scorer semantics and saved results remain unchanged. Provenance groups conservatively separate historical unversioned results from newly fingerprinted results.
- Scorer fingerprints hash source files; even a comment-only source edit creates a different group. This conservative separation avoids assuming semantic equivalence without evidence.
- Protocol identity includes multi-step episode seeds/settings and scenario selection; the raw dataset hash remains a real hash. It does not yet attest to every model/hierarchy revision.
- Actually scored scenario IDs have a separate fingerprint, so equal skip counts on different cases do not create a shared ranking. Multi-step scorer fingerprints include `resolver.py` as well as environment/state/scoring code.
- Files and CLI overrides share the safe duplicate-detecting YAML parser. Invalid timestamps are normalized to configuration errors. Empty/null root documents are rejected; an explicit `{}` mapping remains the way to request defaults.
- The deferral solver is privileged because it uses known structured fields. It is a diagnostic reference strategy, not a language-model result.
- Do not begin invasive packaging/task-semantic changes inside this batch while its integration checks await execution. Continue those as separately tracked phase changes.

## Commit and review record

An independent read-only review identified missing strict CLI YAML parsing, missing resolver provenance,
different skipped-case subsets sharing a ranking, and invalid timestamp/null-document boundary handling.
All four were addressed with source changes and additional unexecuted regression cases. The reviewer
reached its usage limit before a final verdict; no independent approval is claimed. The implementation
received an additional source/diff self-review, with no execution. Commit `6f6e651` was pushed successfully
to `feat/future-scope` (Git reported remote update `1efb0fa..6f6e651`). This closes source delivery for
this batch. Harsh subsequently verified the CPU suite at `ccb22f8`. Independent final approval and
the release phase remain open.
