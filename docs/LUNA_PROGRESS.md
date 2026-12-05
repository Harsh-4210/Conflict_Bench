# ConflictBench phase progress

Updated 5 December 2026. This is the live execution ledger for [the detailed phase plan](../LUNA_HANDOFF.md).

**Execution owner:** the agent implements and reviews code. Harsh runs tests, experiments and GPU commands.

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

- Phase 0: waiting for Harsh's new runtime artifacts; do not repeat his work.
- Phase 1: awaiting Harsh's Docker build, tokenizer filtering and GPU smoke/resume/checkpoint evidence.
- Phase 2: all real-model rows and historical adapter's four-cell study remain pending.
- Phase 3: full 3B training/comparison remains pending; L1-only coverage must be labeled.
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
