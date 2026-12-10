# Resumable single-step evaluation

**Goal:** Phase 12: preserve completed evaluation work through failures and permit explicit compatible continuation without overwriting existing results.

**Design:** Use a durable per-scenario journal in each new run directory. Each newline-terminated frame records all samples for one scenario (or its prompt-length skip) and optional strategy RNG state. Flush and fsync each frame before advancing. Keep identity/status metadata and final completion/summary files atomic. `--resume` validates the identity and recovers the complete journal prefix; a partial final line is discarded. Refuse accidental reuse of existing legacy or new results. A process-level advisory lock prevents simultaneous writers.

**Alternatives:** Periodic full-file rewrites can lose a batch and are expensive. An external database adds deployment overhead for a local file-based evaluation harness. A per-scenario journal fits the existing artifact contract with explicit recovery.

**Compatibility:** Existing completions/summary format stays consumable, with added run status. Historical results are read-only. Scripted random baselines resume their stored Python RNG state; model/API sampling may consume different RNG on restart and is documented as continuation, not bit-identical replay. A backend exception stops the run with a safe error type and preserves completed frames. Incomplete runs do not receive a leaderboard summary.

**Constraints:** Harsh executes every test/model command. Do not run tests, evaluations, training, image builds or downloads. No merges or HF publication. Preserve unrelated `.claude/` content.

## Implementation checklist

- [x] Write regression tests first (leave unexecuted): crash/restart, skipped prompts, incompatible identity, accidental overwrite, truncated frame, duplicate/out-of-order frame rejection, random-strategy continuation and concurrent lock refusal.
- [x] Add focused `scripts/evaluation_journal.py`: identity, lock, atomic metadata, frame validation and recovery.
- [x] Integrate journaling and `--resume` into `scripts/evaluate.py`; keep final artifact output and summary statistics compatible.
- [x] Add strategy RNG save/restore hooks in `scripts/backends.py`.
- [x] Obtain read-only code review of this batch and the previous integrity changes; handle concrete findings without executing tests. Important/Minor findings addressed; no independent post-fix approval claimed.
- [x] Update phase tracker, docs and exact manual verification commands; commit and push source batch `dc2935e` to `origin/feat/future-scope`, with verification pending.

## Review focus

- Complete frames must never be recomputed or duplicated on resume.
- Every completed frame includes all expected samples or an explicit skip.
- Data/scorer/prompt/backend/selection changes must reject resume before any inference call.
- Error metadata must not record exception text, API keys or headers.
- A completed result must survive accidental reruns, incompatible resumes and competing writers.
- Locks must release on exceptions and process termination; stale lock files must not block new writers.

## Execution record

- Starting point: `129ed5e`, current source checkout otherwise unchanged except unrelated `.claude/`.
- User asked to start remaining tasks; original user-run testing restriction remains in force.
- This batch implements reliability independently of missing GPU evidence. Package migration and experimental task-semantic changes remain separately tracked.
- Review corrections: authoritative journal-completion marker for ranking; model seed identity; preserve initial scorer fingerprint; unique generation temp files; validate scoring/difficulty/checkpoint frames; count abandoned attempts separately; reject training dot run names and pathological decimal difficulty keys. Regression cases were written but not run.
