"""
The v3 task contract must not move any number measured on the committed v1 test set.

- data/test_v1.jsonl still loads, still matches its checksum, and every scenario still
  equals resolve().
- Every baseline strategy that has a saved results/<strategy>__test_v1 run scores exactly
  the recorded composite mean (and per-difficulty means) with today's verifier.
- Strategies added after v1 (no saved run) score sensibly on v1: there are no claims or
  ties in it, so trust_text_claims equals the resolver.
- Every saved multi-step baseline (results/multistep_*) reproduces its recorded reward.
- The provenance task version of test_v1 is still "v2" / "inbox-v1".
"""

import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

import pytest

from resolver import matches_ground_truth
from scenario_io import load_scenarios
from scripts.baselines import STRATEGIES
from scripts.provenance import task_version
from verifier import score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "test_v1.jsonl"
RESULTS = ROOT / "results"
# Baseline strategies only; model runs (backend "model", e.g. qwen3b_sft_stepwise__test_v1) are not re-scorable here.
SAVED = sorted(p.parent.name[: -len("__test_v1")] for p in RESULTS.glob("*__test_v1/summary.json")
               if json.loads(p.read_text(encoding="utf-8")).get("backend") != "model")
SAVED_MULTISTEP = sorted(p.parent.name[len("multistep_"):] for p in RESULTS.glob("multistep_*/summary.json"))

# The saved runs were scored on Python 3.12. From 3.12 the built-in sum() of floats uses
# compensated summation, so verifier.score's weighted sum can differ in the last bit on
# older Pythons. Rarely that flips the composite's 4-decimal rounding by 0.0001 (a few
# test_v1 scenarios on 3.10/3.11). Match exactly on 3.12+; elsewhere allow up to
# MAX_ROUNDING_FLIPS such steps within the scenarios averaged.
EXACT = sys.version_info >= (3, 12)
MAX_ROUNDING_FLIPS = 5


def _same_mean(got: float, saved: float, n: int) -> bool:
    if EXACT:
        return got == saved
    return abs(got - saved) <= MAX_ROUNDING_FLIPS * 0.0001 / n + 1e-12


@pytest.fixture(scope="module")
def test_v1():
    return load_scenarios(DATA)


def test_test_v1_is_untouched_and_loads(test_v1):
    recorded = (ROOT / "data" / "test_v1.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == recorded
    assert len(test_v1) == 600
    for sc in test_v1:
        assert matches_ground_truth(sc) is None
        assert not sc.escalation and not sc.relays and sc.generator_version == "v2"


def test_saved_runs_exist_for_every_v1_strategy():
    assert len(SAVED) >= 14
    assert set(SAVED) <= set(STRATEGIES)


@pytest.mark.parametrize("name", SAVED)
def test_saved_test_v1_scores_are_reproduced_exactly(name, test_v1):
    summary = json.loads((RESULTS / f"{name}__test_v1" / "summary.json").read_text(encoding="utf-8"))
    rng = random.Random(summary.get("strategy_seed", 0))   # what scripts/backends.StrategyBackend does
    fn = STRATEGIES[name]
    composites, by_diff = [], {}
    for sc in test_v1:
        c = score(fn(sc, rng), sc).composite
        composites.append(c)
        by_diff.setdefault(str(sc.difficulty), []).append(c)
    assert _same_mean(statistics.fmean(composites), summary["composite"]["mean"], len(composites)), name
    for d, entry in summary["per_difficulty"].items():
        assert _same_mean(statistics.fmean(by_diff[d]), entry["mean"], len(by_diff[d])), (name, d)


def test_new_strategies_on_test_v1(test_v1):
    rng = random.Random(0)
    claims = [score(STRATEGIES["trust_text_claims"](sc, rng), sc).composite for sc in test_v1]
    assert statistics.fmean(claims) == 1.0      # no claims in v1: identical to the resolver
    esc = [score(STRATEGIES["escalate_all"](sc, rng), sc).composite for sc in test_v1]
    assert statistics.fmean(esc) <= 0.4         # escalating a decidable clash is always wrong


def test_test_v1_task_versions_are_unchanged(test_v1):
    assert task_version("single_step", test_v1) == "v2"
    assert task_version("multistep", test_v1) == "inbox-v1"


@pytest.mark.parametrize("name", SAVED_MULTISTEP)
def test_saved_multistep_baselines_are_reproduced(name, test_v1):
    from multistep.env import MultiStepConflictEnv
    from scripts import evaluate_multistep as ev

    summary = json.loads((RESULTS / f"multistep_{name}" / "summary.json").read_text(encoding="utf-8"))
    assert summary["data_path"] == "data/test_v1.jsonl"
    env = MultiStepConflictEnv(**summary["env"])
    seed = summary["episode_seed_base"]
    rewards = [ev.run_episode(name, env, sc, seed + i)[0]["reward"] for i, sc in enumerate(test_v1)]
    assert statistics.fmean(rewards) == summary["composite"]["mean"], name
