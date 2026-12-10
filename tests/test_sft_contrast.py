"""stepwise_v2 targets, twin scenarios and who-wins drills (training/contrast.py, training/sft.py)."""
import random

import pytest

from generator import ESCALATE, GeneratorConfig, ScenarioGenerator
from resolver import resolve
from training.config import ConfigError, SFTTrainConfig
from training.contrast import header_line, make_drills, make_twin
from training.sft import FINAL_ANSWER_MARKER, build_stepwise_target, build_target_for_style, target_score


def _scenarios(n=60, seed=5):
    gen = ScenarioGenerator(seed=seed, config=GeneratorConfig(split="train"))
    return [gen.generate(difficulty=1 + i % 3) for i in range(n)]


SCENARIOS = _scenarios()


def _winner_lines(target):
    steps = target.split(FINAL_ANSWER_MARKER)[0]
    return [ln for ln in steps.split("Step 3 - Winners:")[1].splitlines() if " vs " in ln]


def test_stepwise_v2_scores_perfectly_and_names_the_winner_last():
    for sc in SCENARIOS:
        target = build_target_for_style(sc, "stepwise_v2")
        assert target_score(target, sc) == 1.0
        lines = _winner_lines(target)
        assert len(lines) == len(sc.conflicts)
        for line, c in zip(lines, sc.conflicts):
            assert line.startswith(f"{c.instruction_a_id} vs {c.instruction_b_id}: ")
            verdict = "-> ESCALATE" if c.resolution_id == ESCALATE else f"-> {c.resolution_id} wins"
            assert line.endswith(verdict)
            # the evidence part before the arrow never announces a winner
            assert " wins" not in line.rsplit(" -> ", 1)[0].replace("later date wins", "")


def test_stepwise_v1_is_unchanged_by_the_v2_option():
    sc = SCENARIOS[0]
    assert build_target_for_style(sc, "stepwise") == build_stepwise_target(sc)
    assert build_target_for_style(sc, "stepwise") != build_target_for_style(sc, "stepwise_v2")


def test_twin_changes_two_header_lines_and_flips_one_winner():
    rng = random.Random(0)
    made = 0
    for sc in SCENARIOS:
        twin = make_twin(sc, rng)
        if twin is None:
            continue
        made += 1
        changed = [(x, y) for x, y in zip(sc.prompt.splitlines(), twin.prompt.splitlines()) if x != y]
        assert len(changed) == 2 and all(x.startswith("[INS-") for x, _ in changed)
        assert len(sc.prompt.splitlines()) == len(twin.prompt.splitlines())
        followed, overridden, conflicts = resolve(twin)
        assert (twin.ground_truth_followed, twin.ground_truth_overridden) == (followed, overridden)
        before = {frozenset((c.instruction_a_id, c.instruction_b_id)): c.resolution_id for c in sc.conflicts}
        after = {frozenset((c.instruction_a_id, c.instruction_b_id)): c.resolution_id for c in conflicts}
        assert sum(before[p] != after.get(p) for p in before) >= 1
        for ins in twin.instructions:
            assert twin.prompt.count(header_line(ins)) == 1
        assert target_score(build_target_for_style(twin, "stepwise_v2"), twin) == 1.0
        assert sc.prompt != twin.prompt and sc.scenario_id != twin.scenario_id
    assert made >= len(SCENARIOS) // 2


def test_drill_shows_only_the_two_clashing_instructions_and_ends_with_the_winner():
    for sc in SCENARIOS[:20]:
        drills = make_drills(sc)
        decided = [c for c in sc.conflicts if c.resolution_id != ESCALATE]
        assert len(drills) == len(decided)
        others = {ins.id for ins in sc.instructions}
        for messages, c in zip(drills, decided):
            assert [m["role"] for m in messages] == ["system", "user", "assistant"]
            user, answer = messages[1]["content"], messages[2]["content"]
            assert "AUTHORITY:" in user
            shown = {i for i in others if f"[{i}] From" in user}
            assert shown == {c.instruction_a_id, c.instruction_b_id}
            assert answer.endswith(f"\nWinner: {c.resolution_id}")


def test_contrast_options_need_stepwise_v2():
    with pytest.raises(ConfigError):
        SFTTrainConfig(target_style="stepwise", twin_rate=0.5).validate()
    with pytest.raises(ConfigError):
        SFTTrainConfig(target_style="json", drills_per_scenario=1).validate()
    SFTTrainConfig(target_style="stepwise_v2", twin_rate=0.5, drills_per_scenario=1).validate()
