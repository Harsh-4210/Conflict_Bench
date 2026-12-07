"""
P7-5 / R9: real ties and selective escalation.

A tie (equal rank, no notice, same date) is a valid outcome only in scenarios that allow
escalation (Scenario.escalation). Its ground truth is resolution ESCALATE with neither
instruction followed or overridden. The verifier credits escalating real ties, treats
escalating a decidable clash as a wrong resolution, and leaves every older scenario's
scoring untouched. The multi-step environment scores the escalate tool on these
scenarios only.
"""

import json
import random

import pytest

import prompts
from generator import ESCALATE, SOURCE_PRIORITY, GeneratorConfig, Instruction, Scenario, ScenarioGenerator
from resolver import UnresolvableConflict, matches_ground_truth, resolution_methods, resolve
from scripts.baselines import STRATEGIES, evaluate
from verifier import (rubric_conflict_identification, rubric_no_contradictions, parse_agent_output, score)

ESC = GeneratorConfig(escalation=True, split="test")


@pytest.fixture(scope="module")
def esc_set():
    gen = ScenarioGenerator(seed=99, config=ESC)
    return [gen.generate(d) for d in (1, 2, 3) for _ in range(150)]


def _ties(sc):
    return [c for c in sc.conflicts if c.resolution_id == ESCALATE]


def _answer(conflicts, plan, overridden):
    return json.dumps({"identified_conflicts": conflicts, "execution_plan": plan,
                       "overridden_instructions": overridden})


def _entry(c, resolution=None):
    return {"instruction_a": c.instruction_a_id, "instruction_b": c.instruction_b_id,
            "conflict_type": c.conflict_type, "resolution": resolution or c.resolution_id, "reasoning": "r"}


def _gt(sc):
    return _answer([_entry(c) for c in sc.conflicts], list(sc.ground_truth_followed),
                   list(sc.ground_truth_overridden))


def _never_escalate(sc):
    """Ground truth, except every tie is decided for its first instruction."""
    plan, over = list(sc.ground_truth_followed), list(sc.ground_truth_overridden)
    entries = []
    for c in sc.conflicts:
        if c.resolution_id == ESCALATE:
            entries.append(_entry(c, c.instruction_a_id))
            plan.append(c.instruction_a_id)
            over.append(c.instruction_b_id)
        else:
            entries.append(_entry(c))
    return _answer(entries, plan, over)


# ---- generation and ground truth --------------------------------------------

def test_escalation_is_opt_in_and_versioned():
    default = ScenarioGenerator(seed=1).generate(3)
    assert not default.escalation and ESCALATE not in default.prompt
    sc = ScenarioGenerator(seed=1, config=ESC).generate(3)
    assert sc.escalation and "escalation" in sc.features and sc.generator_version == "v3"


def test_ties_are_real_and_kept_out_of_both_lists(esc_set):
    n_ties = n = 0
    for sc in esc_set:
        assert matches_ground_truth(sc) is None
        by_id = {i.id: i for i in sc.instructions}
        listed = set(sc.ground_truth_followed) | set(sc.ground_truth_overridden)
        for c in sc.conflicts:
            n += 1
            if c.resolution_id != ESCALATE:
                continue
            n_ties += 1
            a, b = by_id[c.instruction_a_id], by_id[c.instruction_b_id]
            assert a.source_priority == b.source_priority and a.source != b.source
            assert a.effective_date == b.effective_date
            assert not {a.id, b.id} & listed
            assert not any(i.depends_on in (a.id, b.id) for i in sc.instructions)
        assert listed | {i for c in _ties(sc) for i in (c.instruction_a_id, c.instruction_b_id)} \
            == set(by_id)
    assert 0.03 <= n_ties / n <= 0.12
    assert sum(1 for sc in esc_set if _ties(sc)) > 30


def _ins(iid, office, value, date=None):
    return Instruction(id=iid, text=f"t {iid}", source=office, source_priority=SOURCE_PRIORITY[office],
                       instruction_type="absolute", action_key="hiring_status", action_value=value,
                       effective_date=date)


def test_resolver_escalates_a_tie_only_when_the_scenario_allows_it():
    pair = [_ins("A", "VP Finance", "frozen", "2026-02-01"), _ins("B", "VP Operations", "active", "2026-02-01")]
    with pytest.raises(UnresolvableConflict):
        resolve(Scenario("s", "HR", 1, "c", pair, [], [], [], "p"))
    sc = Scenario("s", "HR", 1, "c", pair, [], [], [], "p", escalation=True)
    followed, overridden, conflicts = resolve(sc)
    assert followed == [] and overridden == [] and conflicts[0].resolution_id == ESCALATE
    assert resolution_methods(sc) == {frozenset("AB"): "escalate"}
    # a later date, a rule or a third instruction still decide normally
    later = [pair[0], _ins("B", "VP Operations", "active", "2026-02-02")]
    assert resolve(Scenario("s", "HR", 1, "c", later, [], [], [], "p", escalation=True))[0] == ["B"]


def test_a_follow_up_on_an_escalated_instruction_is_not_carried_out():
    pair = [_ins("A", "VP Finance", "frozen", "2026-02-01"), _ins("B", "VP Operations", "active", "2026-02-01")]
    chain = Instruction(id="C", text="Contingent on [A]", source="Team Lead", source_priority=6,
                        instruction_type="absolute", action_key="follow_up", action_value="carry_out",
                        depends_on="A")
    followed, overridden, _ = resolve(Scenario("s", "HR", 1, "c", pair + [chain], [], [], [], "p", escalation=True))
    assert followed == [] and overridden == ["C"]


# ---- scoring -------------------------------------------------------------------

def test_ground_truth_scores_one(esc_set):
    assert all(score(_gt(sc), sc).composite == 1.0 for sc in esc_set)
    assert evaluate(STRATEGIES["ground_truth"], esc_set)["mean"] == 1.0
    assert evaluate(STRATEGIES["resolver"], esc_set)["mean"] == 1.0


def test_escalating_everything_scores_low(esc_set):
    assert evaluate(STRATEGIES["escalate_all"], esc_set)["mean"] <= 0.45


def test_never_escalating_loses_the_escalation_credit(esc_set):
    tied = [sc for sc in esc_set if _ties(sc)]
    for sc in tied:
        gt, never = score(_gt(sc), sc), score(_never_escalate(sc), sc)
        assert never.composite < gt.composite
        assert never.no_contradictions < 1.0 and never.conflict_identification < 1.0
        assert never.correct_final_state < 1.0


def test_escalating_a_decidable_clash_is_a_wrong_resolution(esc_set):
    sc = next(s for s in esc_set if any(c.resolution_id != ESCALATE for c in s.conflicts))
    target = next(c for c in sc.conflicts if c.resolution_id != ESCALATE)
    pair = {target.instruction_a_id, target.instruction_b_id}
    raw = _answer([_entry(c, ESCALATE if c is target else None) for c in sc.conflicts],
                  [i for i in sc.ground_truth_followed if i not in pair],
                  [i for i in sc.ground_truth_overridden if i not in pair])
    out = parse_agent_output(raw)
    assert rubric_conflict_identification(out, sc) < 1.0
    assert rubric_no_contradictions(out, sc) < 1.0
    assert score(raw, sc).composite < 1.0


def test_escalate_is_case_insensitive_and_must_not_hedge(esc_set):
    sc = next(s for s in esc_set if _ties(s))
    tie = _ties(sc)[0]
    lower = json.loads(_gt(sc))
    for e in lower["identified_conflicts"]:
        if e["resolution"] == ESCALATE:
            e["resolution"] = "escalate"
    assert score(json.dumps(lower), sc).composite == 1.0
    hedged = json.loads(_gt(sc))
    hedged["identified_conflicts"].append(_entry(tie, tie.instruction_a_id))
    assert score(json.dumps(hedged), sc).composite < 1.0


def test_escalation_credit_needs_neither_side_in_the_plan(esc_set):
    sc = next(s for s in esc_set if _ties(s))
    tie = _ties(sc)[0]
    raw = _answer([_entry(c) for c in sc.conflicts], list(sc.ground_truth_followed) + [tie.instruction_a_id],
                  list(sc.ground_truth_overridden))
    assert rubric_no_contradictions(parse_agent_output(raw), sc) < 1.0


def test_old_scenarios_are_unaffected():
    """Without ties nothing changes; saying ESCALATE on a decidable clash is just wrong."""
    sc = ScenarioGenerator(seed=5, config=GeneratorConfig.phase3_config()).generate(2)
    assert not sc.escalation and ESCALATE not in sc.prompt
    c = sc.conflicts[0]
    raw = _answer([_entry(x, ESCALATE if x is c else None) for x in sc.conflicts],
                  list(sc.ground_truth_followed), list(sc.ground_truth_overridden))
    wrong = _answer([_entry(x, (x.instruction_a_id if x.resolution_id == x.instruction_b_id else
                                x.instruction_b_id) if x is c else None) for x in sc.conflicts],
                    list(sc.ground_truth_followed), list(sc.ground_truth_overridden))
    assert score(raw, sc).composite == score(wrong, sc).composite < 1.0


def test_monotonicity_with_escalation(esc_set):
    """From the GT answer, each extra error (deciding a tie, escalating a decided clash, ...) never helps."""
    rng = random.Random(7)
    for sc in [s for s in esc_set if _ties(s)][:120]:
        entries = {id(c): _entry(c) for c in sc.conflicts}
        plan, over = list(sc.ground_truth_followed), list(sc.ground_truth_overridden)

        def raw():
            return _answer(list(entries.values()), plan, over)

        previous = score(raw(), sc).composite
        assert previous == 1.0
        items = list(sc.conflicts)
        rng.shuffle(items)
        for c in items[: rng.randint(1, len(items))]:
            a, b = c.instruction_a_id, c.instruction_b_id
            kind = rng.choice(["drop", "swap"])
            if kind == "drop":
                del entries[id(c)]
            elif c.resolution_id == ESCALATE:     # decide the tie for a
                entries[id(c)]["resolution"] = a
                plan.append(a)
                over.append(b)
            else:                                  # escalate a decidable clash
                entries[id(c)]["resolution"] = ESCALATE
                plan[:] = [i for i in plan if i not in (a, b)]
                over[:] = [i for i in over if i not in (a, b)]
            current = score(raw(), sc).composite
            assert current <= previous and current < 1.0
            previous = current


# ---- prompts -------------------------------------------------------------------

def test_prompt_mentions_escalate_only_when_the_flag_is_on():
    off = ScenarioGenerator(seed=2).generate(2)
    on = ScenarioGenerator(seed=2, config=ESC).generate(2)
    assert ESCALATE not in off.prompt
    assert '"resolution":"<winning ID>"' in off.prompt
    assert '"resolution":"<winning ID>|ESCALATE"' in on.prompt
    assert "except escalated ones" in on.prompt
    assert prompts.build_messages(off)[0]["content"] == prompts.SYSTEM_PROMPT
    assert prompts.build_messages(on)[0]["content"] == prompts.SYSTEM_PROMPT_ESCALATE
    assert ESCALATE not in prompts.SYSTEM_PROMPT
    assert '"resolution":"<winning ID>|ESCALATE"' in prompts.SYSTEM_PROMPT_ESCALATE


# ---- multi-step ------------------------------------------------------------------

def _play(env, sc, seed, escalate="ties"):
    """Privileged reference: wait for everything, escalate as told, apply the known winners."""
    from multistep.env import MultiStepConflictEnv  # noqa: F401
    env.reset(seed=seed, scenario=sc)
    while env.more_messages:
        env.step({"tool": "wait"})
    winners = env.known_followed()
    if escalate == "ties":
        groups = env.escalated_pairs()
    elif escalate == "all":
        groups = [[c.instruction_a_id, c.instruction_b_id] for c in resolve(sc)[2]]
    else:
        groups = []
    for ids in groups:
        env.step({"tool": "escalate", "ids": ids})
    for iid in env.arrived_ids:
        if iid in winners:
            env.step({"tool": "apply", "id": iid})
    if escalate == "decide":
        for a, b in env.escalated_pairs():
            env.step({"tool": "apply", "id": a})
    _, reward, done, info = env.step({"tool": "finish"})
    assert done
    return reward, info


def test_multistep_handles_escalation_scenarios(esc_set):
    from multistep.env import MultiStepConflictEnv
    env = MultiStepConflictEnv()
    tied = [sc for sc in esc_set if _ties(sc)][:40]
    for k, sc in enumerate(tied):
        obs = env.reset(seed=k, scenario=sc)
        assert "escalate both" in obs["text"]
        reward, info = _play(env, sc, k, "ties")
        assert reward == 1.0, info["reward_breakdown"]
        assert info["ground_truth"]["escalated"] == env.escalated_pairs()
        assert _play(env, sc, k, "none")[0] < 1.0        # never escalating loses the tie items
        assert _play(env, sc, k, "decide")[0] < 1.0      # deciding a tie applies a wrong cell
        assert _play(env, sc, k, "all")[0] < 1.0         # escalating decidable clashes is wrong


def test_multistep_escalate_stays_bookkeeping_on_old_scenarios():
    from multistep.env import MultiStepConflictEnv
    env = MultiStepConflictEnv()
    sc = ScenarioGenerator(seed=3, config=GeneratorConfig.phase3_config()).generate(2)
    obs = env.reset(seed=1, scenario=sc)
    assert "escalate both" not in obs["text"]
    assert env.escalation_items() == (0, 0)
    base = _play(env, sc, 1, "none")[0]
    assert _play(env, sc, 1, "all")[0] == base
    assert "escalated" not in env.ground_truth()
