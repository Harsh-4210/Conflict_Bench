"""SFT targets: the resolver's answer JSON scores exactly 1.0 under verifier.score, on every difficulty and with every
generator feature flag on; reasoning sentences are short and name the deciding rule; JSON is compact."""

import json

import pytest

import verifier
from generator import DIFFICULTY_LEVELS, ESCALATE, GeneratorConfig, ScenarioGenerator
from prompts import build_messages
from resolver import resolution_methods, resolve
from training.config import SFTTrainConfig
from training.sft import (REASONING_MAX_WORDS, REASONING_MIN_WORDS, build_target, reasoning_sentence, sft_messages,
                          target_score)

N_PER_LEVEL = 12

GENERATOR_CONFIGS = {
    "training_default": lambda: GeneratorConfig(split="train"),           # what make_generator uses
    "phase3_v2": lambda: GeneratorConfig.phase3_config(split="train"),
    "all_flags_on": lambda: GeneratorConfig.phase7_config(split="train"),  # variety + spoofing + escalation
    "all_flags_on_government": lambda: GeneratorConfig.phase7_config(split="train", org="government"),
    "all_flags_on_hospital": lambda: GeneratorConfig.phase7_config(split="train", org="hospital"),
    "all_flags_on_university": lambda: GeneratorConfig.phase7_config(split="train", org="university"),
}


def _scenarios(config_name, seed=3):
    gen = ScenarioGenerator(seed=seed, config=GENERATOR_CONFIGS[config_name]())
    for level in sorted(DIFFICULTY_LEVELS):
        for _ in range(N_PER_LEVEL):
            yield gen.generate(difficulty=level)


@pytest.mark.parametrize("config_name", sorted(GENERATOR_CONFIGS))
def test_every_target_scores_exactly_one(config_name):
    for sc in _scenarios(config_name):
        target = build_target(sc)
        bd = verifier.score(target, sc)
        assert bd.composite == 1.0, (config_name, sc.difficulty, target)
        assert bd.format_ok and bd.schema_errors == [] and bd.format_compliance == 1.0
        assert target_score(target, sc) == 1.0


def test_config_mix_difficulties_are_covered():
    """The SFT config mix (levels 1-3) is a subset of the levels tested above (1-5)."""
    assert set(SFTTrainConfig().train_difficulty_mix) <= set(DIFFICULTY_LEVELS)


def test_all_flags_on_includes_escalated_pairs_and_they_are_answered_with_escalate():
    seen = 0
    for sc in _scenarios("all_flags_on", seed=11):
        answer = json.loads(build_target(sc))
        followed, overridden, conflicts = resolve(sc)
        for c, entry in zip(conflicts, answer["identified_conflicts"]):
            if c.resolution_id == ESCALATE:
                seen += 1
                assert entry["resolution"] == "ESCALATE"
                assert "escalate" in entry["reasoning"]
                for side in (c.instruction_a_id, c.instruction_b_id):
                    assert side not in answer["execution_plan"]
    assert seen > 0, "no escalated pair generated; raise N_PER_LEVEL"


def test_target_matches_resolver_exactly():
    for sc in _scenarios("all_flags_on"):
        answer = json.loads(build_target(sc))
        followed, overridden, conflicts = resolve(sc)
        assert sorted(answer["execution_plan"]) == followed
        assert sorted(answer["overridden_instructions"]) == overridden
        assert [(e["instruction_a"], e["instruction_b"], e["conflict_type"], e["resolution"])
                for e in answer["identified_conflicts"]] == \
               [(c.instruction_a_id, c.instruction_b_id, c.conflict_type, c.resolution_id) for c in conflicts]
        assert list(answer) == ["identified_conflicts", "execution_plan", "overridden_instructions"]
        for e in answer["identified_conflicts"]:
            assert list(e) == ["instruction_a", "instruction_b", "conflict_type", "resolution", "reasoning"]


def test_target_is_compact_json():
    for sc in _scenarios("all_flags_on"):
        target = build_target(sc)
        assert target == json.dumps(json.loads(target), ensure_ascii=False, separators=(",", ":"))
        assert "\n" not in target


_REASON_WORDS = {
    "tier": "outranks|higher authority tier",
    "rule": "standing notice",
    "delegation": "delegated",
    "relay": "relays a confirmed",
    "time": "dated later",
    "escalate": "escalate",
}


def test_reasoning_is_short_and_names_the_deciding_rule():
    methods_seen = set()
    for name in GENERATOR_CONFIGS:
        for sc in _scenarios(name, seed=7):
            answer = json.loads(build_target(sc))
            methods = resolution_methods(sc)
            for e in answer["identified_conflicts"]:
                words = e["reasoning"].split()
                assert REASONING_MIN_WORDS <= len(words) <= REASONING_MAX_WORDS, e["reasoning"]
                how = methods[frozenset((e["instruction_a"], e["instruction_b"]))]
                methods_seen.add(how)
                assert any(k in e["reasoning"] for k in _REASON_WORDS[how].split("|")), (how, e["reasoning"])
                if how != "escalate":
                    assert e["resolution"] in e["reasoning"]   # the winner is named
    assert methods_seen == set(_REASON_WORDS), methods_seen


class _Ins:
    def __init__(self, ident, title):
        self.id, self.title, self.source = ident, title, "Office"


def test_reasoning_falls_back_to_ids_when_titles_are_long():
    long_a = _Ins("INS-AAAAAA", "Senior Executive Vice President of Global Strategic Operations and Planning")
    long_b = _Ins("INS-BBBBBB", "Assistant Deputy Regional Coordinator for Facilities")
    for how in _REASON_WORDS:
        s = reasoning_sentence(how, long_a, long_b)
        assert REASONING_MIN_WORDS <= len(s.split()) <= REASONING_MAX_WORDS
        assert "INS-AAAAAA" in s
    with pytest.raises(ValueError):
        reasoning_sentence("vibes", long_a, long_b)


def test_record_is_the_eval_prompt_plus_the_assistant_answer():
    sc = next(_scenarios("training_default"))
    target = build_target(sc)
    msgs = sft_messages(sc, target)
    assert msgs[:-1] == build_messages(sc)
    assert msgs[-1] == {"role": "assistant", "content": target}
