"""SFT stepwise targets (target_style: stepwise): worked steps in plain text, then "Final answer:" and the exact
json-style answer. They score exactly 1.0 under the current verifier and parse the same under the evaluator pinned
at ff4bd77; the steps contain no braces; Step 1 names every instruction once; Step 2's clashes are the resolver's;
the json style is unchanged; the token filter measures the longer answer."""

import hashlib
import importlib.util
import json
import os
import re
import sys
import zlib
from pathlib import Path

import pytest

import training.sft as sft
import verifier
from generator import DIFFICULTY_LEVELS, ESCALATE, GeneratorConfig, ScenarioGenerator
from resolver import UnresolvableConflict, in_force, resolution_methods, resolve
from scenario_io import scenario_from_dict
from training.config import ConfigError, SFTTrainConfig, TrainConfig, config_from_dict, load_config
from training.sft import (FINAL_ANSWER_MARKER, TOPIC_NAMES, build_stepwise_target, build_target,
                          build_target_for_style, tokenize_record, topic_name)
from training.train_grpo import DatasetError

ROOT = Path(__file__).resolve().parent.parent
STEPWISE_YAML = ROOT / "configs" / "sft_4060_stepwise.yaml"
JSON_YAML = ROOT / "configs" / "sft_4060.yaml"
GRPO_YAML = ROOT / "configs" / "grpo_4060.yaml"

N_PER_LEVEL = 10

GENERATOR_CONFIGS = {
    "training_default": lambda: GeneratorConfig(split="train"),           # what make_generator uses
    "phase3_v2": lambda: GeneratorConfig.phase3_config(split="train"),
    "all_flags_on": lambda: GeneratorConfig.phase7_config(split="train"),  # variety + spoofing + escalation
    "all_flags_on_government": lambda: GeneratorConfig.phase7_config(split="train", org="government"),
    "all_flags_on_hospital": lambda: GeneratorConfig.phase7_config(split="train", org="hospital"),
    "all_flags_on_university": lambda: GeneratorConfig.phase7_config(split="train", org="university"),
}

ID_RE = re.compile(r"INS-[0-9A-Za-z]+")


def _scenarios(config_name, seed=3):
    gen = ScenarioGenerator(seed=seed, config=GENERATOR_CONFIGS[config_name]())
    for level in sorted(DIFFICULTY_LEVELS):
        for _ in range(N_PER_LEVEL):
            yield gen.generate(difficulty=level)


def _all_scenarios(seed=3):
    for name in sorted(GENERATOR_CONFIGS):
        yield from _scenarios(name, seed)


def _steps(target):
    """{'1': [lines], '2': [lines], '3': [lines]} and the answer JSON text."""
    head, answer = target.split(f"\n{FINAL_ANSWER_MARKER}\n")
    parts = re.split(r"^Step ([123]) - [A-Za-z]+:$", head, flags=re.M)
    assert parts[0] == ""
    steps = {parts[i]: [ln for ln in parts[i + 1].split("\n") if ln] for i in range(1, len(parts), 2)}
    assert list(steps) == ["1", "2", "3"]
    return steps, answer


# --------------------------------------------------------------------------- the pinned evaluator (ff4bd77)

def _find_pinned_verifier():
    env = os.environ.get("CB_PINNED_VERIFIER")
    candidates = [Path(env)] if env else []
    # the repo itself, or the main checkout when the tests run in a worktree under .claude/worktrees/
    candidates += [p / "dist" / "trial20-v2-ff4bd77" / "verifier.py" for p in (ROOT, *ROOT.parents)]
    return next((p for p in candidates if p.is_file()), None)


PINNED_PATH = _find_pinned_verifier()
EVAL48 = (PINNED_PATH.parent.parent / "3b-trial-comparison-v2-48" / "data" /
          "gen_val_n48_seed20261208_d196b012.jsonl") if PINNED_PATH else None


@pytest.fixture(scope="module")
def pinned():
    if PINNED_PATH is None:
        pytest.skip("pinned evaluator dist/trial20-v2-ff4bd77/verifier.py not found (set CB_PINNED_VERIFIER)")
    spec = importlib.util.spec_from_file_location("verifier_ff4bd77", PINNED_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verifier_ff4bd77"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- scores

@pytest.mark.parametrize("config_name", sorted(GENERATOR_CONFIGS))
def test_every_stepwise_target_scores_exactly_one(config_name):
    for sc in _scenarios(config_name):
        target = build_stepwise_target(sc)
        bd = verifier.score(target, sc)
        assert bd.composite == 1.0, (config_name, sc.difficulty, target)
        assert bd.format_ok and bd.schema_errors == [] and bd.format_compliance == 1.0


@pytest.mark.parametrize("config_name", sorted(GENERATOR_CONFIGS))
def test_pinned_evaluator_reads_the_same_answer(pinned, config_name):
    """The ff4bd77 scorer finds the final JSON behind the steps. It predates escalation (P7-5): it gives no credit
    for an ESCALATE pair, so there the json answer scores below 1.0 too; the stepwise score must always match it."""
    for sc in _scenarios(config_name):
        stepwise, plain = build_stepwise_target(sc), build_target(sc)
        got, ref = pinned.parse_agent_output(stepwise), pinned.parse_agent_output(plain)
        assert got.parsed_ok and got.schema_errors == []
        assert (got.identified_conflicts, got.execution_plan, got.overridden_instructions) == \
               (ref.identified_conflicts, ref.execution_plan, ref.overridden_instructions)
        score = pinned.score(stepwise, sc).composite
        assert score == pinned.score(plain, sc).composite
        if not any(c.resolution_id == ESCALATE for c in resolve(sc)[2]):
            assert score == 1.0, (config_name, sc.difficulty, stepwise)


def test_pinned_evaluator_scores_one_on_the_48_comparison_scenarios(pinned):
    if not (EVAL48 and EVAL48.is_file()):
        pytest.skip("48-scenario comparison data not found")
    rows = [json.loads(line) for line in EVAL48.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 48
    for row in rows:
        sc = scenario_from_dict(row)
        target = build_stepwise_target(sc)
        assert pinned.score(target, sc).composite == 1.0
        assert verifier.score(target, sc).composite == 1.0


# --------------------------------------------------------------------------- shape

def test_no_braces_or_fences_before_the_final_answer_and_the_json_is_byte_identical():
    for sc in _all_scenarios():
        target = build_stepwise_target(sc)
        assert target.count(FINAL_ANSWER_MARKER) == 1
        head, answer = target.split(f"\n{FINAL_ANSWER_MARKER}\n")
        assert "{" not in head and "}" not in head and "`" not in head, head
        assert answer == build_target(sc)
        assert target.startswith("Step 1 - Topics:\n")


def test_braces_in_field_text_are_neutralised():
    gen = ScenarioGenerator(seed=4, config=GeneratorConfig(split="train"))
    sc = gen.generate(difficulty=2)
    for ins in sc.instructions:
        ins.title = "Head of {Ops} `x`"
        ins.action_value = ins.action_value + "_{v}"
    head = build_stepwise_target(sc).split(FINAL_ANSWER_MARKER)[0]
    assert "{" not in head and "}" not in head and "`" not in head


def test_step1_names_every_instruction_exactly_once():
    for sc in _all_scenarios():
        steps, _ = _steps(build_stepwise_target(sc))
        ids = ID_RE.findall("\n".join(steps["1"]))
        assert sorted(ids) == sorted(ins.id for ins in sc.instructions)
        topics = [line.split(": ", 1)[0] for line in steps["1"]]
        assert len(topics) == len(set(topics)) == len({ins.action_key for ins in sc.instructions})


def test_step2_clashes_are_exactly_the_resolver_conflicts():
    for sc in _all_scenarios():
        steps, _ = _steps(build_stepwise_target(sc))
        said = re.findall(r"(INS-[0-9A-Za-z]+) vs (INS-[0-9A-Za-z]+) CLASH", "\n".join(steps["2"]))
        conflicts = resolve(sc)[2]
        assert len(said) == len(set(said))
        assert set(said) == {(c.instruction_a_id, c.instruction_b_id) for c in conflicts}


def test_step2_marks_every_conditional_and_claim():
    facts_seen = {True: 0, False: 0}
    claims_seen = relays_seen = 0
    for sc in _all_scenarios():
        steps, _ = _steps(build_stepwise_target(sc))
        step2 = steps["2"]
        relayed = {r["instruction_id"] for r in sc.relays}
        for ins in sc.instructions:
            if ins.condition is not None:
                live = in_force(ins, sc.facts)
                facts_seen[live] += 1
                want = f"{ins.id}: condition true, in force" if live else f"{ins.id}: condition false, void"
                assert want in step2
            if ins.id in relayed:
                relays_seen += 1
                assert any(line.startswith(f"{ins.id}: relays ") and "confirmed" in line for line in step2)
            elif ins.claimed_office:
                claims_seen += 1
                assert any(line.startswith(f"{ins.id}: claims ") and "not confirmed" in line for line in step2)
    assert min(facts_seen.values()) > 0 and claims_seen > 0 and relays_seen > 0


def test_step2_explains_topics_that_only_look_alike():
    kinds = {"agree, no clash": 0, "different scopes, no clash": 0, "in force, no clash": 0, "CLASH;": 0}
    for sc in _scenarios("training_default"):
        steps, _ = _steps(build_stepwise_target(sc))
        for line in steps["2"]:
            for k in kinds:
                kinds[k] += k in line
    assert all(kinds.values()), kinds


_REASONS = {
    "tier": "outranks",
    "rule": "standing notice gives",
    "delegation": "delegated authority",
    "relay": "confirmed relay from",
    "time": "equal authority, later date",
    "escalate": "ESCALATE",
}


def test_step3_names_winner_loser_and_rule_then_the_chains():
    methods_seen = set()
    chains = {"kept": 0, "cancelled": 0}
    for sc in _all_scenarios(seed=7):
        steps, answer = _steps(build_stepwise_target(sc))
        followed, overridden, conflicts = resolve(sc)
        methods = resolution_methods(sc)
        chain_lines = [ln for ln in steps["3"] if ln.endswith((", kept", ", cancelled"))]
        clash_lines = [ln for ln in steps["3"] if ln not in chain_lines]
        assert len(clash_lines) == len(conflicts)
        for line, c in zip(clash_lines, conflicts):
            how = methods[frozenset((c.instruction_a_id, c.instruction_b_id))]
            methods_seen.add(how)
            assert _REASONS[how] in line, (how, line)
            if c.resolution_id == ESCALATE:
                assert line.startswith(f"{c.instruction_a_id} vs {c.instruction_b_id}: ")
            else:
                pair = {c.instruction_a_id, c.instruction_b_id}
                (loser,) = pair - {c.resolution_id}
                assert line.startswith(f"{c.resolution_id} beats {loser}: ")
        contingent = [ins for ins in sc.instructions if ins.depends_on]
        assert len(chain_lines) == len(contingent)
        for line, ins in zip(chain_lines, contingent):
            assert line.startswith(f"{ins.id}: ") and ins.depends_on in line
            if line.endswith(", kept"):
                chains["kept"] += 1
                assert ins.id in followed
            else:
                chains["cancelled"] += 1
                assert ins.id in overridden
    assert methods_seen == set(_REASONS), methods_seen
    assert min(chains.values()) > 0, chains


def test_topic_names_match_the_generator_topic_labels():
    """The readable names are the words the prompt's standing notices use for each topic."""
    for org in ("corporate", "government", "hospital", "university"):
        for variety in (True, False):
            gen = ScenarioGenerator(seed=1, config=GeneratorConfig(split="train", org=org, extra_variety=variety))
            for key, topic in gen.topics.items():
                assert topic_name(key) == topic["label"], key
    assert topic_name("some_new_topic") == "some new topic"
    assert "{" not in "".join(TOPIC_NAMES.values())


def test_unresolvable_scenarios_raise_like_the_json_style():
    gen = ScenarioGenerator(seed=3, config=GeneratorConfig.phase7_config(split="train"))
    sc = next(s for s in (gen.generate(difficulty=3) for _ in range(200))
              if any(c.resolution_id == ESCALATE for c in resolve(s)[2]))
    sc.escalation = False
    with pytest.raises(UnresolvableConflict):
        build_target(sc)
    with pytest.raises(UnresolvableConflict):
        build_stepwise_target(sc)


# --------------------------------------------------------------------------- the json style is unchanged

class CrcTokenizer:
    """ChatML-like template; whitespace tokens with stable ids (crc32, not the per-process str hash)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']} <|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [zlib.crc32(w.encode("utf-8")) % 50_000 for w in text.split()]}


def _cfg(**over):
    base = dict(train_size=12, val_size=5, train_difficulty_mix={1: 0.5, 2: 0.25, 3: 0.25},
                val_difficulty_mix={1: 0.6, 2: 0.4}, max_prompt_tokens=100_000, max_target_tokens=10_000,
                max_seq_length=200_000, seed=5)
    base.update(over)
    return config_from_dict(base, cls=SFTTrainConfig)


# Digests of the json-style answers and SFT records, computed with training/sft.py as it was before target_style
# existed (commit 5a19ba2). If the generator changes on purpose, recompute them with that version of build_target.
GOLDEN_JSON_TARGETS = "0e41c76fde3b625345ddafa949fe4376c71bd3945d9d681d706a29992242500b"
GOLDEN_JSON_RECORDS = "5329fc25108cfea48657ea59fd3dce9a7d4cad521bf760862eff05bb361f471b"


def test_json_style_is_byte_identical_to_before():
    h = hashlib.sha256()
    for cfg in (GeneratorConfig(split="train"), GeneratorConfig.phase7_config(split="train")):
        gen = ScenarioGenerator(seed=17, config=cfg)
        for level in (1, 2, 3, 4, 5):
            for _ in range(4):
                sc = gen.generate(difficulty=level)
                assert build_target_for_style(sc, "json") == build_target(sc)
                h.update(build_target(sc).encode("utf-8"))
    assert h.hexdigest() == GOLDEN_JSON_TARGETS

    built = sft.build_sft_datasets(_cfg(), CrcTokenizer())          # default target_style: json
    h = hashlib.sha256()
    for r in built.train + built.val:
        h.update(json.dumps([r["messages"], r["input_ids"], r["labels"], r["scenario_id"]]).encode("utf-8"))
    assert h.hexdigest() == GOLDEN_JSON_RECORDS


def test_unknown_style_is_refused():
    sc = ScenarioGenerator(seed=2).generate(difficulty=1)
    with pytest.raises(ValueError, match="target_style"):
        build_target_for_style(sc, "prose")


# --------------------------------------------------------------------------- dataset and token filter

def test_stepwise_records_carry_the_stepwise_answer_and_its_token_count():
    tok = CrcTokenizer()
    built = sft.build_sft_datasets(_cfg(target_style="stepwise"), tok)
    assert built.train and built.val
    for r in built.train + built.val:
        answer = r["messages"][-1]["content"]
        assert answer.startswith("Step 1 - Topics:\n")
        sc = scenario_from_dict(json.loads(r["scenario_json"]))
        assert answer == build_stepwise_target(sc)
        assert r["target_tokens"] == tokenize_record(tok, r["messages"]).target_tokens
        json_tokens = tokenize_record(tok, sft.sft_messages(sc, build_target(sc))).target_tokens
        assert r["target_tokens"] > json_tokens
        assert verifier.score(answer, sc).composite == 1.0


def test_token_filter_measures_the_longer_stepwise_answer():
    """A budget that fits every json answer drops every stepwise answer of the same scenarios."""
    tok = CrcTokenizer()
    one_level = dict(train_size=6, val_size=3, train_difficulty_mix={2: 1.0}, val_difficulty_mix={2: 1.0})
    json_built = sft.build_sft_datasets(_cfg(**one_level), tok)
    budget = max(r["target_tokens"] for r in json_built.train + json_built.val)
    kept = sft.build_sft_datasets(_cfg(**one_level, max_target_tokens=budget), tok)
    assert len(kept.train) == 6 and kept.stats["train"][2].dropped_target_too_long == 0
    with pytest.raises(DatasetError, match="max_target_tokens"):
        sft.build_sft_datasets(_cfg(**one_level, max_target_tokens=budget, target_style="stepwise"), tok)


# --------------------------------------------------------------------------- config

def test_target_style_defaults_to_json_and_is_validated():
    assert SFTTrainConfig().target_style == "json"
    assert load_config(JSON_YAML, cls=SFTTrainConfig).target_style == "json"
    assert config_from_dict({"target_style": "stepwise"}, cls=SFTTrainConfig).target_style == "stepwise"
    for bad in ("prose", "", None, 1):
        with pytest.raises(ConfigError, match="target_style"):
            config_from_dict({"target_style": bad}, cls=SFTTrainConfig)
    with pytest.raises(ConfigError, match="Unknown config key"):
        config_from_dict({"target_style": "json"}, cls=TrainConfig)     # GRPO has no such key


def test_sft_4060_stepwise_yaml():
    cfg = load_config(STEPWISE_YAML, cls=SFTTrainConfig)
    base = load_config(JSON_YAML, cls=SFTTrainConfig)
    grpo = load_config(GRPO_YAML)
    assert cfg.target_style == "stepwise"
    assert cfg.train_size == 2400 and cfg.val_size == 60
    assert cfg.train_difficulty_mix == cfg.val_difficulty_mix == {1: 0.4, 2: 0.4, 3: 0.2}
    assert cfg.epochs == 2.0 and cfg.max_steps == -1
    assert cfg.per_device_train_batch_size == 1 and cfg.gradient_accumulation_steps == 8
    assert cfg.learning_rate == 2e-4
    assert cfg.seed not in (base.seed, grpo.seed)
    assert cfg.output_dir == "conflictbench-grpo-output/sft_4060_stepwise"
    assert Path(cfg.results_dir, cfg.run_name).as_posix() == "dist/sft/sft_4060_stepwise"
    assert (cfg.model, cfg.lora_r, cfg.lora_alpha, cfg.lora_target_modules, cfg.load_in_4bit) == \
           (grpo.model, grpo.lora_r, grpo.lora_alpha, grpo.lora_target_modules, True)
    # measured with the Qwen2.5 tokenizer at level 3: prompt max 2,407, stepwise answer max 1,735
    assert cfg.max_prompt_tokens >= 2407 and cfg.max_target_tokens >= 1735
    assert cfg.max_prompt_tokens + cfg.max_target_tokens <= cfg.max_seq_length
    assert cfg.save_steps % cfg.eval_steps == 0 and cfg.packing is False
    assert cfg.output_dir.startswith("conflictbench-grpo-output/") and cfg.results_dir.startswith("dist/")
    # everything else matches the json preset
    same = ("max_prompt_tokens", "max_target_tokens", "max_seq_length", "train_size", "val_size", "epochs", "seed",
            "target_style", "run_name", "output_dir", "warmup_steps", "logging_steps", "eval_steps", "save_steps")
    a, b = cfg.to_dict(), base.to_dict()
    assert {k: v for k, v in a.items() if k not in same} == {k: v for k, v in b.items() if k not in same}
