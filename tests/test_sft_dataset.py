"""SFT dataset and assistant-only masking, on CPU with a fake chat tokenizer (no torch, no downloads)."""

import json
import logging

import pytest

import training.sft as sft
import training.train_grpo as tg
from generator import ScenarioGenerator
from prompts import build_messages
from scenario_io import loads_scenario
from training.config import SFTTrainConfig, config_from_dict
from training.sft import (IGNORE_INDEX, AssistantOnlyCollator, build_sft_datasets, build_sft_split, build_target,
                          render_prompt_and_target, sft_messages, tokenize_record, write_dataset_files)


class FakeChatTokenizer:
    """Qwen-like ChatML template; whitespace 'tokens' with a growing vocabulary so ids can be decoded."""

    def __init__(self):
        self.vocab, self.inverse = {}, []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']} <|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=True):
        ids = []
        for word in text.split():
            if word not in self.vocab:
                self.vocab[word] = len(self.inverse)
                self.inverse.append(word)
            ids.append(self.vocab[word])
        return {"input_ids": ids}

    def decode(self, ids):
        return " ".join(self.inverse[i] for i in ids)


def cfg_for(**over):
    base = dict(train_size=10, val_size=5, train_difficulty_mix={1: 0.6, 2: 0.4}, val_difficulty_mix={1: 0.6, 2: 0.4},
                max_prompt_tokens=100_000, max_target_tokens=10_000, max_seq_length=200_000, seed=5)
    base.update(over)
    return config_from_dict(base, cls=SFTTrainConfig)


# --------------------------------------------------------------------------- masking

def test_labels_cover_exactly_the_assistant_answer_and_end_of_turn():
    tok = FakeChatTokenizer()
    sc = ScenarioGenerator(seed=2).generate(difficulty=2)
    msgs = sft_messages(sc, build_target(sc))
    rec = tokenize_record(tok, msgs)
    assert len(rec.input_ids) == len(rec.labels) == rec.prompt_tokens + rec.target_tokens
    assert rec.labels[:rec.prompt_tokens] == [IGNORE_INDEX] * rec.prompt_tokens
    assert IGNORE_INDEX not in rec.labels[rec.prompt_tokens:]
    labelled = [t for t in rec.labels if t != IGNORE_INDEX]
    assert tok.decode(labelled) == msgs[-1]["content"] + " <|im_end|>"
    # the unmasked prefix is exactly the inference prompt
    prompt_text = tok.apply_chat_template(build_messages(sc), tokenize=False, add_generation_prompt=True)
    assert rec.input_ids[:rec.prompt_tokens] == tok(prompt_text)["input_ids"]


def test_render_splits_prompt_and_target_at_the_generation_prompt():
    tok = FakeChatTokenizer()
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}, {"role": "assistant", "content": "{}"}]
    prompt, target = render_prompt_and_target(tok, msgs)
    assert prompt.endswith("<|im_start|>assistant\n")
    assert target == "{} <|im_end|>\n"


class _NoPrefixTokenizer(FakeChatTokenizer):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        return text.replace("<|im_start|>assistant\n", "<|im_start|>ASSISTANT:") if add_generation_prompt else text


def test_template_without_prefix_property_is_refused():
    msgs = [{"role": "user", "content": "U"}, {"role": "assistant", "content": "{}"}]
    with pytest.raises(ValueError, match="prefix"):
        render_prompt_and_target(_NoPrefixTokenizer(), msgs)
    with pytest.raises(ValueError, match="end with the assistant"):
        render_prompt_and_target(FakeChatTokenizer(), msgs[:1])


def test_collator_pads_right_and_never_labels_padding():
    coll = AssistantOnlyCollator(pad_token_id=0, to_tensor=lambda rows: rows)
    batch = coll([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [8], "labels": [8]}])
    assert batch["input_ids"] == [[5, 6, 7], [8, 0, 0]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"] == [[-100, 6, 7], [8, -100, -100]]
    with pytest.raises(ValueError):
        coll([{"input_ids": [1, 2], "labels": [1]}])
    with pytest.raises(ValueError):
        AssistantOnlyCollator(pad_token_id=None)


def test_collator_on_real_records_labels_only_answer_tokens():
    tok = FakeChatTokenizer()
    built = build_sft_datasets(cfg_for(), tok)
    coll = AssistantOnlyCollator(pad_token_id=-1, to_tensor=lambda rows: rows)
    rows = sft.model_rows(built.train[:3])
    batch = coll(rows)
    for rec, labels, mask in zip(built.train[:3], batch["labels"], batch["attention_mask"]):
        n_labelled = sum(1 for t in labels if t != IGNORE_INDEX)
        assert n_labelled == rec["target_tokens"]
        assert sum(mask) == rec["prompt_tokens"] + rec["target_tokens"]
    assert set(rows[0]) == {"input_ids", "labels"}


# --------------------------------------------------------------------------- splits

def test_train_records_come_only_from_the_train_split_and_val_from_val(monkeypatch):
    calls = []
    real = tg.make_generator

    def spy(cfg, split):
        calls.append(split)
        return real(cfg, split)

    monkeypatch.setattr(sft, "make_generator", spy)
    built = build_sft_datasets(cfg_for(), FakeChatTokenizer())
    assert calls == ["train", "val"]
    assert {loads_scenario(r["scenario_json"]).split for r in built.train} == {"train"}
    assert {loads_scenario(r["scenario_json"]).split for r in built.val} == {"val"}
    train_prompts = {r["messages"][1]["content"] for r in built.train}
    assert not any(r["messages"][1]["content"] in train_prompts for r in built.val)


def test_the_test_split_is_refused():
    with pytest.raises(ValueError, match="test"):
        build_sft_split(cfg_for(), "test", 2, {1: 1.0}, FakeChatTokenizer())


def test_records_are_chat_messages_with_a_perfect_answer():
    built = build_sft_datasets(cfg_for(), FakeChatTokenizer())
    assert len(built.train) == 10 and len(built.val) == 5
    for rec in built.train + built.val:
        sc = loads_scenario(rec["scenario_json"])
        assert rec["messages"][:-1] == build_messages(sc)
        assert rec["messages"][-1]["role"] == "assistant"
        assert rec["messages"][-1]["content"] == build_target(sc)
        assert rec["difficulty"] == sc.difficulty and rec["scenario_id"] == sc.scenario_id


def test_build_is_deterministic():
    a = build_sft_datasets(cfg_for(), FakeChatTokenizer())
    b = build_sft_datasets(cfg_for(), FakeChatTokenizer())
    assert [r["scenario_id"] for r in a.train] == [r["scenario_id"] for r in b.train]


# --------------------------------------------------------------------------- length filter

def _lengths(cfg):
    built = build_sft_datasets(cfg, FakeChatTokenizer())
    return built


def test_over_length_targets_are_dropped_and_logged_per_difficulty(caplog):
    loose = _lengths(cfg_for(train_size=20, train_difficulty_mix={1: 0.5, 2: 0.5}))
    by_level = {d: [r["target_tokens"] for r in loose.train if r["difficulty"] == d] for d in (1, 2)}
    cap = max(by_level[1])                      # every level-1 answer fits, level-2 answers are longer
    assert min(by_level[2]) > cap
    cfg = cfg_for(train_size=20, train_difficulty_mix={1: 0.5, 2: 0.5}, max_target_tokens=cap)
    with caplog.at_level(logging.INFO, logger="conflictbench.sft"):
        with pytest.raises(tg.DatasetError, match="max_target_tokens"):
            build_sft_split(cfg, "train", 20, cfg.train_difficulty_mix, FakeChatTokenizer())
    text = caplog.text
    assert "difficulty 2" in text and "target_too_long=" in text
    assert "difficulty 1: target=10 kept=10" in text


def test_drop_counts_are_in_the_stats():
    loose = _lengths(cfg_for())
    cap = sorted(r["target_tokens"] for r in loose.train if r["difficulty"] == 1)[-1]
    cfg = cfg_for(max_target_tokens=cap, train_difficulty_mix={1: 1.0}, val_difficulty_mix={1: 1.0})
    built = build_sft_datasets(cfg, FakeChatTokenizer())
    st = built.stats["train"][1]
    assert st.kept == 10 and st.dropped_target_too_long == st.generated - 10
    assert all(r["target_tokens"] <= cap for r in built.train)
    d = built.stats_dict()["train"]["1"]
    assert {"target_tokens_mean", "target_tokens_p95", "target_tokens_max", "dropped_target_too_long",
            "dropped_prompt_too_long"} <= set(d)
    assert d["target_tokens_max"] <= cap


def test_over_length_prompts_are_dropped():
    loose = _lengths(cfg_for(train_difficulty_mix={1: 1.0}))
    cap = sorted(r["prompt_tokens"] for r in loose.train)[5]
    cfg = cfg_for(train_difficulty_mix={1: 1.0}, max_prompt_tokens=cap)
    built = build_sft_split(cfg, "train", 10, {1: 1.0}, FakeChatTokenizer())
    assert all(r["prompt_tokens"] <= cap for r in built.records)
    assert built.stats[1].dropped_prompt_too_long > 0


def test_dataset_files_are_chat_jsonl(tmp_path):
    built = build_sft_datasets(cfg_for(), FakeChatTokenizer())
    write_dataset_files(built, tmp_path)
    lines = (tmp_path / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    row = json.loads(lines[0])
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert "input_ids" not in row
    assert len((tmp_path / "sft_val.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    stats = json.loads((tmp_path / "dataset_stats.json").read_text(encoding="utf-8"))
    assert set(stats) == {"train", "val"}
