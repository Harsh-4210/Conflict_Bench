"""SFT config, SFTConfig kwargs and the CLI, without GPU packages (no torch / trl / unsloth / datasets)."""

import builtins
import dataclasses
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

import training.sft as sft
from training.config import ConfigError, SFTTrainConfig, TrainConfig, config_from_dict, load_config

ROOT = Path(__file__).resolve().parent.parent
SFT_YAML = ROOT / "configs" / "sft_4060.yaml"
GRPO_YAML = ROOT / "configs" / "grpo_4060.yaml"


class FakeChatTokenizer:
    """ChatML-like template, whitespace tokens."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']} <|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [hash(w) % 50_000 for w in text.split()]}


def run_cli(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=60)


# --------------------------------------------------------------------------- config

def test_sft_4060_yaml_is_sized_for_an_8gb_gpu():
    cfg = load_config(SFT_YAML, cls=SFTTrainConfig)
    assert cfg.model == "unsloth/Qwen2.5-3B-Instruct-bnb-4bit" and cfg.load_in_4bit
    assert set(cfg.train_difficulty_mix) == {1, 2, 3}
    assert 600 <= cfg.train_size <= 1000
    assert cfg.epochs == 1.0 and cfg.max_steps == -1
    assert cfg.per_device_train_batch_size == 1 and cfg.gradient_accumulation_steps == 8
    assert cfg.gradient_checkpointing is True and cfg.packing is False
    assert cfg.learning_rate == 2e-4
    # prompt p95 is ~2,150-2,280 tokens at level 3; the answer adds up to ~700
    assert cfg.max_prompt_tokens >= 2400 and cfg.max_target_tokens >= 700
    assert cfg.max_prompt_tokens + cfg.max_target_tokens <= cfg.max_seq_length
    assert cfg.save_steps % cfg.eval_steps == 0
    assert cfg.report_to == "none" and cfg.hub_repo is None
    # outputs land in git-ignored folders
    assert cfg.output_dir.startswith("conflictbench-grpo-output/") and cfg.results_dir.startswith("dist/")


def test_sft_adapter_fits_the_grpo_4060_lora():
    s = load_config(SFT_YAML, cls=SFTTrainConfig)
    g = load_config(GRPO_YAML)
    assert (s.model, s.lora_r, s.lora_alpha, s.lora_target_modules) == \
           (g.model, g.lora_r, g.lora_alpha, g.lora_target_modules)
    assert s.seed != g.seed          # SFT scenarios are not the GRPO scenarios


@pytest.mark.parametrize("over, msg", [
    ({"packing": True}, "packing must be false"),
    ({"max_prompt_tokens": 3000, "max_target_tokens": 768, "max_seq_length": 3328}, "exceeds max_seq_length"),
    ({"save_steps": 30, "eval_steps": 25}, "multiple of eval_steps"),
    ({"gradient_checkpointing": "yes"}, "gradient_checkpointing"),
    ({"per_device_eval_batch_size": 0}, "per_device_eval_batch_size"),
    ({"learning_rate": -1}, "learning_rate"),
])
def test_sft_config_rejects_bad_values(over, msg):
    with pytest.raises(ConfigError, match=msg):
        load_config(SFT_YAML, over, cls=SFTTrainConfig)


def test_sft_config_rejects_grpo_only_keys_and_vice_versa():
    with pytest.raises(ConfigError, match="Unknown config key"):
        config_from_dict({"num_generations": 4}, cls=SFTTrainConfig)
    with pytest.raises(ConfigError, match="Unknown config key"):
        config_from_dict({"max_target_tokens": 4})        # TrainConfig is still the default class


def test_defaults_validate():
    SFTTrainConfig().validate()
    assert isinstance(config_from_dict({}), TrainConfig)


# --------------------------------------------------------------------------- SFTConfig kwargs

def test_sft_kwargs_keep_trl_away_from_our_tokenisation_and_masks():
    cfg = load_config(SFT_YAML, cls=SFTTrainConfig)
    kw = sft.build_sft_kwargs(cfg, bf16=True)
    assert kw["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert kw["packing"] is False and kw["padding_free"] is False
    assert kw["assistant_only_loss"] is False and kw["completion_only_loss"] is False
    assert kw["remove_unused_columns"] is False and kw["label_names"] == ["labels"]
    assert kw["prediction_loss_only"] is True
    assert kw["max_length"] == cfg.max_seq_length
    assert kw["metric_for_best_model"] == "eval_loss" and kw["greater_is_better"] is False
    assert kw["load_best_model_at_end"] is True
    assert kw["eval_strategy"] == kw["save_strategy"] == "steps"
    assert (kw["per_device_train_batch_size"], kw["gradient_accumulation_steps"]) == (1, 8)
    assert kw["learning_rate"] == 2e-4 and kw["num_train_epochs"] == 1.0 and kw["max_steps"] == -1
    assert kw["bf16"] is True and kw["fp16"] is False
    assert sft.build_sft_kwargs(cfg, bf16=False)["fp16"] is True


def test_filter_sft_kwargs_drops_unknown_but_refuses_critical():
    @dataclasses.dataclass
    class Fake:
        output_dir: str = ""
        learning_rate: float = 0.0

    assert sft.filter_sft_kwargs(Fake, {"output_dir": "x", "loss_type": "nll"}) == {"output_dir": "x"}
    with pytest.raises(RuntimeError, match="packing"):
        sft.filter_sft_kwargs(Fake, {"packing": False})


# --------------------------------------------------------------------------- CLI

def test_import_needs_no_gpu_packages():
    code = ("import sys, training.sft; "
            "bad = [m for m in ('torch', 'trl', 'unsloth', 'datasets', 'peft') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    result = run_cli("-c", code)
    assert result.returncode == 0, result.stdout + result.stderr


def test_check_config_prints_overrides(tmp_path):
    result = run_cli("-m", "training.sft", "--config", "configs/sft_4060.yaml", "--check-config",
                     "--max-steps", "7", "--run-name", "sft_try", "--output-dir", str(tmp_path / "out"),
                     "--set", "learning_rate=1e-4")
    assert result.returncode == 0, result.stderr
    cfg = json.loads(result.stdout)
    assert (cfg["max_steps"], cfg["run_name"], cfg["learning_rate"]) == (7, "sft_try", 1e-4)
    assert not (tmp_path / "out").exists()


def test_invalid_config_exits_2():
    result = run_cli("-m", "training.sft", "--config", "configs/sft_4060.yaml", "--check-config",
                     "--set", "packing=true")
    assert result.returncode == 2 and "packing" in result.stderr


def test_dry_run_explains_missing_tokenizer_dependency(monkeypatch, caplog):
    original_import = builtins.__import__

    def without_transformers(name, *args, **kwargs):
        if name == "transformers":
            raise ModuleNotFoundError("No module named 'transformers'", name="transformers")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_transformers)
    assert sft.main(["--config", str(SFT_YAML), "--dry-run"]) == 2
    assert "transformers" in caplog.text


def test_dry_run_builds_measures_and_writes_the_datasets(monkeypatch, tmp_path, capsys):
    fake = types.ModuleType("transformers")
    loaded = []

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name):
            loaded.append(name)
            return FakeChatTokenizer()

    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)
    code = sft.main(["--config", str(SFT_YAML), "--dry-run", "--set", f"results_dir={tmp_path}",
                     "--set", "train_size=10", "--set", "val_size=5",
                     "--set", "max_prompt_tokens=100000", "--set", "max_target_tokens=10000",
                     "--set", "max_seq_length=200000"])
    assert code == 0
    assert loaded == ["unsloth/Qwen2.5-3B-Instruct-bnb-4bit"]
    stats = json.loads(capsys.readouterr().out)
    assert sum(v["kept"] for v in stats["train"].values()) == 10
    run_dir = tmp_path / "sft_4060"
    assert len((run_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()) == 10
    assert len((run_dir / "sft_val.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    assert (run_dir / "dataset_stats.json").is_file()
    assert not (run_dir / "train_config.yaml").exists()      # a dry run starts no training run
