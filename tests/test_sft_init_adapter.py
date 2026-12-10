"""GRPO warm start from the SFT adapter: the config side of ``init_adapter``, checked on CPU (no torch / peft)."""

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

import training.train_grpo as tg
from training.config import ConfigError, SFTTrainConfig, TrainConfig, config_from_dict, load_config
from training.train_grpo import AdapterError, check_init_adapter

ROOT = Path(__file__).resolve().parent.parent
GRPO_YAML = ROOT / "configs" / "grpo_4060.yaml"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def make_adapter(path: Path, r=16, alpha=16, targets=TARGETS, base="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
                 weights="adapter_model.safetensors"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": r, "lora_alpha": alpha, "target_modules": targets,
        "base_model_name_or_path": base}), encoding="utf-8")
    if weights:
        (path / weights).write_bytes(b"not read by the CPU check")
    return path


def grpo_cfg(**over):
    return load_config(GRPO_YAML, over)


def test_default_is_null_in_every_grpo_config_and_the_dataclass():
    assert TrainConfig().init_adapter is None
    # Configs named *_stepwise* deliberately start from an SFT adapter (e.g. grpo_4060_stepwise.yaml).
    for path in sorted((ROOT / "configs").glob("grpo_*.yaml")):
        if "stepwise" in path.stem:
            continue
        assert load_config(path).init_adapter is None, path
    assert check_init_adapter(grpo_cfg()) is None       # unset: nothing to check, original behaviour


def test_set_override_parses_and_null_resets(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "training.train_grpo", "--config", "configs/grpo_4060.yaml", "--check-config",
         "--set", "init_adapter=conflictbench-grpo-output/sft_4060/final"],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["init_adapter"] == "conflictbench-grpo-output/sft_4060/final"
    assert grpo_cfg(init_adapter=None).init_adapter is None


@pytest.mark.parametrize("bad", ["", "   ", 5, ["a"], True])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ConfigError, match="init_adapter"):
        config_from_dict({"init_adapter": bad})


def test_sft_config_has_no_init_adapter_key():
    with pytest.raises(ConfigError, match="Unknown config key"):
        config_from_dict({"init_adapter": "x"}, cls=SFTTrainConfig)


def test_matching_adapter_is_accepted(tmp_path):
    ad = make_adapter(tmp_path / "final")
    assert check_init_adapter(grpo_cfg(init_adapter=str(ad))) == ad / "adapter_model.safetensors"
    ad_bin = make_adapter(tmp_path / "bin", weights="adapter_model.bin")
    assert check_init_adapter(grpo_cfg(init_adapter=str(ad_bin))).name == "adapter_model.bin"


def test_target_order_does_not_matter(tmp_path):
    ad = make_adapter(tmp_path / "final", targets=list(reversed(TARGETS)))
    assert check_init_adapter(grpo_cfg(init_adapter=str(ad))) is not None


@pytest.mark.parametrize("kwargs, msg", [
    ({"r": 8}, "lora_r"),
    ({"alpha": 32}, "lora_alpha"),
    ({"targets": ["q_proj", "v_proj"]}, "lora_target_modules"),
    ({"weights": None}, "adapter_model"),
])
def test_mismatched_or_incomplete_adapter_is_refused(tmp_path, kwargs, msg):
    ad = make_adapter(tmp_path / "final", **kwargs)
    with pytest.raises(AdapterError, match=msg):
        check_init_adapter(grpo_cfg(init_adapter=str(ad)))


def test_missing_directory_or_config_is_refused(tmp_path):
    with pytest.raises(AdapterError, match="not a directory"):
        check_init_adapter(grpo_cfg(init_adapter=str(tmp_path / "nope")))
    (tmp_path / "empty").mkdir()
    with pytest.raises(AdapterError, match="adapter_config.json"):
        check_init_adapter(grpo_cfg(init_adapter=str(tmp_path / "empty")))
    bad = make_adapter(tmp_path / "bad")
    (bad / "adapter_config.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(AdapterError, match="JSON object"):
        check_init_adapter(grpo_cfg(init_adapter=str(bad)))


def test_other_base_model_only_warns(tmp_path, caplog):
    ad = make_adapter(tmp_path / "final", base="unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit")
    with caplog.at_level(logging.WARNING, logger="conflictbench.train"):
        assert check_init_adapter(grpo_cfg(init_adapter=str(ad))) is not None
    assert "trained on base" in caplog.text


def test_train_fails_before_writing_artifacts_or_loading_a_model(tmp_path):
    cfg = grpo_cfg(init_adapter=str(tmp_path / "missing"), results_dir=str(tmp_path / "results"))
    with pytest.raises(AdapterError):
        tg.train(cfg)
    assert not (tmp_path / "results").exists()
    assert "unsloth" not in sys.modules


def test_cli_reports_a_bad_adapter_with_exit_code_2(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "training.train_grpo", "--config", "configs/grpo_4060.yaml",
         "--set", f"init_adapter={tmp_path / 'missing'}", "--set", f"results_dir={tmp_path / 'r'}"],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 2, result.stderr
    assert "init_adapter" in result.stderr
    assert not (tmp_path / "r").exists()


def test_sft_4060_output_is_a_valid_init_adapter_for_grpo_4060(tmp_path):
    """What the SFT run saves (r/alpha/targets from sft_4060.yaml) passes GRPO's check."""
    s = load_config(ROOT / "configs" / "sft_4060.yaml", cls=SFTTrainConfig)
    ad = make_adapter(tmp_path / "final", r=s.lora_r, alpha=s.lora_alpha, targets=s.lora_target_modules,
                      base=s.model)
    assert check_init_adapter(grpo_cfg(init_adapter=str(ad))) is not None
