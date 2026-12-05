"""Durable evaluation continuation; fixtures make no model or network requests."""

import json

import pytest

from scenario_io import load_scenarios
from scripts import evaluate
from scripts.backends import StrategyBackend


class RecordingBackend:
    def __init__(self, fail_on=None, skip=None, model="fixture"):
        self.fail_on = fail_on
        self.skip = skip
        self.model = model
        self.calls = []

    def complete(self, scenario):
        self.calls.append(scenario.scenario_id)
        if scenario.scenario_id == self.fail_on:
            raise RuntimeError("sensitive exception text must not be logged")
        return None if scenario.scenario_id == self.skip else ["{}"]

    def describe(self):
        return {"backend": "model", "model": self.model, "samples": 1, "greedy": True}


def dataset(tmp_path):
    path = evaluate.generate_dataset(3, 7, tmp_path)
    return path, load_scenarios(path)


def run(backend, scenarios, path, root, resume=False):
    return evaluate.run_evaluation(backend, scenarios, "run", root, path, resume=resume)


def test_interruption_retains_first_case_and_resume_only_completes_remaining(tmp_path):
    path, scenarios = dataset(tmp_path)
    backend = RecordingBackend(fail_on=scenarios[1].scenario_id)
    with pytest.raises(RuntimeError):
        run(backend, scenarios, path, tmp_path)
    folder = tmp_path / "run"
    assert not (folder / "summary.json").exists()
    frames = (folder / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(frames) == 1
    assert json.loads(frames[0])["scenario_id"] == scenarios[0].scenario_id
    assert "sensitive" not in (folder / "run_state.json").read_text(encoding="utf-8")
    recovered = RecordingBackend()
    summary = run(recovered, scenarios, path, tmp_path, resume=True)
    assert recovered.calls == [s.scenario_id for s in scenarios[1:]]
    assert summary["n"] == 3 and summary["run_status"] == "complete"
    assert summary["failed_attempts"] == 1
    rows = [json.loads(line) for line in (folder / "completions.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and len({row["scenario_id"] for row in rows}) == 3


def test_resume_preserves_prompt_skips_and_is_noop_after_completion(tmp_path):
    path, scenarios = dataset(tmp_path)
    first = RecordingBackend(skip=scenarios[0].scenario_id)
    original = run(first, scenarios, path, tmp_path)
    second = RecordingBackend()
    resumed = run(second, scenarios, path, tmp_path, resume=True)
    assert second.calls == []
    assert original == resumed
    assert resumed["skipped_too_long"] == 1 and resumed["n"] == 2


def test_existing_results_are_not_overwritten_or_migrated_implicitly(tmp_path):
    path, scenarios = dataset(tmp_path)
    folder = tmp_path / "run"
    folder.mkdir()
    original = b'{"old": true}\n'
    (folder / "summary.json").write_bytes(original)
    for resume in (False, True):
        backend = RecordingBackend()
        with pytest.raises(ValueError):
            run(backend, scenarios, path, tmp_path, resume=resume)
        assert backend.calls == []
        assert (folder / "summary.json").read_bytes() == original


@pytest.mark.parametrize("change", ["backend", "selection", "data"])
def test_incompatible_resume_is_rejected_before_inference(tmp_path, change):
    path, scenarios = dataset(tmp_path)
    run(RecordingBackend(), scenarios, path, tmp_path)
    backend = RecordingBackend(model="different" if change == "backend" else "fixture")
    selected = list(reversed(scenarios)) if change == "selection" else scenarios
    if change == "data":
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="identity"):
        run(backend, selected, path, tmp_path, resume=True)
    assert backend.calls == []


def test_truncated_tail_is_discarded_but_complete_frames_are_retained(tmp_path):
    path, scenarios = dataset(tmp_path)
    with pytest.raises(RuntimeError):
        run(RecordingBackend(fail_on=scenarios[1].scenario_id), scenarios, path, tmp_path)
    journal = tmp_path / "run" / "journal.jsonl"
    with journal.open("ab") as stream:
        stream.write(b'{"scenario_id":"incomplete')
    backend = RecordingBackend()
    summary = run(backend, scenarios, path, tmp_path, resume=True)
    assert backend.calls == [s.scenario_id for s in scenarios[1:]]
    assert summary["n"] == 3
    assert len(journal.read_text().splitlines()) == 3


def test_complete_corrupt_or_duplicate_frame_is_rejected(tmp_path):
    path, scenarios = dataset(tmp_path)
    run(RecordingBackend(), scenarios, path, tmp_path)
    journal = tmp_path / "run" / "journal.jsonl"
    with journal.open("ab") as stream:
        stream.write(journal.read_bytes().splitlines(keepends=True)[0])
    backend = RecordingBackend()
    with pytest.raises(ValueError, match="journal"):
        run(backend, scenarios, path, tmp_path, resume=True)
    assert backend.calls == []


def test_random_strategy_resume_matches_uninterrupted_completions(tmp_path):
    path, scenarios = dataset(tmp_path)
    expected = tmp_path / "expected"
    run(StrategyBackend("random_half", seed=41), scenarios, path, expected)
    interrupted = StrategyBackend("random_half", seed=41)
    original_complete = interrupted.complete

    def fail_second(scenario):
        if scenario.scenario_id == scenarios[1].scenario_id:
            raise RuntimeError("interrupted")
        return original_complete(scenario)

    interrupted.complete = fail_second
    with pytest.raises(RuntimeError):
        run(interrupted, scenarios, path, tmp_path)
    run(StrategyBackend("random_half", seed=41), scenarios, path, tmp_path, resume=True)
    assert (tmp_path / "run" / "completions.jsonl").read_bytes() == (expected / "run" / "completions.jsonl").read_bytes()


@pytest.mark.parametrize("name", ["../escape", ".", "..", "...", "run."])
def test_run_directory_cannot_escape_output_root(tmp_path, name):
    path, scenarios = dataset(tmp_path)
    backend = RecordingBackend()
    with pytest.raises(ValueError, match="run_name"):
        evaluate.run_evaluation(backend, scenarios, name, tmp_path, path)
    assert backend.calls == []


def test_journal_lock_rejects_second_writer_and_releases_on_exit(tmp_path):
    from scripts.evaluation_journal import EvaluationJournal

    folder = tmp_path / "locked"
    with EvaluationJournal(folder, {"samples": 1}, ["A"], resume=False):
        with pytest.raises(ValueError, match="active"):
            with EvaluationJournal(folder, {"samples": 1}, ["A"], resume=True):
                pass
    with EvaluationJournal(folder, {"samples": 1}, ["A"], resume=True) as journal:
        assert journal.frames == []


def test_empty_selection_can_be_resumed_without_inference(tmp_path):
    path, _ = dataset(tmp_path)
    first = run(RecordingBackend(), [], path, tmp_path)
    backend = RecordingBackend()
    assert run(backend, [], path, tmp_path, resume=True) == first
    assert backend.calls == []


def test_backend_must_return_all_samples_before_case_is_committed(tmp_path):
    path, scenarios = dataset(tmp_path)
    backend = RecordingBackend()
    backend.complete = lambda scenario: []
    with pytest.raises(ValueError, match="every requested sample"):
        run(backend, scenarios, path, tmp_path)
    assert (tmp_path / "run" / "journal.jsonl").read_bytes() == b""
    assert not (tmp_path / "run" / "summary.json").exists()


def test_unfinished_summary_cannot_enter_leaderboard(tmp_path):
    from scripts.make_leaderboard import load_summaries

    folder = tmp_path / "unfinished"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"run_status": "interrupted"}), encoding="utf-8")
    assert load_summaries(tmp_path) == []


def test_summary_is_not_ranked_until_journal_completion_marker_is_durable(tmp_path):
    from scripts.make_leaderboard import load_summaries

    folder = tmp_path / "unfinished"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"run_status": "complete"}), encoding="utf-8")
    (folder / "run_state.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    assert load_summaries(tmp_path) == []


@pytest.mark.parametrize("mutation", ["score", "difficulty", "rng"])
def test_malformed_terminated_frame_fails_before_any_further_inference(tmp_path, mutation):
    path, scenarios = dataset(tmp_path)
    backend = StrategyBackend("random_half", seed=41)
    original = backend.complete

    def fail_second(sc):
        if sc.scenario_id == scenarios[1].scenario_id:
            raise RuntimeError("interrupted")
        return original(sc)

    backend.complete = fail_second
    with pytest.raises(RuntimeError):
        run(backend, scenarios, path, tmp_path)
    journal = tmp_path / "run" / "journal.jsonl"
    frame = json.loads(journal.read_text())
    if mutation == "score":
        frame["rows"][0]["score"] = {}
    elif mutation == "difficulty":
        frame["rows"][0].pop("difficulty")
    else:
        frame.pop("backend_state")
    journal.write_text(json.dumps(frame) + "\n", encoding="utf-8")
    restored = StrategyBackend("random_half", seed=41)
    restored.complete = lambda sc: pytest.fail("inference before validation")
    with pytest.raises(ValueError, match="journal"):
        run(restored, scenarios, path, tmp_path, resume=True)


def test_abandoned_running_attempt_is_counted_on_resume(tmp_path):
    path, scenarios = dataset(tmp_path)
    with pytest.raises(RuntimeError):
        run(RecordingBackend(fail_on=scenarios[1].scenario_id), scenarios, path, tmp_path)
    state_path = tmp_path / "run" / "run_state.json"
    state = json.loads(state_path.read_text())
    state.update(status="running", failed_attempts=0)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    summary = run(RecordingBackend(), scenarios, path, tmp_path, resume=True)
    assert summary["failed_attempts"] == 0
    assert summary["abandoned_attempts"] == 1


def test_finalization_preserves_initial_scorer_fingerprint(tmp_path, monkeypatch):
    path, scenarios = dataset(tmp_path)
    original = evaluate.evaluation_provenance
    calls = []

    def capture(*args, **kwargs):
        calls.append(True)
        assert len(calls) == 1, "must not re-read scorer sources at finalization"
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluate, "evaluation_provenance", capture)
    summary = run(RecordingBackend(), scenarios, path, tmp_path)
    assert len(summary["scorer_sha256"]) == 64


def test_concurrent_generation_uses_different_work_files(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock

    original = evaluate.save_scenarios
    barrier = Barrier(2)
    guard = Lock()
    paths = []

    def save(path, scenarios):
        with guard:
            paths.append(path)
        original(path, scenarios)
        barrier.wait(timeout=10)

    monkeypatch.setattr(evaluate, "save_scenarios", save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(evaluate.generate_dataset, 3, 7, tmp_path, split)
                   for split in ("train", "test")]
        train, test = [future.result(timeout=15) for future in futures]
    assert paths[0] != paths[1]
    assert all(sc.split == "train" for sc in load_scenarios(train))
    assert all(sc.split == "test" for sc in load_scenarios(test))
