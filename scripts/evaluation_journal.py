"""Durable scenario-level evaluation progress with an exclusive process lock."""

import json
import math
import os
from pathlib import Path


def atomic_write(path: Path, text: str) -> None:
    """Replace one artifact only after its entire UTF-8 content is durable."""
    pending = path.with_name(path.name + ".pending")
    with pending.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


class EvaluationJournal:
    """One locked run; recover only complete, validated scenario frames.

    The lock file is intentionally retained. OS advisory locks release on process
    termination, avoiding stale sentinel files and unlink/recreate writer races.
    """

    def __init__(self, folder: Path, identity: dict, scenario_ids, *, resume: bool):
        self.folder = Path(folder)
        self.identity = json.loads(json.dumps(identity, allow_nan=False))
        self.ids = list(scenario_ids)
        if len(self.ids) != len(set(self.ids)):
            raise ValueError("Evaluation requires unique scenario IDs")
        self.resume = resume
        self.frames = []
        self.state = {}
        self._lock = None
        self._locked = False

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = (self.folder / ".evaluation.lock").open("a+b")
        try:
            self._acquire()
            self._load()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _acquire(self):
        if os.name == "nt":
            import msvcrt

            self._lock.seek(0, os.SEEK_END)
            if self._lock.tell() == 0:
                self._lock.write(b"0")
                self._lock.flush()
            self._lock.seek(0)
            try:
                msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("Evaluation run has an active writer") from exc
        else:
            import fcntl

            try:
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("Evaluation run has an active writer") from exc
        self._locked = True

    def __exit__(self, exc_type, exc, traceback):
        if self._lock is not None:
            try:
                if self._locked:
                    if os.name == "nt":
                        import msvcrt

                        self._lock.seek(0)
                        msvcrt.locking(self._lock.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock.close()
                self._lock = None
                self._locked = False

    def _load(self):
        state_path = self.folder / "run_state.json"
        if not self.resume:
            existing = [p for p in self.folder.iterdir() if p.name != ".evaluation.lock"]
            if existing:
                raise ValueError("Run already exists; use --resume for a compatible journal or choose a new run_name")
            self.state = {"schema_version": 1, "identity": self.identity,
                          "status": "running", "failed_attempts": 0}
            self._save_state()
            return
        if not state_path.is_file():
            raise ValueError("Cannot resume legacy or nonexistent results without run_state.json; choose a new run_name")
        try:
            self.state = json.loads(state_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError("Cannot read evaluation run state") from exc
        if (not isinstance(self.state, dict) or self.state.get("schema_version") != 1
                or self.state.get("identity") != self.identity):
            raise ValueError("Resume identity mismatch: data, scorer, selection or backend settings changed")
        journal = self.folder / "journal.jsonl"
        if not journal.exists():
            if self.state.get("status") == "complete":
                raise ValueError("Completed evaluation journal is missing")
            return
        valid_end = 0
        with journal.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # interruption during the last write: discard only this tail
                try:
                    frame = json.loads(line)
                    self._validate(frame, len(self.frames))
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError("Corrupt or out-of-order evaluation journal") from exc
                self.frames.append(frame)
                valid_end = stream.tell()
        if self.state.get("status") == "complete" and len(self.frames) != len(self.ids):
            raise ValueError("Completed evaluation journal is incomplete")
        if journal.stat().st_size != valid_end:
            with journal.open("r+b") as stream:
                stream.truncate(valid_end)
                stream.flush()
                os.fsync(stream.fileno())

    def _validate(self, frame: dict, position: int):
        if (not isinstance(frame, dict) or position >= len(self.ids)
                or frame.get("scenario_id") != self.ids[position]):
            raise ValueError("Wrong scenario position in journal")
        rows = frame.get("rows")
        if not isinstance(rows, list) or not isinstance(frame.get("skipped"), bool):
            raise ValueError("Invalid journal frame")
        if self.identity.get("requires_backend_state") and frame.get("backend_state") is None:
            raise ValueError("Missing backend continuation state in journal")
        if frame["skipped"]:
            if rows:
                raise ValueError("Skipped scenario contains completions")
            return
        expected = self.identity.get("backend", {}).get("samples", self.identity.get("samples", 1))
        if len(rows) != expected:
            raise ValueError("Incomplete samples in journal")
        for index, row in enumerate(rows):
            if (not isinstance(row, dict) or row.get("scenario_id") != frame["scenario_id"]
                    or row.get("sample") != index or not isinstance(row.get("completion"), str)
                    or not isinstance(row.get("score"), dict)):
                raise ValueError("Invalid completion row in journal")
            difficulty = row.get("difficulty")
            if not isinstance(difficulty, int) or isinstance(difficulty, bool) or difficulty < 1:
                raise ValueError("Missing or invalid journal difficulty")
            expected_difficulties = self.identity.get("scenario_difficulties")
            if expected_difficulties is not None and difficulty != expected_difficulties[position]:
                raise ValueError("Journal difficulty does not match selected scenario")
            for key in ("composite", "correct_final_state", "no_contradictions", "conflict_identification",
                        "efficiency", "format_compliance"):
                value = row["score"].get(key)
                if (not isinstance(value, (int, float)) or isinstance(value, bool)
                        or not 0 <= value <= 1 or not math.isfinite(value)):
                    raise ValueError("Missing or invalid journal score")
            if not isinstance(row["score"].get("format_ok"), bool):
                raise ValueError("Missing journal format status")

    def append(self, frame: dict):
        self._validate(frame, len(self.frames))
        payload = json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n"
        with (self.folder / "journal.jsonl").open("ab") as stream:
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        self.frames.append(frame)

    def _save_state(self):
        atomic_write(self.folder / "run_state.json", json.dumps(self.state, indent=2, allow_nan=False) + "\n")

    def mark_running(self):
        (self.folder / "journal.jsonl").touch(exist_ok=True)
        if self.resume and self.state["status"] == "running":
            # Reacquiring the OS lock proves no prior writer is still active.
            self.state["abandoned_attempts"] = self.state.get("abandoned_attempts", 0) + 1
        self.state["status"] = "running"
        self._save_state()

    def mark_failed(self, error: BaseException):
        self.state.update(status="interrupted", last_error_type=type(error).__name__)
        self.state["failed_attempts"] += 1
        self._save_state()

    def mark_complete(self):
        self.state["status"] = "complete"
        self._save_state()
