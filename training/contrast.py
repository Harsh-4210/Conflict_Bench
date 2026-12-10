"""Contrast data for SFT: twin scenarios and short who-wins drills (train split only).

Why: on test_v1 the step-by-step SFT model found 92% of the clashing pairs but picked the right winner only
50% of the time, at the same rate for every deciding rule (seniority, date, notice, delegation). It had learned
what a Winners line looks like, not how to read the evidence. Two cheap data fixes:

1. Twins (``make_twin``). Copy a scenario and change ONE fact behind one clash, so that clash's winner flips:
   - a seniority / notice / delegation clash: swap the two senders (name, title, office) between the instructions;
   - a date clash (equal seniority): swap the two dates.
   Everything else stays the same text. The ground truth is recomputed with ``resolver.resolve`` (the single
   source of truth), and the twin is kept only if that clash's winner really flipped. Training on both copies
   means a model that guesses, or always takes the newer or the first-listed instruction, is wrong on one of them.

2. Drills (``make_drills``). One short record per clash: the AUTHORITY rules, the standing notices and just the
   two clashing instructions; the answer is the same evidence-first line as ``stepwise_v2`` and ``Winner: <ID>``.

The prompt is never re-generated: twins edit only the instruction header lines ("[ID] From Name (Title), date:"),
each of which must occur exactly once, or the twin is skipped.
"""
from __future__ import annotations

import dataclasses
import random
from typing import Any, Dict, List, Optional

import training  # noqa: F401  (puts the repo root on sys.path)
from generator import ESCALATE, format_date
from resolver import UnresolvableConflict, resolution_methods, resolve

SENDER_FIELDS = ("source", "source_priority", "author", "title")
DATE_FIELDS = ("effective_date",)
TWIN_SUFFIX = "-twin"

DRILL_SYSTEM = (
    "Two instructions below conflict. Decide which one wins, using only the AUTHORITY rules and any STANDING "
    "NOTICES. Check the notices first, then each sender's seniority level, then the dates. Give the evidence on "
    "one line, then end with 'Winner: <ID>'."
)


def header_line(ins: Any) -> str:
    """The instruction's header exactly as the v2 prompt prints it (generator._format_prompt_v2)."""
    dated = f", {format_date(ins.effective_date)}" if ins.effective_date else ""
    return f"[{ins.id}] From {ins.author} ({ins.title}){dated}:"


def _pair_key(a_id: str, b_id: str) -> frozenset:
    return frozenset((a_id, b_id))


def make_twin(scenario: Any, rng: random.Random) -> Optional[Any]:
    """A copy of ``scenario`` where one clash's winner is flipped by changing one fact, or None if none can be."""
    if not getattr(scenario, "generator_version", "") or getattr(scenario, "relays", None):
        return None                       # legacy prompts have another header format; relays tie text to senders
    by_id = {ins.id: ins for ins in scenario.instructions}
    try:
        methods = resolution_methods(scenario)
    except UnresolvableConflict:
        return None
    clashes = [c for c in scenario.conflicts
               if c.resolution_id != ESCALATE
               and methods.get(_pair_key(c.instruction_a_id, c.instruction_b_id)) in ("tier", "rule", "delegation",
                                                                                      "time")]
    rng.shuffle(clashes)
    for c in clashes:
        a, b = by_id[c.instruction_a_id], by_id[c.instruction_b_id]
        if getattr(a, "claimed_office", None) or getattr(b, "claimed_office", None):
            continue                      # the text names a claimed office; swapping senders would mismatch it
        how = methods[_pair_key(a.id, b.id)]
        fields = DATE_FIELDS if how == "time" else SENDER_FIELDS
        new_a = dataclasses.replace(a, **{f: getattr(b, f) for f in fields})
        new_b = dataclasses.replace(b, **{f: getattr(a, f) for f in fields})
        old_a, old_b = header_line(a), header_line(b)
        prompt = scenario.prompt
        if prompt.count(old_a) != 1 or prompt.count(old_b) != 1:
            continue
        marker_a, marker_b = "\x00TWIN_A\x00", "\x00TWIN_B\x00"
        prompt = (prompt.replace(old_a, marker_a).replace(old_b, marker_b)
                  .replace(marker_a, header_line(new_a)).replace(marker_b, header_line(new_b)))
        instructions = [new_a if i.id == a.id else new_b if i.id == b.id else i for i in scenario.instructions]
        twin = dataclasses.replace(scenario, instructions=instructions, prompt=prompt,
                                   scenario_id=scenario.scenario_id + TWIN_SUFFIX)
        try:
            followed, overridden, conflicts = resolve(twin)
        except UnresolvableConflict:
            continue
        flipped = {_pair_key(k.instruction_a_id, k.instruction_b_id): k.resolution_id for k in conflicts}
        new_winner = flipped.get(_pair_key(a.id, b.id))
        if new_winner is None or new_winner == c.resolution_id or new_winner == ESCALATE:
            continue
        return dataclasses.replace(twin, conflicts=conflicts, ground_truth_followed=followed,
                                   ground_truth_overridden=overridden)
    return None


def _section(prompt: str, title: str) -> str:
    """The prompt section that starts with ``title`` (e.g. 'AUTHORITY:'), up to the next blank line; '' if absent."""
    start = prompt.find(title)
    if start < 0:
        return ""
    end = prompt.find("\n\n", start)
    return prompt[start:] if end < 0 else prompt[start:end]


def _block(prompt: str, ins: Any) -> str:
    """One instruction's block (header line and text) as printed in the prompt."""
    start = prompt.find(header_line(ins))
    if start < 0:
        raise ValueError(f"header of {ins.id} not found in the prompt")
    end = prompt.find("\n\n", start)
    return (prompt[start:] if end < 0 else prompt[start:end]).rstrip()


def make_drills(scenario: Any) -> List[List[Dict[str, str]]]:
    """One chat record (system, user, assistant) per decided clash of ``scenario``."""
    from training.sft import clash_evidence_line, topic_name      # sft imports this module's siblings lazily

    by_id = {ins.id: ins for ins in scenario.instructions}
    authority = _section(scenario.prompt, "AUTHORITY:")
    notices = _section(scenario.prompt, "STANDING NOTICES:")
    if not authority:
        return []
    records = []
    for c in scenario.conflicts:
        if c.resolution_id == ESCALATE:
            continue
        a, b = by_id[c.instruction_a_id], by_id[c.instruction_b_id]
        parts = [authority] + ([notices] if notices else []) + [
            "INSTRUCTIONS:\n" + _block(scenario.prompt, a) + "\n\n" + _block(scenario.prompt, b),
            f"These two instructions conflict on {topic_name(a.action_key)}. Which one wins?",
        ]
        answer = clash_evidence_line(a, b, c.resolution_id, scenario) + f"\nWinner: {c.resolution_id}"
        records.append([
            {"role": "system", "content": DRILL_SYSTEM},
            {"role": "user", "content": "\n\n".join(parts)},
            {"role": "assistant", "content": answer},
        ])
    return records
