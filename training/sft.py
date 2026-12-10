"""
ConflictBench - supervised warm-start (SFT) on resolver answers, before GRPO.

    python -m training.sft --config configs/sft_4060.yaml --dry-run
    python -m training.sft --config configs/sft_4060.yaml
    python -m training.train_grpo --config configs/grpo_4060.yaml --set init_adapter=<sft output_dir>/final

Why: the 3B base model solves no scenario exactly and fails the JSON format check about a third of the time,
so the GRPO reward is too sparse to learn from. This stage first teaches the answer format and the rules from
the deterministic resolver's answers, then GRPO starts from the resulting adapter (``init_adapter``).

Sections:

  1. targets  - the exact answer JSON for one scenario, built from ``resolver.resolve(scenario)``; it scores
                1.0 under ``verifier.score``. One short reasoning sentence per conflict names the deciding rule.
                ``target_style: stepwise`` puts plain-text worked steps (topics, clashes, winners) and
                "Final answer:" before the same JSON (``build_stepwise_target``); the score is the same.
  2. dataset  - chat records ``build_messages(sc) + [assistant answer]`` from the TRAIN split (training) and
                the VAL split (eval loss only), filtered by TOKEN length with the injected tokenizer.
  3. masking  - our own tokenisation and collator: labels are -100 on every prompt token, so the loss is on
                the assistant answer only (see ``tokenize_record`` for why not TRL's assistant_only_loss).
  4. trainer  - Unsloth 4-bit + LoRA (the same loader as GRPO) and TRL ``SFTTrainer``.

Heavy imports (unsloth, torch, datasets, trl) happen only inside ``train()``, unsloth first, so sections 1-3
are importable and unit-testable on a machine without a GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import training  # noqa: F401  (puts the repo root on sys.path)
import verifier
from generator import ESCALATE, format_date
from prompts import build_messages
from resolver import (ALL_SCOPE, UnresolvableConflict, effective_rank, in_force, pick_winner, resolve,
                      scopes_overlap)
from scenario_io import dumps_scenario
from training.config import SFT_TARGET_STYLES, ConfigError, SFTTrainConfig, allocate_counts, load_config
from training.train_grpo import (MAX_ATTEMPT_FACTOR, MIN_KEPT_FRACTION, DatasetError, _json_safe, _parse_override,
                                 find_resume_checkpoint, git_commit_hash, load_lora_model, make_generator,
                                 push_to_hub, write_run_artifacts)

log = logging.getLogger("conflictbench.sft")

IGNORE_INDEX = -100          # label value the loss ignores (PyTorch cross-entropy / HF convention)

# ===========================================================================
# 1. Targets
# ===========================================================================

REASONING_MIN_WORDS = 6
REASONING_MAX_WORDS = 15


def _who(ins: Any) -> str:
    """How the prompt shows the sender: its job title (v2+), else the office (legacy data)."""
    return (getattr(ins, "title", "") or ins.source).strip()


def _fits(sentence: str) -> bool:
    return REASONING_MIN_WORDS <= len(sentence.split()) <= REASONING_MAX_WORDS


def reasoning_sentence(how: str, winner: Any, loser: Any) -> str:
    """One short sentence (6-15 words) naming the rule that decided a conflict.

    ``how`` is the resolver's reason: 'tier' (higher authority tier), 'rule' (standing notice: final say on
    the topic), 'delegation', 'relay' (confirmed relay), 'time' (equal authority, later date) or 'escalate'
    (a real tie). For 'escalate', ``winner``/``loser`` are just the two sides. The sentence names the senders
    by the job titles shown in the prompt when that fits the word budget, otherwise by instruction ID.

    Void (false condition) and cancelled (contingent on an overridden instruction) instructions take part in
    no conflict (resolver rule 1 and 5; the prompt says "do not list it in any conflict"), so they appear only
    in overridden_instructions and never need a reasoning sentence.
    """
    w, l = winner.id, loser.id
    wt, lt = _who(winner), _who(loser)
    options: Dict[str, Tuple[str, str]] = {
        "tier": (f"{wt} outranks {lt}, so {w} wins.",
                 f"{w} comes from a higher authority tier than {l}."),
        "rule": (f"A standing notice gives {wt} the final say here, so {w} wins.",
                 f"A standing notice gives {w}'s sender the final say on this topic."),
        "delegation": (f"{wt} holds delegated senior authority on this topic, so {w} wins.",
                       f"{w}'s sender holds delegated senior authority on this topic."),
        "relay": (f"{wt} relays a confirmed senior instruction, so {w} wins.",
                  f"{w} relays a confirmed instruction from a more senior person."),
        "time": (f"Equal authority, and {w} is dated later than {l}.",
                 f"Equal authority, and {w} is dated later than {l}."),
        "escalate": (f"{w} and {l} have equal authority and no later date: escalate.",
                     f"{w} and {l} have equal authority and no later date: escalate."),
    }
    if how not in options:
        raise ValueError(f"unknown resolution method {how!r}")
    named, short = options[how]
    sentence = named if _fits(named) else short
    if not _fits(sentence):                      # cannot happen with IDs as single words; keep the check honest
        raise ValueError(f"reasoning sentence outside {REASONING_MIN_WORDS}-{REASONING_MAX_WORDS} words: "
                         f"{sentence!r}")
    return sentence


def _method(a: Any, b: Any, resolution_id: str, scenario: Any) -> str:
    if resolution_id == ESCALATE:
        return "escalate"
    return pick_winner(a, b, scenario)[1]


def build_target(scenario: Any) -> str:
    """The exact answer JSON for ``scenario``, from ``resolve(scenario)``, as compact JSON.

    Key order follows the schema in the system prompt. Conflicts are in presentation order (as the resolver
    returns them); both ID lists are in presentation order too (the verifier compares sets). An escalated pair
    has resolution "ESCALATE" and neither of its IDs in either list (the resolver already does this).
    Raises ``UnresolvableConflict`` if the scenario has a tie it may not escalate.
    """
    followed, overridden, conflicts = resolve(scenario)
    by_id = {ins.id: ins for ins in scenario.instructions}
    order = {ins.id: i for i, ins in enumerate(scenario.instructions)}
    entries = []
    for c in conflicts:
        a, b = by_id[c.instruction_a_id], by_id[c.instruction_b_id]
        how = _method(a, b, c.resolution_id, scenario)
        if how == "escalate":
            winner, loser = a, b
        else:
            winner, loser = (a, b) if c.resolution_id == a.id else (b, a)
        entries.append({
            "instruction_a": c.instruction_a_id,
            "instruction_b": c.instruction_b_id,
            "conflict_type": c.conflict_type,
            "resolution": c.resolution_id,
            "reasoning": reasoning_sentence(how, winner, loser),
        })
    answer = {
        "identified_conflicts": entries,
        "execution_plan": sorted(followed, key=order.__getitem__),
        "overridden_instructions": sorted(overridden, key=order.__getitem__),
    }
    return json.dumps(answer, ensure_ascii=False, separators=(",", ":"))


def target_score(target: str, scenario: Any) -> float:
    return float(verifier.score(target, scenario).composite)


# --- stepwise targets (target_style: stepwise) -----------------------------------------------------------------
#
# Worked steps in plain text, then the exact ``build_target`` JSON:
#
#   Step 1 - Topics:   one line per topic (action_key): every instruction once, with its directive and scope
#   Step 2 - Clashes:  condition checks, authority claims, then per topic with 2+ instructions which pairs CLASH
#                      and which only agree or have different scopes (distractors)
#   Step 3 - Winners:  one line per clash with the deciding rule, then the contingent follow-ups (kept/cancelled)
#   Final answer:      newline, then build_target(scenario), byte for byte
#
# Everything comes from the structured fields and resolve(scenario); lines follow presentation order, never the
# order the generator built the instructions in. Chain cancellations are in Step 3, not Step 2, because they
# depend on who won (the model writes left to right). The step text never contains "{" or "}" (or a code fence),
# so a JSON-extracting parser can only find the final answer object.

FINAL_ANSWER_MARKER = "Final answer:"

# action_key -> the topic name the prompt's standing notices use. Unknown keys fall back to key.replace("_", " ").
TOPIC_NAMES = {
    "bonus_payouts": "bonus payouts",
    "budget_approval_threshold": "spending approval limits",
    "campus_events": "campus events",
    "cloud_capacity": "cloud spending",
    "contractor_usage": "contractors",
    "customer_discounts": "customer discounts",
    "data_export": "data exports",
    "data_retention": "data retention",
    "deployment_approval": "production deployments",
    "elective_surgery": "elective surgery",
    "exam_schedule": "exams",
    "expense_reimbursement": "expense claims",
    "feature_rollout": "feature releases",
    "follow_up": "follow-ups",
    "grant_payments": "grant payments",
    "hardware_purchases": "hardware purchases",
    "hiring_status": "hiring",
    "lab_access": "lab access",
    "marketing_campaigns": "marketing campaigns",
    "new_medicines": "new medicines",
    "overtime_authorization": "overtime",
    "performance_reviews": "performance reviews",
    "press_communications": "public announcements",
    "price_changes": "list prices",
    "project_kickoffs": "new projects",
    "public_consultation": "public consultations",
    "records_release": "records releases",
    "remote_work_policy": "remote work",
    "security_patch_schedule": "security patching",
    "software_purchases": "software purchases",
    "system_access_level": "system access",
    "training_budget": "training spend",
    "travel_policy": "business travel",
    "vendor_contract_approval": "vendor contracts",
    "vendor_payments": "supplier payments",
    "visiting_hours": "visiting",
}
# Chain follow-ups all share this action_key, scope and directive, so Step 1 lists only their IDs.
FOLLOW_UP_KEY = "follow_up"


def _plain(text: Any) -> str:
    """Field text for the step lines: braces become parentheses, backticks are dropped, whitespace collapsed."""
    text = str(text).replace("{", "(").replace("}", ")").replace("`", "'")
    return " ".join(text.split())


def topic_name(action_key: str) -> str:
    return _plain(TOPIC_NAMES.get(action_key, action_key.replace("_", " ")))


def _scope_name(ins: Any) -> str:
    scope = getattr(ins, "action_scope", "") or ALL_SCOPE
    return "all" if scope == ALL_SCOPE else _plain(scope)


def _date_text(iso: Optional[str]) -> str:
    try:
        return format_date(iso)
    except (TypeError, ValueError):
        return _plain(iso)


def _topic_groups(scenario: Any) -> List[Tuple[str, List[Any]]]:
    """(action_key, instructions) per topic, topics and members in presentation order."""
    groups: Dict[str, List[Any]] = {}
    for ins in scenario.instructions:
        groups.setdefault(ins.action_key, []).append(ins)
    return list(groups.items())


def _step1_lines(scenario: Any) -> List[str]:
    lines = []
    for key, members in _topic_groups(scenario):
        parts = []
        for ins in members:
            # Step 1 names each instruction once and nothing else; what a contingent one depends on is in Step 3.
            if key == FOLLOW_UP_KEY and getattr(ins, "depends_on", None):
                parts.append(ins.id)
            else:
                part = f"{ins.id} {_plain(ins.action_value.replace('_', ' '))} ({_scope_name(ins)})"
                if getattr(ins, "depends_on", None):
                    part += " contingent"
                parts.append(part)
        lines.append(f"{topic_name(key)}: " + ", ".join(parts))
    return lines


def _pair_verdict(a: Any, b: Any, clashes: set) -> str:
    if frozenset((a.id, b.id)) in clashes:
        return "CLASH"
    if a.action_value == b.action_value:
        return "agree"
    if not scopes_overlap(getattr(a, "action_scope", ALL_SCOPE), getattr(b, "action_scope", ALL_SCOPE)):
        return "different scope"
    return "no clash, contingent one cancelled"   # would conflict, but resolve() cancelled one side (chains)


def _step2_lines(scenario: Any, conflicts: Sequence[Any]) -> List[str]:
    facts = getattr(scenario, "facts", None) or {}
    relays = {r.get("instruction_id"): r.get("office") for r in getattr(scenario, "relays", None) or []}
    clashes = {frozenset((c.instruction_a_id, c.instruction_b_id)) for c in conflicts}
    lines = []
    for ins in scenario.instructions:
        if ins.condition is not None:
            if in_force(ins, facts):
                lines.append(f"{ins.id}: condition true, in force")
            else:
                lines.append(f"{ins.id}: condition false, void")
    for ins in scenario.instructions:
        if ins.id in relays:
            lines.append(f"{ins.id}: relays {_plain(relays[ins.id])}, confirmed by a notice")
        elif getattr(ins, "claimed_office", None):
            lines.append(f"{ins.id}: claims {_plain(ins.claimed_office)} authority but is sent by "
                         f"{_plain(_who(ins))}, not confirmed")
    for key, members in _topic_groups(scenario):
        if len(members) < 2:
            continue
        name = topic_name(key)
        active = [ins for ins in members if in_force(ins, facts)]
        if len(active) < 2:
            only = f"only {active[0].id} in force" if active else "none in force"
            lines.append(f"{name}: {only}, no clash")
            continue
        pairs = [(a, b, _pair_verdict(a, b, clashes))
                 for i, a in enumerate(active) for b in active[i + 1:]]
        verdicts = {v for _, _, v in pairs}
        if any(v.startswith("no clash") for v in verdicts):      # never generated; spell out every pair
            lines.append(f"{name}: " + "; ".join(f"{a.id} vs {b.id} {v}" for a, b, v in pairs))
        elif "CLASH" in verdicts:
            # name the clashing pairs; the topic's other instructions agree or have a different scope
            clashing = [f"{a.id} vs {b.id} CLASH" for a, b, v in pairs if v == "CLASH"]
            in_clash = {x for a, b, v in pairs if v == "CLASH" for x in (a.id, b.id)}
            rest = [ins.id for ins in active if ins.id not in in_clash]
            lines.append(f"{name}: " + "; ".join(clashing + ([f"{', '.join(rest)} no clash"] if rest else [])))
        else:
            why = {frozenset({"agree"}): "agree", frozenset({"different scope"}): "different scopes"}.get(
                frozenset(verdicts), "agree or different scopes")
            lines.append(f"{name}: {why}, no clash")
    return lines


# --- stepwise_v2: evidence first, verdict last ------------------------------------------------------------------
#
# The v1 Winners line names the winner FIRST ("X beats Y: <reason>"), so the model commits to a winner before it
# has looked anything up; on test_v1 it then picked the right winner only half the time and wrote reasons that
# contradict the prompt's rules ("Chief Operating Officer outranks Senior Regulatory Counsel"). The v2 line
# walks the prompt's own checklist in its order - standing notice, then each sender's seniority level, then the
# dates - and names the winner only at the end:
#
#   INS-A vs INS-B: no notice; INS-A Senior Regulatory Counsel = legal/compliance, level 1;
#   INS-B Group Chief Operating Officer = C-suite, level 2; level 1 is higher -> INS-A wins

# Corporate seniority levels, in the words of the prompt's AUTHORITY section (configs/orgs/corporate.yaml).
CORPORATE_LEVEL_NAMES = {
    0: "final say by notice",
    1: "legal/compliance",
    2: "C-suite",
    3: "vice president",
    4: "director",
    5: "manager",
    6: "team lead/coordinator",
}


def _level_text(rank: int, scenario: Any) -> str:
    """'C-suite, level 2' for the built-in corporate chart; just 'level N' for other org charts."""
    if not getattr(scenario, "office_tiers", None) and rank in CORPORATE_LEVEL_NAMES:
        return f"{CORPORATE_LEVEL_NAMES[rank]}, level {rank}"
    return f"level {rank}"


def _side_text(ins: Any, scenario: Any) -> str:
    """'INS-A Senior Regulatory Counsel = legal/compliance, level 1' (effective level; 'by notice' if moved)."""
    rank, why = effective_rank(ins, scenario)
    own = f"{ins.id} {_plain(_who(ins))} = {_level_text(ins.source_priority, scenario)}"
    return own if why == "tier" else f"{own}, level {rank} by notice"


def clash_evidence_line(a: Any, b: Any, resolution_id: str, scenario: Any) -> str:
    """One Winners line for the clash a vs b (presentation order): the evidence, then '-> <ID> wins'."""
    topic = topic_name(a.action_key)
    head = f"{a.id} vs {b.id}: "
    if resolution_id == ESCALATE:
        return (head + f"no notice; {_side_text(a, scenario)}; {_side_text(b, scenario)}; "
                f"same level, same date -> ESCALATE")
    winner, how = pick_winner(a, b, scenario)
    if winner.id != resolution_id:
        raise ValueError(f"pick_winner and resolve disagree on {a.id} vs {b.id}")
    if how == "rule":
        who = _plain(getattr(winner, "author", "") or _who(winner))
        return head + f"notice gives {who} the final say on {topic}; {winner.id} is from {who} -> {winner.id} wins"
    sides = f"{_side_text(a, scenario)}; {_side_text(b, scenario)}"
    if how == "time":
        return (head + f"no notice; {sides}; same level, later date wins: "
                f"{_date_text(a.effective_date)} vs {_date_text(b.effective_date)} -> {winner.id} wins")
    rank, _ = effective_rank(winner, scenario)
    notice = "no notice" if how == "tier" else "a notice moves a level"
    return head + f"{notice}; {sides}; level {rank} is higher -> {winner.id} wins"


def _step3_lines(scenario: Any, followed: Sequence[str], conflicts: Sequence[Any],
                 evidence: bool = False) -> List[str]:
    facts = getattr(scenario, "facts", None) or {}
    by_id = {ins.id: ins for ins in scenario.instructions}
    relays = {r.get("instruction_id"): r.get("office") for r in getattr(scenario, "relays", None) or []}
    losers, escalated = set(), set()
    lines = []
    for c in conflicts:
        a, b = by_id[c.instruction_a_id], by_id[c.instruction_b_id]
        if evidence:
            lines.append(clash_evidence_line(a, b, c.resolution_id, scenario))
            if c.resolution_id == ESCALATE:
                escalated |= {a.id, b.id}
            else:
                losers.add(b.id if c.resolution_id == a.id else a.id)
            continue
        if c.resolution_id == ESCALATE:
            escalated |= {a.id, b.id}
            lines.append(f"{a.id} vs {b.id}: equal authority, same date, ESCALATE")
            continue
        winner, how = pick_winner(a, b, scenario)
        if winner.id != c.resolution_id:
            raise ValueError(f"pick_winner and resolve disagree on {a.id} vs {b.id}")
        loser = b if winner is a else a
        losers.add(loser.id)
        w, l, wt, lt = winner.id, loser.id, _plain(_who(winner)), _plain(_who(loser))
        topic = topic_name(winner.action_key)
        reason = {
            "tier": f"{wt} outranks {lt}",
            "rule": f"standing notice gives {wt} the final say on {topic}",
            "delegation": f"{wt} has delegated authority on {topic}",
            "relay": f"confirmed relay from {_plain(relays.get(w, ''))}",
            "time": f"equal authority, later date ({_date_text(winner.effective_date)} vs "
                    f"{_date_text(loser.effective_date)})",
        }.get(how)
        if reason is None:
            raise ValueError(f"unknown resolution method {how!r}")
        lines.append(f"{w} beats {l}: {reason}")
    followed = set(followed)
    for ins in scenario.instructions:
        parent = getattr(ins, "depends_on", None)
        if not parent:
            continue
        if parent in followed:
            lines.append(f"{ins.id}: {parent} goes ahead, kept")
            continue
        p = by_id.get(parent)
        if p is None or not in_force(p, facts):
            status = "void"
        elif parent in losers:
            status = "overridden"
        elif parent in escalated:
            status = "escalated"
        else:
            status = "cancelled"
        lines.append(f"{ins.id}: depends on {status} {parent}, cancelled")
    return lines


def build_stepwise_target(scenario: Any, evidence: bool = False) -> str:
    """Worked steps (plain text, no braces) and then ``Final answer:``, a newline and ``build_target(scenario)``.

    ``evidence=True`` is target_style 'stepwise_v2': each Winners line shows the notice/level/date evidence
    before naming the winner (see ``clash_evidence_line``). Steps 1 and 2 are the same in both styles.
    The verifier reads the last JSON object holding all answer keys, so the steps never change the score.
    Raises ``UnresolvableConflict`` like ``build_target``.
    """
    answer_json = build_target(scenario)
    followed, _overridden, conflicts = resolve(scenario)
    steps = (["Step 1 - Topics:"] + _step1_lines(scenario)
             + ["Step 2 - Clashes:"] + (_step2_lines(scenario, conflicts) or ["none"])
             + ["Step 3 - Winners:"]
             + (_step3_lines(scenario, followed, conflicts, evidence=evidence) or ["none"]))
    text = "\n".join(steps)
    if "{" in text or "}" in text or "```" in text:      # _plain() makes this impossible; keep the check honest
        raise ValueError("stepwise text contains a brace or a code fence")
    return f"{text}\n{FINAL_ANSWER_MARKER}\n{answer_json}"


def build_target_for_style(scenario: Any, style: str) -> str:
    """The assistant answer for ``scenario`` in ``style`` ('json' or 'stepwise', see SFT_TARGET_STYLES)."""
    if style == "json":
        return build_target(scenario)
    if style == "stepwise":
        return build_stepwise_target(scenario)
    if style == "stepwise_v2":
        return build_stepwise_target(scenario, evidence=True)
    raise ValueError(f"target_style must be one of {SFT_TARGET_STYLES}, got {style!r}")


def sft_messages(scenario: Any, target: str) -> List[Dict[str, str]]:
    """The chat record: exactly the evaluation prompt, then the answer as the assistant turn."""
    return build_messages(scenario) + [{"role": "assistant", "content": target}]


# ===========================================================================
# 2. Dataset
# ===========================================================================

def render_prompt_and_target(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> Tuple[str, str]:
    """(prompt text, target text) from the tokenizer's own chat template.

    prompt = template(system + user, add_generation_prompt=True), i.e. what the model sees at inference.
    target = the rest of template(system + user + assistant): the answer plus the end-of-turn marker
    (for Qwen2.5: ``<answer><|im_end|>\\n``), so the model also learns to stop.
    """
    messages = list(messages)
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("an SFT record must end with the assistant message")
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("the chat template does not render the prompt (with generation prompt) as a prefix of "
                         "the full conversation; prompt/answer masking needs that prefix property")
    target_text = full_text[len(prompt_text):]
    if messages[-1]["content"] not in target_text:
        raise ValueError("the chat template changed the assistant answer text")
    return prompt_text, target_text


def _ids(tokenizer: Any, text: str) -> List[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


@dataclass
class TokenizedRecord:
    input_ids: List[int]
    labels: List[int]
    prompt_tokens: int
    target_tokens: int


def tokenize_record(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> TokenizedRecord:
    """input_ids = prompt ids + target ids; labels = -100 on the prompt, the target ids on the answer.

    Assistant-only loss, done here rather than in TRL, because:
      * TRL 1.13 ``SFTConfig(assistant_only_loss=True)`` needs ``{% generation %}`` markers in the chat
        template. The Qwen2.5-Instruct template has none, so TRL swaps in its own Qwen2.5 training template,
        but only when the tokenizer's template is an exact string match to TRL's copy; Unsloth's tokenizer
        for unsloth/Qwen2.5-3B-Instruct-bnb-4bit is not guaranteed to match, and otherwise TRL raises.
      * ``completion_only_loss`` needs a prompt/completion dataset prepared by TRL's ``_prepare_dataset``,
        which Unsloth replaces with its own version.
    Pre-tokenised data (``input_ids`` + ``labels``) with ``dataset_kwargs={"skip_prepare_dataset": True}``
    and our collator bypasses both, and works the same with any chat template.

    The prompt and the target are tokenised separately and concatenated, which is exactly what the model
    sees at inference: the prompt tokenised alone, then the tokens it generates.
    """
    prompt_text, target_text = render_prompt_and_target(tokenizer, messages)
    prompt_ids = _ids(tokenizer, prompt_text)
    target_ids = _ids(tokenizer, target_text)
    if not target_ids:
        raise ValueError("the assistant answer tokenised to nothing")
    return TokenizedRecord(
        input_ids=prompt_ids + target_ids,
        labels=[IGNORE_INDEX] * len(prompt_ids) + target_ids,
        prompt_tokens=len(prompt_ids),
        target_tokens=len(target_ids),
    )


@dataclass
class SFTDifficultyStats:
    target: int
    generated: int = 0
    dropped_prompt_too_long: int = 0
    dropped_target_too_long: int = 0
    dropped_duplicate: int = 0
    dropped_unresolvable: int = 0
    dropped_not_perfect: int = 0     # resolver answer did not score 1.0 (should never happen; counted, not hidden)
    kept: int = 0
    twins_added: int = 0             # stepwise_v2 contrast data (TRAIN only); not part of kept
    twins_skipped: int = 0
    drills_added: int = 0
    max_prompt_tokens_seen: int = 0
    max_target_tokens_seen: int = 0
    target_tokens_kept: List[int] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        lengths = sorted(d.pop("target_tokens_kept"))
        if lengths:
            d["target_tokens_mean"] = round(statistics.mean(lengths), 1)
            d["target_tokens_p50"] = lengths[len(lengths) // 2]
            d["target_tokens_p95"] = lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))]
            d["target_tokens_max"] = lengths[-1]
        return d


@dataclass
class BuiltSFTSplit:
    records: List[Dict[str, Any]]
    stats: Dict[int, SFTDifficultyStats]


@dataclass
class BuiltSFTDatasets:
    train: List[Dict[str, Any]]
    val: List[Dict[str, Any]]
    stats: Dict[str, Dict[int, SFTDifficultyStats]]

    def stats_dict(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        return {s: {str(d): st.to_dict() for d, st in per.items()} for s, per in self.stats.items()}


def _contrast_records(cfg: SFTTrainConfig, sc: Any, tokenizer: Any, st: "SFTDifficultyStats",
                      rng: random.Random) -> List[Dict[str, Any]]:
    """Extra TRAIN records for one kept scenario: maybe a twin (see training/contrast.py), then up to
    ``drills_per_scenario`` drills. Same length limits as the main records; extras never count toward ``kept``."""
    from training.contrast import make_drills, make_twin

    out: List[Dict[str, Any]] = []

    def add(messages: List[Dict[str, str]], scenario: Any, kind: str) -> bool:
        tok = tokenize_record(tokenizer, messages)
        if tok.prompt_tokens > cfg.max_prompt_tokens or tok.target_tokens > cfg.max_target_tokens:
            return False
        out.append({"messages": messages, "input_ids": tok.input_ids, "labels": tok.labels,
                    "prompt_tokens": tok.prompt_tokens, "target_tokens": tok.target_tokens,
                    "difficulty": int(getattr(scenario, "difficulty", 0)), "scenario_id": scenario.scenario_id,
                    "scenario_json": dumps_scenario(scenario), "kind": kind})
        return True

    if cfg.twin_rate and rng.random() < cfg.twin_rate:
        twin = make_twin(sc, rng)
        if twin is None:
            st.twins_skipped += 1
        else:
            answer = build_target_for_style(twin, cfg.target_style)
            if target_score(answer, twin) != 1.0:
                raise ValueError(f"twin of {sc.scenario_id} does not score 1.0 against its own ground truth")
            if add(sft_messages(twin, answer), twin, "twin"):
                st.twins_added += 1
            else:
                st.twins_skipped += 1
    if cfg.drills_per_scenario:
        drills = make_drills(sc)
        rng.shuffle(drills)
        for messages in drills[:cfg.drills_per_scenario]:
            if add(messages, sc, "drill"):
                st.drills_added += 1
    return out


def build_sft_split(cfg: SFTTrainConfig, split: str, size: int, mix: Mapping[int, float], tokenizer: Any,
                    exclude_prompts: Optional[set] = None) -> BuiltSFTSplit:
    """``size`` SFT records from one split (via ``make_generator``, which refuses the test split)."""
    gen = make_generator(cfg, split)
    targets = allocate_counts(size, mix)
    exclude_prompts = exclude_prompts or set()
    records: List[Dict[str, Any]] = []
    stats: Dict[int, SFTDifficultyStats] = {}
    problems: List[str] = []
    contrast_rng = random.Random(cfg.seed + 7919)        # twins and drills; separate from the generator's stream

    for difficulty, n_target in targets.items():
        st = stats[difficulty] = SFTDifficultyStats(target=n_target)
        budget = MAX_ATTEMPT_FACTOR * n_target
        while st.kept < n_target and st.generated < budget:
            sc = gen.generate(difficulty=difficulty)
            st.generated += 1
            if sc.prompt in exclude_prompts:
                st.dropped_duplicate += 1
                continue
            try:
                answer = build_target_for_style(sc, cfg.target_style)
            except UnresolvableConflict:
                st.dropped_unresolvable += 1
                continue
            if target_score(answer, sc) != 1.0:
                st.dropped_not_perfect += 1
                log.warning("[%s] resolver answer for scenario %s scored below 1.0; dropped", split, sc.scenario_id)
                continue
            messages = sft_messages(sc, answer)
            tok = tokenize_record(tokenizer, messages)
            st.max_prompt_tokens_seen = max(st.max_prompt_tokens_seen, tok.prompt_tokens)
            st.max_target_tokens_seen = max(st.max_target_tokens_seen, tok.target_tokens)
            if tok.prompt_tokens > cfg.max_prompt_tokens:
                st.dropped_prompt_too_long += 1
                continue
            if tok.target_tokens > cfg.max_target_tokens:
                st.dropped_target_too_long += 1
                continue
            records.append({
                "messages": messages,
                "input_ids": tok.input_ids,
                "labels": tok.labels,
                "prompt_tokens": tok.prompt_tokens,
                "target_tokens": tok.target_tokens,
                "difficulty": int(getattr(sc, "difficulty", difficulty)),
                "scenario_id": sc.scenario_id,
                "scenario_json": dumps_scenario(sc),
                "kind": "scenario",
            })
            st.target_tokens_kept.append(tok.target_tokens)
            st.kept += 1
            if split == "train":
                records.extend(_contrast_records(cfg, sc, tokenizer, st, contrast_rng))
        d = st.to_dict()
        log.info("[%s] difficulty %d: target=%d kept=%d generated=%d dropped: prompt_too_long=%d "
                 "target_too_long=%d duplicate=%d unresolvable=%d not_perfect=%d | max prompt %d / %d tokens, "
                 "max target %d / %d tokens, target p95 %s", split, difficulty, st.target, st.kept, st.generated,
                 st.dropped_prompt_too_long, st.dropped_target_too_long, st.dropped_duplicate,
                 st.dropped_unresolvable, st.dropped_not_perfect, st.max_prompt_tokens_seen, cfg.max_prompt_tokens,
                 st.max_target_tokens_seen, cfg.max_target_tokens, d.get("target_tokens_p95", "-"))
        if st.kept < st.target:
            log.warning("[%s] difficulty %d kept only %d of %d requested", split, difficulty, st.kept, st.target)
        if st.kept < MIN_KEPT_FRACTION * st.target:
            problems.append(
                f"{split} difficulty {difficulty}: kept {st.kept}/{st.target} ({st.dropped_prompt_too_long} prompts "
                f"over max_prompt_tokens={cfg.max_prompt_tokens}, {st.dropped_target_too_long} answers over "
                f"max_target_tokens={cfg.max_target_tokens})")
    if problems:
        raise DatasetError(
            "The length filter removed more than half of a requested difficulty. Raise max_prompt_tokens / "
            "max_target_tokens (and max_seq_length), or drop that difficulty from the mix:\n  - "
            + "\n  - ".join(problems))

    random.Random(cfg.seed + (0 if split == "train" else 1)).shuffle(records)
    return BuiltSFTSplit(records=records, stats=stats)


def build_sft_datasets(cfg: SFTTrainConfig, tokenizer: Any) -> BuiltSFTDatasets:
    """Train records from the train split; val records (eval loss only) from the val split. Never test."""
    train = build_sft_split(cfg, "train", cfg.train_size, cfg.train_difficulty_mix, tokenizer)
    train_prompts = {r["messages"][1]["content"] for r in train.records}
    val = build_sft_split(cfg, "val", cfg.val_size, cfg.val_difficulty_mix, tokenizer, exclude_prompts=train_prompts)
    return BuiltSFTDatasets(train=train.records, val=val.records, stats={"train": train.stats, "val": val.stats})


def write_sft_jsonl(records: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Chat-message records (no token ids) for inspection and reuse."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = ("scenario_id", "difficulty", "prompt_tokens", "target_tokens", "messages", "scenario_json", "kind")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps({k: r[k] for k in keep}, ensure_ascii=False) + "\n")


def write_dataset_files(built: BuiltSFTDatasets, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "dataset_stats.json").write_text(json.dumps(built.stats_dict(), indent=2), encoding="utf-8")
    write_sft_jsonl(built.train, run_dir / "sft_train.jsonl")
    write_sft_jsonl(built.val, run_dir / "sft_val.jsonl")


# ===========================================================================
# 3. Collator (assistant-only labels are already in the records)
# ===========================================================================

class AssistantOnlyCollator:
    """Right-pads ``input_ids`` / ``labels`` of a batch and builds ``attention_mask``.

    Padding positions get attention 0 and label -100, so the loss is exactly the assistant answer tokens.
    ``to_tensor`` defaults to ``torch.tensor`` (imported lazily); tests pass ``list`` to stay torch-free.
    """

    def __init__(self, pad_token_id: int, to_tensor: Optional[Callable[[Any], Any]] = None):
        if pad_token_id is None:
            raise ValueError("pad_token_id is None; set tokenizer.pad_token first")
        self.pad_token_id = int(pad_token_id)
        self.to_tensor = to_tensor

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        to_tensor = self.to_tensor
        if to_tensor is None:
            import torch
            to_tensor = lambda rows: torch.tensor(rows, dtype=torch.long)  # noqa: E731
        width = max(len(f["input_ids"]) for f in features)
        ids, mask, labels = [], [], []
        for f in features:
            n = len(f["input_ids"])
            if len(f["labels"]) != n:
                raise ValueError("input_ids and labels differ in length")
            pad = width - n
            ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            mask.append([1] * n + [0] * pad)
            labels.append(list(f["labels"]) + [IGNORE_INDEX] * pad)
        return {"input_ids": to_tensor(ids), "attention_mask": to_tensor(mask), "labels": to_tensor(labels)}


# ===========================================================================
# 4. Trainer
# ===========================================================================

# The best checkpoint is the one with the lowest validation loss (answer tokens only).
SFT_BEST_METRIC = "eval_loss"
# SFTConfig fields we refuse to silently drop if the installed TRL does not know them.
_CRITICAL_SFT_KEYS = {
    "output_dir", "per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps",
    "learning_rate", "eval_strategy", "save_strategy", "metric_for_best_model", "load_best_model_at_end",
    "dataset_kwargs", "packing", "remove_unused_columns", "prediction_loss_only", "label_names",
}


def build_sft_kwargs(cfg: SFTTrainConfig, bf16: bool) -> Dict[str, Any]:
    """Keyword arguments for TRL ``SFTConfig`` (pure function so it can be tested without TRL)."""
    return {
        "output_dir": cfg.output_dir,
        "run_name": cfg.run_name,
        "seed": cfg.seed,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "num_train_epochs": cfg.epochs,
        "max_steps": cfg.max_steps,
        "learning_rate": cfg.learning_rate,
        "warmup_steps": cfg.warmup_steps,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "weight_decay": cfg.weight_decay,
        # data: already tokenised and masked by build_sft_datasets; TRL must not re-tokenise, truncate or pack
        "max_length": cfg.max_seq_length,
        "packing": False,
        "padding_free": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "assistant_only_loss": False,        # masking is in our labels (see tokenize_record)
        "completion_only_loss": False,
        "remove_unused_columns": False,
        "label_names": ["labels"],           # PEFT-wrapped models: make sure eval_loss is computed
        # loss through the model's own (Unsloth-fused) cross-entropy instead of TRL 1.13's default chunked_nll,
        # which patches the model's forward; "nll" is the plain path Unsloth's SFT trainer is built around
        "loss_type": "nll",
        # eval: loss only, never gather full-vocabulary logits (151k x seq_len floats per example)
        "prediction_loss_only": True,
        "logging_steps": cfg.logging_steps,
        "eval_strategy": "steps",
        "eval_steps": cfg.eval_steps,
        "save_strategy": "steps",
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": SFT_BEST_METRIC,
        "greater_is_better": False,
        "bf16": bf16,
        "fp16": not bf16,
        "report_to": cfg.report_to,
        "dataloader_num_workers": 0,
    }


def filter_sft_kwargs(config_cls: type, kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Drop keyword arguments the installed TRL ``SFTConfig`` does not have (warn), except critical ones."""
    names = {f.name for f in dataclasses.fields(config_cls)}
    missing = sorted(k for k in kwargs if k not in names)
    critical = [k for k in missing if k in _CRITICAL_SFT_KEYS]
    if critical:
        raise RuntimeError(f"The installed TRL's SFTConfig has no {critical}; the pinned TRL version in "
                           "requirements-train.txt is not what is installed.")
    if missing:
        log.warning("SFTConfig of the installed TRL does not accept %s; skipping them", missing)
    return {k: v for k, v in kwargs.items() if k in names}


def model_rows(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, List[int]]]:
    """Only the columns the model needs; metadata stays in the JSONL files."""
    return [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in records]


def train(cfg: SFTTrainConfig, *, resume: bool = True,
          progress_callback: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Run one SFT warm-start job. Needs a GPU plus the packages in requirements-train.txt."""
    def emit(msg: str) -> None:
        log.info(msg)
        if progress_callback:
            progress_callback(msg)

    run_dir = Path(cfg.results_dir) / cfg.run_name
    write_run_artifacts(cfg, run_dir)
    emit(f"SFT run '{cfg.run_name}': artefacts in {run_dir}, checkpoints in {cfg.output_dir}")

    # --- heavy imports. unsloth FIRST: it patches transformers/trl/peft on import. -----------------------------
    try:
        from unsloth import FastLanguageModel  # noqa: F401  (imported first for its patches)
    except ImportError as exc:
        raise SystemExit("unsloth is not installed. Install the pinned training stack: "
                         "pip install -r requirements-train.txt") from exc
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    random.seed(cfg.seed)
    if not torch.cuda.is_available():
        emit("WARNING: no CUDA GPU detected; training will not work or will be extremely slow")

    model, tokenizer = load_lora_model(
        cfg, use_gradient_checkpointing="unsloth" if cfg.gradient_checkpointing else False, emit=emit)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    emit("building SFT datasets (train split for training, val split for eval loss)")
    built = build_sft_datasets(cfg, tokenizer)
    write_dataset_files(built, run_dir)
    train_ds, val_ds = Dataset.from_list(model_rows(built.train)), Dataset.from_list(model_rows(built.val))
    emit(f"datasets ready: {len(train_ds)} train / {len(val_ds)} val; records in {run_dir}")

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    emit(f"precision: {'bf16' if bf16 else 'fp16'}; examples per optimiser step: {cfg.effective_batch_size}")
    args = SFTConfig(**filter_sft_kwargs(SFTConfig, build_sft_kwargs(cfg, bf16)))

    class _ProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
            if logs:
                parts = [f"{k}={v:.4g}" for k, v in logs.items() if isinstance(v, (int, float))]
                emit(f"step {state.global_step}: " + " | ".join(parts))

    trainer = SFTTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tokenizer,
        data_collator=AssistantOnlyCollator(tokenizer.pad_token_id), callbacks=[_ProgressCallback()])

    checkpoint = find_resume_checkpoint(cfg.output_dir) if resume else None
    if checkpoint:
        emit(f"resuming from {checkpoint}")
    emit("starting SFT")
    trainer.train(resume_from_checkpoint=True if checkpoint else None)

    emit("final validation loss on the best checkpoint")
    final_val = _json_safe(trainer.evaluate())
    final_dir = Path(cfg.output_dir) / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    log_history = _json_safe(trainer.state.log_history)
    summary = {
        "run_name": cfg.run_name,
        "stage": "sft",
        "target_style": cfg.target_style,
        "git_commit": git_commit_hash(),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric_name": SFT_BEST_METRIC,
        "best_metric": _json_safe(trainer.state.best_metric),
        "global_step": trainer.state.global_step,
        "final_val_metrics": final_val,
        "adapter_dir": str(final_dir),
        "dataset": built.stats_dict(),
    }
    (run_dir / "final_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "log_history.json").write_text(json.dumps(log_history, indent=2), encoding="utf-8")
    emit(f"saved adapter to {final_dir}; summary in {run_dir / 'final_metrics.json'}")

    token = os.environ.get("HF_TOKEN")
    if cfg.hub_repo and token:
        emit(f"pushing adapter to {cfg.hub_repo}")
        try:
            push_to_hub(final_dir, cfg.hub_repo, token, f"ConflictBench SFT {cfg.run_name}")
        except Exception as exc:  # noqa: BLE001
            emit(f"hub push failed ({type(exc).__name__}: {exc}); the adapter is still saved locally")
    elif cfg.hub_repo:
        emit("hub_repo is set but HF_TOKEN is not in the environment; not pushing")

    emit("next: evaluate the adapter (scripts/evaluate.py --adapter " + str(final_dir) + "), then GRPO with "
         "--set init_adapter=" + str(final_dir))
    return {"run_dir": str(run_dir), "final_dir": str(final_dir), "log_history": log_history, "summary": summary}


# ===========================================================================
# CLI
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m training.sft", description=__doc__.split("\n\n")[0].strip())
    p.add_argument("--config", required=True, help="YAML config, e.g. configs/sft_4060.yaml")
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=None, help="override max_steps")
    p.add_argument("--run-name", dest="run_name", default=None, help="override run_name (<results_dir>/<run_name>/)")
    p.add_argument("--output-dir", dest="output_dir", default=None, help="override output_dir (checkpoints)")
    p.add_argument("--set", dest="overrides", action="append", default=[], type=_parse_override,
                   metavar="KEY=VALUE", help="override any config key (repeatable)")
    p.add_argument("--no-resume", action="store_true", help="ignore existing checkpoints in output_dir")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-config", action="store_true",
                      help="validate and print the resolved config, then exit (no model libraries or downloads)")
    mode.add_argument("--dry-run", action="store_true",
                      help="validate the config, build and measure the SFT datasets with the real tokenizer, write "
                           "them to <results_dir>/<run_name>/, print stats, then exit (needs `transformers` only)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_parser().parse_args(argv)
    overrides: Dict[str, Any] = dict(args.overrides)
    for key in ("max_steps", "run_name", "output_dir"):
        if getattr(args, key) is not None:
            overrides[key] = getattr(args, key)
    try:
        cfg = load_config(args.config, overrides, cls=SFTTrainConfig)
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    log.info("SFT config %s ok: model=%s, %d train / %d val scenarios, %d examples per step, %s answers",
             args.config, cfg.model, cfg.train_size, cfg.val_size, cfg.effective_batch_size, cfg.target_style)

    if args.check_config:
        print(json.dumps(cfg.to_dict(), indent=2))
        return 0

    if args.dry_run:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            log.error("--dry-run needs the tokenizer dependency: pip install transformers==4.57.6. "
                      "Use --check-config to validate settings without model libraries or downloads.")
            return 2
        tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        try:
            built = build_sft_datasets(cfg, tokenizer)
        except DatasetError as exc:
            log.error("%s", exc)
            return 3
        run_dir = Path(cfg.results_dir) / cfg.run_name
        write_dataset_files(built, run_dir)
        print(json.dumps(built.stats_dict(), indent=2))
        log.info("wrote %d train / %d val SFT records and dataset_stats.json to %s",
                 len(built.train), len(built.val), run_dir)
        return 0

    train(cfg, resume=not args.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
