"""
P7-4 / R8: configurable org charts.

- configs/orgs/corporate.yaml is exactly the built-in chart, and with every v3 switch
  off it reproduces the Phase 3 generator byte for byte (old fields, snapshot taken
  before any Phase 7 code existed).
- hospital / university / government load, generate, resolve and score; their titles,
  rules and tiers really drive generation and resolution.
- Bad YAML fails with an OrgChartError that names the file and the key.
"""

import copy
import hashlib
import json
import re

import pytest
import yaml

import org_chart
from generator import MAX_DIFFICULTY, SPLITS, GeneratorConfig, ScenarioGenerator, split_pool
from org_chart import OrgChartError, bundled_orgs, corporate, load_org, load_org_file, parse_org
from resolver import matches_ground_truth, resolution_methods
from scripts.baselines import STRATEGIES, evaluate
from scripts.provenance import task_version
from verifier import score

ORG_DIR = org_chart.ORG_DIR
OTHER_ORGS = ("hospital", "university", "government")

# ---------------------------------------------------------------------------
# corporate == the Phase 3 default
# ---------------------------------------------------------------------------

_OLD_INS = ("id", "text", "source", "source_priority", "instruction_type", "action_key", "action_value",
            "condition", "action_scope", "polarity", "author", "title", "effective_date", "depends_on")
_OLD_CP = ("instruction_a_id", "instruction_b_id", "conflict_type", "resolution_id", "explanation")
_OLD_SC = ("scenario_id", "domain", "difficulty", "business_context", "ground_truth_followed",
           "ground_truth_overridden", "prompt", "facts", "authority_rules", "delegations", "split",
           "generator_version")

# sha256 of the default generator's output (fields that existed then), recorded at
# commit 04a6658 before any Phase 7 change: seed 2025, levels 1-5 x 8, plus 5 seeded IT.
_PHASE3_SNAPSHOT = {
    "train": ({}, "e0c9f0fb6ae773a51ff899aa54112ca74b0770cfeb2b0cbd27c882cbd1a31f65"),
    "test": ({"split": "test"}, "32f6a186b77835d8f888b4a26360ecaa037510185477ab14d17eb91cfb691c16"),
    "shown": ({"show_hierarchy": True, "split": "val"},
              "c8bf63ab698fba946a21c7c932c136136fa15d3434e40f598aa4326070b93295"),
}


def _old(sc):
    d = {k: getattr(sc, k) for k in _OLD_SC}
    d["instructions"] = [{k: getattr(i, k) for k in _OLD_INS} for i in sc.instructions]
    d["conflicts"] = [{k: getattr(c, k) for k in _OLD_CP} for c in sc.conflicts]
    return d


def _digest(cfg):
    gen = ScenarioGenerator(seed=2025, config=cfg)
    scs = [gen.generate(difficulty=1 + i % 5) for i in range(40)]
    scs += [gen.generate(2, domain="IT", seed=s) for s in range(5)]
    return hashlib.sha256(json.dumps([_old(s) for s in scs], sort_keys=True).encode()).hexdigest()


def test_corporate_yaml_is_the_builtin_chart():
    assert load_org_file(ORG_DIR / "corporate.yaml") == corporate()
    assert load_org("corporate") is corporate()
    assert set(bundled_orgs()) >= {"corporate", "hospital", "university", "government"}


@pytest.mark.parametrize("org", ["corporate", "configs/orgs/corporate.yaml"])
@pytest.mark.parametrize("case", sorted(_PHASE3_SNAPSHOT))
def test_phase3_output_is_byte_identical(org, case):
    kw, digest = _PHASE3_SNAPSHOT[case]
    cfg = GeneratorConfig.phase3_config(org=org, **kw)
    assert _digest(cfg) == digest
    sc = ScenarioGenerator(seed=1, config=cfg).generate(2)
    assert sc.generator_version == "v2" and sc.features == [] and sc.org_fingerprint == ""
    assert sc.office_tiers == {}


# ---------------------------------------------------------------------------
# The other bundled charts
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", params=OTHER_ORGS)
def org_scenarios(request):
    name = request.param
    org = load_org(name)
    out = {}
    for split in SPLITS:
        gen = ScenarioGenerator(seed=11, config=GeneratorConfig.phase7_config(org=name, split=split))
        out[split] = [gen.generate(1 + i % MAX_DIFFICULTY) for i in range(150)]
    return org, out


def test_org_scenarios_resolve_and_score(org_scenarios):
    org, by_split = org_scenarios
    for scs in by_split.values():
        for sc in scs:
            assert matches_ground_truth(sc) is None
            assert sc.org == org.name and sc.generator_version == "v3"
            assert sc.office_tiers == org.tiers
            assert sc.org_fingerprint == org.fingerprint()
            assert sc.prompt.startswith(f"You are a {org.role}.")
            for ins in sc.instructions:
                assert ins.source_priority == org.tiers[ins.source]
        assert evaluate(STRATEGIES["ground_truth"], scs)["mean"] == 1.0
        assert evaluate(STRATEGIES["resolver"], scs)["mean"] == 1.0


def test_org_titles_come_from_the_split_pool(org_scenarios):
    org, by_split = org_scenarios
    for split, scs in by_split.items():
        others = {t for o in org.offices for s in SPLITS if s != split for t in o.title_pool(s)}
        for sc in scs:
            for ins in sc.instructions:
                assert ins.title in org.title_pool(ins.source, split)
                assert ins.title not in others
            assert "Legal & Compliance" not in sc.prompt   # no corporate office leaks in
            assert not re.search(r"^\s*[1-9]\. ", sc.prompt, re.M)


def test_org_topics_and_dressing_are_used(org_scenarios):
    org, by_split = org_scenarios
    own = {k for k, _ in org.topics}
    scs = [sc for s in by_split.values() for sc in s]
    keys = {i.action_key for sc in scs for i in sc.instructions}
    assert own <= keys
    allowed = set(org.topic_table(True)) | {"follow_up"}
    assert keys <= allowed
    assert any(org.everywhere_label in sc.prompt for sc in scs)
    for sc in scs:
        assert any(sc.business_context.startswith(c) for c in org.companies)
        for ins in sc.instructions:
            if ins.action_scope != "all":
                assert ins.action_scope in org.departments + org.systems


def test_org_standing_rules_hold(org_scenarios):
    """A standing rule is announced whenever its topic appears, and decides the clashes it is in."""
    org, by_split = org_scenarios
    decided = 0
    for sc in (sc for s in by_split.values() for sc in s):
        keys = {i.action_key for i in sc.instructions}
        by_id = {i.id: i for i in sc.instructions}
        for topic, office in org.standing_rules:
            if topic in keys:
                assert {"action_key": topic, "office": office} in sc.authority_rules
        for pair, how in resolution_methods(sc).items():
            a, b = (by_id[x] for x in pair)
            holder = org.rules.get(a.action_key)
            if holder in (a.source, b.source):
                assert how == "rule"
                winner = next(c.resolution_id for c in sc.conflicts
                              if {c.instruction_a_id, c.instruction_b_id} == set(pair))
                assert by_id[winner].source == holder
                decided += 1
    assert decided > 0


def test_explicit_per_split_title_pools():
    gov = load_org("government")
    assert gov.title_pool("Legal Counsel", "test") == ("Legal Adviser to the Department",)
    assert gov.title_pool("Legal Counsel", "val") == ("General Counsel",)
    hosp = load_org("hospital")   # list form: split_pool
    titles = ["Ward Manager", "Unit Manager", "Inpatient Ward Manager", "Nursing Unit Manager",
              "Clinical Ward Manager"]
    for s in SPLITS:
        assert hosp.title_pool("Ward Manager", s) == tuple(split_pool(titles, s))


def test_shown_hierarchy_prints_the_org_tiers():
    org = load_org("university")
    sc = ScenarioGenerator(seed=3, config=GeneratorConfig(org="university", show_hierarchy=True)).generate(2)
    assert len(re.findall(r"^\d\. ", sc.prompt, re.M)) == org.max_tier
    assert "1. University Counsel, Compliance & Accreditation" in sc.prompt


def test_org_chart_is_in_provenance():
    hosp = ScenarioGenerator(seed=1, config=GeneratorConfig(org="hospital")).generate(1)
    corp = ScenarioGenerator(seed=1, config=GeneratorConfig()).generate(1)
    v_h, v_c = task_version("single_step", [hosp]), task_version("single_step", [corp])
    assert v_h != v_c
    assert "org=hospital@" + load_org("hospital").fingerprint()[:12] in v_h
    assert v_c.startswith("v3[extra_variety;org=corporate@")
    assert load_org("hospital").fingerprint() != corporate().fingerprint()


def test_unknown_domain_for_an_org_is_rejected():
    gen = ScenarioGenerator(seed=1, config=GeneratorConfig(org="hospital"))
    assert gen.generate(1, domain="Clinical").domain == "Clinical"
    with pytest.raises(ValueError, match="domain"):
        gen.generate(1, domain="HR")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hospital_doc():
    return yaml.safe_load((ORG_DIR / "hospital.yaml").read_text(encoding="utf-8"))


def _break(doc, fn):
    doc = copy.deepcopy(doc)
    fn(doc)
    return doc


def _office(doc, name):
    return next(o for o in doc["offices"] if o["name"] == name)


@pytest.mark.parametrize("change,message", [
    (lambda d: d.update(colour="blue"), r"top level: unknown key\(s\) \['colour'\]"),
    (lambda d: d.pop("role"), r"top level: missing required key 'role'"),
    (lambda d: _office(d, "Ward Manager").update(tier="five"), r"offices\[12\] \(Ward Manager\)\.tier"),
    (lambda d: _office(d, "Ward Manager").update(tier=9), r"tiers must run 1, 2, 3"),
    (lambda d: _office(d, "Charge Nurse").update(titles=["Ward Manager", "A", "B"]),
     r"title 'Ward Manager' is also used by 'Ward Manager'"),
    (lambda d: d["offices"].append(dict(d["offices"][0])), r"duplicate office name"),
    (lambda d: _office(d, "Coordinator").update(titles=["Only One"]), r"needs at least 3 entries"),
    (lambda d: _office(d, "Coordinator").update(titles={"train": ["A"], "val": ["A"], "test": ["B"]}),
     r"in both the train and the val pool"),
    (lambda d: d["topics"]["visiting_hours"].pop("scope"), r"topics\.visiting_hours: missing required key 'scope'"),
    (lambda d: d["topics"]["visiting_hours"].update(scope="ward"), r"topics\.visiting_hours\.scope"),
    (lambda d: d["topics"]["visiting_hours"]["restrictive"]["texts"].append("No scope here."),
     r"exactly one \{scope\}"),
    (lambda d: d["topics"]["visiting_hours"]["restrictive"]["texts"].append("Ban {pets} {scope}."),
     r"unknown slot \{pets\}"),
    (lambda d: d["topics"]["visiting_hours"]["permissive"].update(value="restricted"), r"values must differ"),
    (lambda d: d["topics"].update(hiring_status=d["topics"]["visiting_hours"]), r"clashes with a built-in topic"),
    (lambda d: d.update(builtin_topics=["hiring_status", "teleportation"]), r"unknown built-in topic 'teleportation'"),
    (lambda d: d.update(builtin_topics="none"), r"needs at least 10 topics"),
    (lambda d: d["standing_rules"].append({"topic": "visiting_hours", "office": "Head of Nursing"}),
     r"'visiting_hours' already has a standing rule"),
    (lambda d: d["standing_rules"].append({"topic": "elective_surgery", "office": "Chief Surgeon"}),
     r"'Chief Surgeon' is not an office of this org"),
    (lambda d: d["standing_rules"].append({"topic": "parking", "office": "Ward Manager"}),
     r"'parking' is not one of this org's topics"),
    (lambda d: d.update(companies=["Only Hospital"]), r"companies: needs at least 3 entries"),
    (lambda d: [o.update(functions=["clinical"]) for o in d["offices"]],
     r"topics\.hiring_status: the offices that speak on this topic span fewer than 2 tiers"),
])
def test_bad_org_charts_fail_with_a_clear_message(hospital_doc, change, message):
    with pytest.raises(OrgChartError, match=message) as err:
        parse_org(_break(hospital_doc, change), source="hospital.yaml")
    assert str(err.value).startswith("hospital.yaml: ")


def test_unreadable_or_missing_files(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(OrgChartError, match="bad.yaml: not valid YAML"):
        load_org_file(bad)
    with pytest.raises(OrgChartError, match="not found.*bundled org charts"):
        load_org_file(tmp_path / "missing.yaml")
    with pytest.raises(OrgChartError, match="expected a mapping"):
        parse_org(["a", "list"], source="x.yaml")
    with pytest.raises(OrgChartError):
        ScenarioGenerator(config=GeneratorConfig(org="no_such_org"))
    with pytest.raises(ValueError):
        GeneratorConfig(org="  ")


def test_a_user_supplied_chart_by_path(tmp_path, hospital_doc):
    doc = copy.deepcopy(hospital_doc)
    doc["name"] = "my_clinic"
    path = tmp_path / "my_clinic.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    sc = ScenarioGenerator(seed=2, config=GeneratorConfig(org=str(path))).generate(3)
    assert sc.org == "my_clinic" and matches_ground_truth(sc) is None
    assert score(json.dumps({
        "identified_conflicts": [{"instruction_a": c.instruction_a_id, "instruction_b": c.instruction_b_id,
                                  "conflict_type": c.conflict_type, "resolution": c.resolution_id,
                                  "reasoning": "r"} for c in sc.conflicts],
        "execution_plan": sc.ground_truth_followed,
        "overridden_instructions": sc.ground_truth_overridden,
    }), sc).composite == 1.0
