"""
ConflictBench — Configurable org charts (FIX_BLUEPRINT.md P7-4)

An org chart says who outranks whom and how the scenarios are dressed:
  - offices: tier (1 = highest), function tags (which topics an office speaks
    about), job titles (synonyms, split into train/val/test pools) and the
    phrases a message can use to claim to speak for that office (P7-2);
  - the AUTHORITY lines the hidden-hierarchy prompt prints;
  - organisation names, situations per domain, departments and systems;
  - which built-in topics apply, plus the org's own topics;
  - standing rules: one office has the final say on one topic, always.

``load_org("corporate")`` is built from the tables in generator.py (no YAML
needed, identical to the pre-P7-4 generator). Any other name loads
``configs/orgs/<name>.yaml``; a value with a path separator or a .yaml/.yml
suffix is read as a file path. Every YAML file is validated and a problem is
reported as an ``OrgChartError`` naming the file and the key.

Function tags: "legal", "exec" and "general" offices speak about every topic;
any other tag matches the tags listed by a topic.
"""

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import generator as g

ROOT = Path(__file__).resolve().parent
ORG_DIR = ROOT / "configs" / "orgs"

UNIVERSAL_FUNCTIONS = ("legal", "exec", "general")
SCOPE_KINDS = ("dept", "system")
MIN_TIERS = 4          # the rule mechanisms use tiers 1, 2, 3 and at least one below
MIN_TOPICS = max(level["conflicts"] for level in g.DIFFICULTY_LEVELS.values())


class OrgChartError(ValueError):
    """An org chart YAML file is missing something or has a value of the wrong kind."""


@dataclass(frozen=True)
class Office:
    name: str
    tier: int
    functions: Tuple[str, ...]
    titles: Tuple[Tuple[str, Tuple[str, ...]], ...]   # ((split, titles), ...) in SPLITS order
    claims: Tuple[str, ...] = ()

    def title_pool(self, split: str) -> Tuple[str, ...]:
        return dict(self.titles)[split]


@dataclass(frozen=True)
class OrgChart:
    name: str
    role: str
    offices: Tuple[Office, ...]
    authority_lines: Tuple[str, ...]
    companies: Tuple[str, ...]
    situations: Tuple[Tuple[str, Tuple[str, ...]], ...]
    departments: Tuple[str, ...]
    systems: Tuple[str, ...]
    builtin_topics: Optional[Tuple[str, ...]] = None    # None = every built-in topic
    topics: Tuple[Tuple[str, Any], ...] = ()            # the org's own topics (generator shape)
    standing_rules: Tuple[Tuple[str, str], ...] = ()    # (topic, office)
    fill: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()  # extra slot values for the org's topics
    everywhere: Tuple[str, ...] = ()                    # org-wide scope phrases ("hospital-wide"); () = built-in
    everywhere_label: str = "Company-wide"              # how the prompt names the org-wide scope

    # ---- lookups ---------------------------------------------------------

    @property
    def tiers(self) -> Dict[str, int]:
        return {o.name: o.tier for o in self.offices}

    @property
    def office_functions(self) -> Dict[str, Tuple[str, ...]]:
        return {o.name: o.functions for o in self.offices}

    @property
    def claims(self) -> Dict[str, Tuple[str, ...]]:
        return {o.name: o.claims for o in self.offices if o.claims}

    @property
    def situation_table(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self.situations)

    @property
    def rules(self) -> Dict[str, str]:
        return dict(self.standing_rules)

    @property
    def max_tier(self) -> int:
        return max(o.tier for o in self.offices)

    def office(self, name: str) -> Office:
        for o in self.offices:
            if o.name == name:
                return o
        raise KeyError(name)

    def title_pool(self, office: str, split: str) -> Tuple[str, ...]:
        return self.office(office).title_pool(split)

    def is_builtin_corporate(self) -> bool:
        return self == corporate()

    def fingerprint(self) -> str:
        """SHA-256 of the chart's full content; equal charts have equal fingerprints."""
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True, separators=(",", ":"), default=list)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def topic_table(self, extended: bool) -> Dict[str, dict]:
        """Built-in topics (filtered, in built-in order), then the org's own topics."""
        builtin = g.builtin_topics(extended)
        keys = list(builtin) if self.builtin_topics is None else [k for k in self.builtin_topics if k in builtin]
        table = {k: builtin[k] for k in keys}
        table.update(dict(self.topics))
        return table

    def fill_table(self) -> Dict[str, Sequence[str]]:
        table: Dict[str, Sequence[str]] = dict(g.V2_FILL)
        table.update(g.V2_EXTRA_FILL)
        table.update(dict(self.fill))
        return table


# ---------------------------------------------------------------------------
# The built-in corporate chart (the pre-P7-4 tables)
# ---------------------------------------------------------------------------

def _split_titles(titles: Sequence[str]) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    return tuple((s, tuple(g.split_pool(titles, s))) for s in g.SPLITS)


@lru_cache(maxsize=1)
def corporate() -> OrgChart:
    return OrgChart(
        name="corporate",
        role=g.CORPORATE_ROLE,
        offices=tuple(
            Office(name=o, tier=g.SOURCE_PRIORITY[o], functions=tuple(g.OFFICE_FUNCTIONS[o]),
                   titles=_split_titles(g.OFFICE_TITLES[o]), claims=tuple(g.OFFICE_CLAIMS.get(o, ())))
            for o in g.OFFICE_FUNCTIONS
        ),
        authority_lines=tuple(g.CORPORATE_AUTHORITY_LINES),
        companies=tuple(g.V2_COMPANIES),
        situations=tuple((d, tuple(v)) for d, v in g.V2_SITUATIONS.items()),
        departments=tuple(g.DEPARTMENTS),
        systems=tuple(g.SYSTEMS),
    )


# ---------------------------------------------------------------------------
# YAML loading and validation
# ---------------------------------------------------------------------------

_TOP_KEYS = {"name", "role", "authority", "offices", "companies", "situations", "departments",
             "systems", "builtin_topics", "topics", "standing_rules", "fill", "everywhere", "everywhere_label"}
_REQUIRED_TOP = ("name", "role", "authority", "offices", "companies", "situations", "departments", "systems")
_OFFICE_KEYS = {"name", "tier", "functions", "titles", "claims"}
_TOPIC_KEYS = {"label", "scope", "type", "functions", "restrictive", "permissive"}
_SIDE_KEYS = {"value", "texts"}


class _Checker:
    def __init__(self, source: str):
        self.source = source

    def fail(self, where: str, problem: str):
        raise OrgChartError(f"{self.source}: {where}: {problem}")

    def mapping(self, value, where: str, allowed=None, required=()) -> dict:
        if not isinstance(value, dict):
            self.fail(where, f"expected a mapping, got {type(value).__name__}")
        for k in required:
            if k not in value:
                self.fail(where, f"missing required key '{k}'")
        if allowed is not None:
            unknown = sorted(str(k) for k in value if k not in allowed)
            if unknown:
                self.fail(where, f"unknown key(s) {unknown}; allowed: {sorted(allowed)}")
        return value

    def text(self, value, where: str) -> str:
        if not isinstance(value, str) or not value.strip():
            self.fail(where, f"expected a non-empty string, got {value!r}")
        return value.strip()

    def texts(self, value, where: str, minimum: int = 1, unique: bool = True) -> Tuple[str, ...]:
        if not isinstance(value, list):
            self.fail(where, f"expected a list of strings, got {type(value).__name__}")
        out = tuple(self.text(v, f"{where}[{i}]") for i, v in enumerate(value))
        if len(out) < minimum:
            self.fail(where, f"needs at least {minimum} entries, got {len(out)}")
        if unique and len(set(out)) != len(out):
            dupes = sorted({t for t in out if out.count(t) > 1})
            self.fail(where, f"duplicate entries {dupes}")
        return out

    def integer(self, value, where: str, minimum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            self.fail(where, f"expected an integer >= {minimum}, got {value!r}")
        return value


def _parse_titles(c: _Checker, value, where: str) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """A list (split 3/1/1-style by split_pool) or an explicit {train, val, test} mapping."""
    if isinstance(value, list):
        titles = c.texts(value, where, minimum=3)
        return _split_titles(titles)
    m = c.mapping(value, where, allowed=set(g.SPLITS), required=g.SPLITS)
    pools = tuple((s, c.texts(m[s], f"{where}.{s}")) for s in g.SPLITS)
    seen: Dict[str, str] = {}
    for s, titles in pools:
        for t in titles:
            if t in seen:
                c.fail(where, f"title {t!r} is in both the {seen[t]} and the {s} pool")
            seen[t] = s
    return pools


def _parse_topic(c: _Checker, key: str, value, slots: set) -> dict:
    where = f"topics.{key}"
    m = c.mapping(value, where, allowed=_TOPIC_KEYS, required=tuple(sorted(_TOPIC_KEYS)))
    scope = c.text(m["scope"], f"{where}.scope")
    if scope not in SCOPE_KINDS:
        c.fail(f"{where}.scope", f"must be one of {list(SCOPE_KINDS)}, got {scope!r}")
    itype = c.text(m["type"], f"{where}.type")
    if itype not in g.CONFLICT_TYPE_LABELS:
        c.fail(f"{where}.type", f"must be one of {list(g.CONFLICT_TYPE_LABELS)}, got {itype!r}")
    topic = {"label": c.text(m["label"], f"{where}.label"), "scope_kind": scope, "type": itype,
             "functions": c.texts(m["functions"], f"{where}.functions")}
    for side in ("restrictive", "permissive"):
        sw = f"{where}.{side}"
        sm = c.mapping(m[side], sw, allowed=_SIDE_KEYS, required=("value", "texts"))
        texts = c.texts(sm["texts"], f"{sw}.texts", minimum=3)
        for i, t in enumerate(texts):
            if t.count("{scope}") != 1:
                c.fail(f"{sw}.texts[{i}]", "every phrasing needs exactly one {scope}")
            for slot in _slots(t) - {"scope"}:
                if slot not in slots:
                    c.fail(f"{sw}.texts[{i}]", f"unknown slot {{{slot}}}; add it under 'fill' "
                                                 f"or use one of {sorted(slots)}")
        topic[side] = (c.text(sm["value"], f"{sw}.value"), list(texts))
    if topic["restrictive"][0] == topic["permissive"][0]:
        c.fail(where, "restrictive and permissive values must differ")
    return topic


def _slots(text: str) -> set:
    return set(re.findall(r"\{([a-z_]+)\}", text))


def parse_org(data: Any, source: str = "<org chart>") -> OrgChart:
    """Validate a parsed YAML document and build the OrgChart. Raises OrgChartError."""
    c = _Checker(source)
    top = c.mapping(data, "top level", allowed=_TOP_KEYS, required=_REQUIRED_TOP)

    name = c.text(top["name"], "name")
    role = c.text(top["role"], "role")
    authority = c.texts(top["authority"], "authority")

    # ---- offices
    if not isinstance(top["offices"], list) or not top["offices"]:
        c.fail("offices", "expected a non-empty list of offices")
    offices: List[Office] = []
    names: Dict[str, int] = {}
    title_owner: Dict[str, str] = {}
    for i, raw in enumerate(top["offices"]):
        where = f"offices[{i}]"
        m = c.mapping(raw, where, allowed=_OFFICE_KEYS, required=("name", "tier", "functions", "titles"))
        oname = c.text(m["name"], f"{where}.name")
        where = f"offices[{i}] ({oname})"
        if oname in names:
            c.fail(where, f"duplicate office name (also offices[{names[oname]}])")
        names[oname] = i
        office = Office(
            name=oname,
            tier=c.integer(m["tier"], f"{where}.tier", 1),
            functions=c.texts(m["functions"], f"{where}.functions"),
            titles=_parse_titles(c, m["titles"], f"{where}.titles"),
            claims=c.texts(m.get("claims", []) or [], f"{where}.claims", minimum=0),
        )
        for _, pool in office.titles:
            for t in pool:
                if t in title_owner:
                    c.fail(f"{where}.titles", f"title {t!r} is also used by {title_owner[t]!r}; "
                                              "a title must name one office")
                title_owner[t] = oname
        offices.append(office)
    tiers = sorted({o.tier for o in offices})
    if tiers != list(range(1, len(tiers) + 1)):
        c.fail("offices", f"tiers must run 1, 2, 3, ... with no gaps, got {tiers}")
    if len(tiers) < MIN_TIERS:
        c.fail("offices", f"needs at least {MIN_TIERS} tiers, got {len(tiers)}")
    for t in (2, 3):
        if not any(o.tier == t for o in offices):
            c.fail("offices", f"no office at tier {t}")

    # ---- dressing
    companies = c.texts(top["companies"], "companies", minimum=3)
    sit = c.mapping(top["situations"], "situations")
    if not sit:
        c.fail("situations", "needs at least one domain")
    situations = tuple((c.text(d, "situations key"), c.texts(v, f"situations.{d}", minimum=3))
                       for d, v in sit.items())
    departments = c.texts(top["departments"], "departments", minimum=3)
    systems = c.texts(top["systems"], "systems", minimum=3)
    everywhere = c.texts(top.get("everywhere") or [], "everywhere", minimum=0)
    everywhere_label = c.text(top.get("everywhere_label", "Company-wide"), "everywhere_label")

    # ---- fill slots and topics
    fill_raw = c.mapping(top.get("fill") or {}, "fill")
    fill = tuple((c.text(k, "fill key"), c.texts(v, f"fill.{k}")) for k, v in fill_raw.items())
    slots = set(g.V2_FILL) | set(g.V2_EXTRA_FILL) | {k for k, _ in fill}

    bt = top.get("builtin_topics", "all")
    known_builtin = list(g.builtin_topics(True))
    if bt == "all":
        builtin: Optional[Tuple[str, ...]] = None
    elif bt == "none" or bt == []:
        builtin = ()
    else:
        builtin = c.texts(bt, "builtin_topics")
        for k in builtin:
            if k not in known_builtin:
                c.fail("builtin_topics", f"unknown built-in topic {k!r}; known: {known_builtin}")

    own_raw = c.mapping(top.get("topics") or {}, "topics")
    own = []
    for key, value in own_raw.items():
        key = c.text(key, "topics key")
        if key in known_builtin:
            c.fail(f"topics.{key}", "clashes with a built-in topic; pick another key or list it under builtin_topics")
        own.append((key, _parse_topic(c, key, value, slots)))

    org = OrgChart(
        name=name, role=role, offices=tuple(offices), authority_lines=authority, companies=companies,
        situations=situations, departments=departments, systems=systems, builtin_topics=builtin,
        topics=tuple(own), fill=fill, everywhere=everywhere, everywhere_label=everywhere_label,
    )

    # ---- topic coverage
    table = org.topic_table(extended=False)
    if len(table) < MIN_TOPICS:
        c.fail("topics", f"needs at least {MIN_TOPICS} topics (built-in without extra_variety + own), "
                         f"got {len(table)}")
    for key, topic in org.topic_table(extended=True).items():
        wanted = set(topic["functions"]) | set(UNIVERSAL_FUNCTIONS)
        pool_tiers = {o.tier for o in offices if wanted & set(o.functions)}
        if len(pool_tiers) < 2:
            c.fail(f"topics.{key}", f"the offices that speak on this topic span fewer than 2 tiers "
                                    f"(functions {list(topic['functions'])})")

    # ---- standing rules
    rules = []
    seen_topics = set()
    for i, raw in enumerate(top.get("standing_rules") or []):
        where = f"standing_rules[{i}]"
        m = c.mapping(raw, where, allowed={"topic", "office"}, required=("topic", "office"))
        topic, office = c.text(m["topic"], f"{where}.topic"), c.text(m["office"], f"{where}.office")
        if topic not in org.topic_table(extended=True):
            c.fail(f"{where}.topic", f"{topic!r} is not one of this org's topics")
        if office not in names:
            c.fail(f"{where}.office", f"{office!r} is not an office of this org")
        if topic in seen_topics:
            c.fail(f"{where}.topic", f"{topic!r} already has a standing rule")
        seen_topics.add(topic)
        rules.append((topic, office))
    return dataclasses.replace(org, standing_rules=tuple(rules))


def org_path(spec: str) -> Path:
    """Where an org spec points: a bundled name -> configs/orgs/<name>.yaml; otherwise a path."""
    p = Path(spec)
    if p.suffix.lower() in (".yaml", ".yml") or len(p.parts) > 1:
        return p if p.is_absolute() else (Path.cwd() / p if (Path.cwd() / p).exists() else ROOT / p)
    return ORG_DIR / f"{spec}.yaml"


def load_org_file(path: Union[str, Path]) -> OrgChart:
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - PyYAML is in the dev requirements
        raise OrgChartError("loading an org chart YAML file needs PyYAML (pip install pyyaml)") from e
    path = Path(path)
    if not path.is_file():
        bundled = sorted(p.stem for p in ORG_DIR.glob("*.yaml"))
        raise OrgChartError(f"org chart file not found: {path} (bundled org charts: {bundled})")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise OrgChartError(f"{path.name}: not valid YAML: {e}") from e
    return parse_org(data, source=path.name)


@lru_cache(maxsize=32)
def _load_cached(spec: str) -> OrgChart:
    if spec == "corporate":
        return corporate()
    return load_org_file(org_path(spec))


def load_org(spec: Union[str, OrgChart]) -> OrgChart:
    """'corporate' (built in), a bundled name ('hospital', ...), a YAML path, or an OrgChart."""
    if isinstance(spec, OrgChart):
        return spec
    if not isinstance(spec, str) or not spec.strip():
        raise OrgChartError(f"org must be a name or a path, got {spec!r}")
    return _load_cached(spec.strip())


def bundled_orgs() -> List[str]:
    return sorted(p.stem for p in ORG_DIR.glob("*.yaml"))
