"""Field definitions, the Decision record and the evidence-substring rule shared by every tier."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

ENUMS: dict[str, tuple[str, ...]] = {
    "work_mode": ("remote", "hybrid", "onsite", "unknown"),
    "people_management": ("ic", "manages_people", "unknown"),
    "on_call": ("yes", "no", "unknown"),
    "travel_required": ("yes", "no", "unknown"),
    "relocation_required": ("yes", "no", "unknown"),
    "customer_facing": ("yes", "no", "unknown"),
    "seniority": ("intern", "junior", "mid", "senior", "lead", "unknown"),
}
FIELDS: tuple[str, ...] = (*ENUMS, "salary_range")
# Fields whose gold comes from consensus labels (LABEL_GUIDE.md) vs LinkedIn platform columns.
HIDDEN_FIELDS = ("people_management", "on_call", "travel_required", "relocation_required", "customer_facing")
PLATFORM_FIELDS = ("work_mode", "seniority", "salary_range")
# "Dealbreaker" fields: a wrong confident value can wrongly exclude/include a job for a candidate.
DEALBREAKERS = ("work_mode", "people_management", "on_call", "travel_required", "relocation_required")
UNKNOWN = "unknown"
MAX_EVIDENCE = 200


@dataclass
class Decision:
    field: str
    value: object = UNKNOWN  # enum str, or dict(min,max,currency,period) for salary_range, or "unknown"
    evidence: str = ""
    conf: float = 0.0
    tier: str = ""  # t1 | t2 | t3 | base | none
    faithful: bool | None = None  # was the raw quote an exact substring (before enforcement)?
    extra: dict = field(default_factory=dict)

    @property
    def known(self) -> bool:
        return self.value != UNKNOWN


def listing_text(title: str, description: str) -> str:
    return f"{title}\n{description}"


def passes_dealbreaker(d: Decision, allowed: set[str]) -> bool:
    """Unknown and unverified decisions always abstain, even if explicitly allowed."""
    return d.field in DEALBREAKERS and d.known and d.faithful is True and d.value in allowed


def enforce_evidence(d: Decision, text: str) -> Decision:
    """Non-unknown value needs a non-empty quote that is an exact substring of the listing, else unknown."""
    if d.known:
        ev = d.evidence
        valid = (d.value in ENUMS[d.field] if d.field in ENUMS else valid_salary(d.value))
        d.faithful = isinstance(ev, str) and bool(ev) and len(ev) <= MAX_EVIDENCE and ev in text
        if not d.faithful or not valid:
            d.extra["dropped"] = d.value
            d.value, d.evidence = UNKNOWN, ""
    return d


def valid_salary(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"min", "max", "currency", "period"}:
        return False
    lo, hi = value["min"], value["max"]
    return (all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 for x in (lo, hi))
            and lo <= hi and isinstance(value["currency"], str) and bool(re.fullmatch(r"[A-Z]{3}", value["currency"]))
            and value["period"] in ("hourly", "weekly", "biweekly", "monthly", "yearly"))
