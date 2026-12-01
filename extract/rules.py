"""Tier 1: regex/lexicon rules. Each rule returns a Decision with a hand-set confidence.

Rules fire on explicit phrases; absence rules fire only when domain keywords are completely
absent from the full listing text (on_call, travel_required, relocation_required; salary_range
stays gated out by val miss-rate > 3%) or when no management language appears in a clearly
individual role (people_management). Evidence is always an exact substring of the listing
(or "" for unknown), so it is faithful by construction.
"""
from __future__ import annotations

import re

from .schema import Decision, listing_text

IC = re.IGNORECASE


def _first(pats: list[tuple[str, float]], text: str) -> tuple[re.Match, float] | None:
    best = None
    for p, c in pats:
        m = re.search(p, text, IC)
        if m and (best is None or c > best[1]):
            best = (m, c)
    return best


def _dec(f: str, value: str, hit, evidence_text_len: int = 0) -> Decision | None:
    if hit is None:
        return None
    m, c = hit
    return Decision(f, value, m.group(0).strip()[:200], c, "t1")


# --- people_management -------------------------------------------------------------------------
_PM_NEG = [
    (r"(?:number\s+of\s+|#\s+of\s+)?\bdirect reports?\s*(?::|\n)\s*(?:(?:none|no|0|n/?a)\b|-(?!\w))", 0.94),
    (r"\b(?:no|not have|will not have|does not have|do not have|without|zero)\s+(?:any\s+)?direct reports?\b", 0.94),
    (r"\b(?:does not|will not|do not|not)\s+(?:supervise|manage)\b", 0.90),
    (r"(?<!\bor\s)\bindividual contributor\b(?!\s+(?:with\b[^.\n]{0,60}\bor\b|\bor\b))", 0.90),
]
_PM_NEG_CLEAN = re.compile(
    r"(?:number\s+of\s+|#\s+of\s+)?\bdirect reports?\s*(?::|\n)\s*(?:(?:none|no|0|n/?a)\b|-(?!\w))|"
    r"\b(?:no|not have|will not have|does not have|do not have|without|zero)\s+(?:any\s+)?direct reports?\b",
    IC,
)
_PM_POS = [
    (r"(?<!no )\bdirect reports\b", 0.92),
    (r"\bpeople manager\b", 0.92),
    (r"\bmanag(?:e|es|ing) (?:a |the |our |an )?(?:team|staff|group|department|unit|crew) of\b", 0.92),
    (r"\b(?:lead|leads|leading) (?:a |the )?team of \d+", 0.90),
    (r"\b(?:supervis(?:e|es|ing)|manag(?:e|es|ing)|direct(?:s|ing)|mentor and manage) (?:a |the |our )?(?:team|staff|employees|associates|crew|technicians|engineers|reps|analysts|union employees|personnel|workers|nurses)\b", 0.88),
    (r"\boversee(?:s|ing)? (?:[\w\s]{0,20} )?(?:personnel|staff|employees|team)\b", 0.85),
    (r"\bresponsible for (?:hiring|managing|supervising|developing|leading) (?:and \w+ )?(?:a )?(?:team|staff|employees|associates|personnel)\b", 0.85),
    (r"\b(?:hire|hiring),? (?:train(?:ing)?,? )?(?:and )?(?:coach|develop|manage|supervise)\b", 0.82),
    (r"\bperformance (?:reviews?|evaluations?|management) (?:of|for) (?:team|staff|direct|employees)\b", 0.85),
    (r"\bdelegat(?:e|es|ing) duties to (?:other |professional )?(?:nurses|staff|employees|team|personnel)\b", 0.85),
]
_PM_TITLE_MGMT = re.compile(
    r"\b(?:manager|mgr|director|dir\.?|supervisor|superintendent|vp|vice president|svp|evp|chief|head of|team lead|lead)\b",
    IC,
)
_PM_ROLE_HINT = re.compile(
    r"\b(?:direct reports?|people manager|charge nurses?|subordinates?|headcount|mentor\w*|"
    r"delegat(?:e|es|ing)\s+(?:duties|tasks|work)|"
    r"supervis(?:e|es|ing)\s+(?:a |the |our |other |all )?(?:team|staff|employees|associates|personnel|workers|nurses|technicians|engineers|analysts|crew|operations|work|students|interns)|"
    r"(?:responsible for|oversee(?:s|ing)?|direct(?:s|ing)?)\s+(?:hiring|staffing|personnel|employees|a team|the team|other employees|subordinates)|"
    r"(?:hire|hiring)\s+(?:and\s+)?(?:train|fire|supervise|manage|develop|onboard)|"
    r"performance\s+(?:reviews?|evaluations?|management)\s+(?:of|for)\s+(?:team|staff|direct|employees)|"
    r"(?:manag(?:e|es|ing)|oversee(?:s|ing)?|lead(?:s|ing)?)\s+(?:a |the |our |an )?(?:team|staff|employees|associates|crew|technicians|engineers|reps|analysts|department|branch|store|office|unit|facility|people|personnel|workers|nurses))\b",
    IC,
)


def people_management(t: str, title: str = "") -> Decision | None:
    cleaned = _PM_NEG_CLEAN.sub("", t)
    pos = _first(_PM_POS, cleaned)
    neg = _first(_PM_NEG, t)
    if (
        neg
        and (not pos or neg[1] >= pos[1])
        and not (_PM_TITLE_MGMT.search(title) and "direct reports" not in neg[0].re.pattern)
    ):
        return _dec("people_management", "ic", neg)
    if pos:
        return _dec("people_management", "manages_people", pos)
    if not _PM_TITLE_MGMT.search(title) and not _PM_ROLE_HINT.search(cleaned):
        ev = title.strip()[:200] if title.strip() else next((ln.strip()[:200] for ln in t.splitlines() if ln.strip()), "")
        if ev:
            return Decision("people_management", "ic", ev, 0.78, "t1")
    return None


# --- on_call -----------------------------------------------------------------------------------
_OC_NEG = [(r"\b(?:no|not|without)\s+(?:weekend\s+|night\s+)?on[- ]?call\b", 0.9),
           (r"\bon[- ]?call (?:is )?not required\b", 0.9)]
_OC_POS = [(r"\bon[- ]?call (?:rotation|schedule|duty|duties|support|coverage|shifts?|engineer|responsibilit\w+)\b", 0.92),
           (r"\b(?:participate in|join|be part of|part of) (?:an? |the )?(?:\w+ )?on[- ]?call\b", 0.92),
           (r"\bpager(?:duty)?\b", 0.85), (r"\b24/7 (?:on[- ]?call|support|coverage)\b", 0.7),
           (r"\bafter[- ]hours? (?:support|emergenc\w+|coverage|calls?)\b", 0.7),
           (r"\bon[- ]?call\b", 0.6)]


_OC_ANY_HINT = re.compile(
    r"\b(?:on[- ]?call|oncall|pager(?:duty)?|after[- ]?hours?|24/7|stand[- ]?by|"
    r"emergency\s+(?:rotation|coverage|support|response))\b",
    IC,
)


def on_call(t: str) -> Decision | None:
    neg = _first(_OC_NEG, t)
    if neg:
        return _dec("on_call", "no", neg)
    pos = _first(_OC_POS, t)
    if pos:
        return _dec("on_call", "yes", pos)
    if not _OC_ANY_HINT.search(t):
        return Decision("on_call", "unknown", "", 0.88, "t1")
    return None


# --- travel_required ---------------------------------------------------------------------------
_TR_NEG = [(r"\bno travel\b(?! (?:is )?(?:expected|required) in)", 0.9), (r"\btravel (?:is )?not required\b", 0.9),
           (r"\btravel requirement\s*:\s*(?:none|0%|no)\b", 0.9),
           (r"\b0% travel\b", 0.9), (r"\bdoes not (?:require|involve) (?:any )?travel\b", 0.9)]
_TR_POS = [(r"\b(?:up to |approximately |approx\.? |about |~|<|<=)?\d{1,3}(?:\s?[-–]\s?\d{1,3})?\s?% (?:of the time )?(?:travel|travelling|traveling)\b", 0.93),
           (r"\btravel(?:ling|ing)? (?:up to |approximately |approx\.? |about |~)?\d{1,3}\s?%", 0.93),
           (r"\btravel requirement\s*:\s*(?!none\b|0%|no\b)[^\n]{1,30}", 0.90),
           (r"\btravel(?:ing|ling)? (?:is |will be )?(?:required|expected)\b", 0.90),
           (r"\b(?:require|requires|requiring) (?:some |occasional |frequent |overnight |regional |local |domestic )?travel\b", 0.88),
           (r"\brequired to travel\b", 0.88),
           (r"\b(?:must be )?(?:willing|able|ability) to travel\b", 0.85),
           (r"\b(?:frequent|extensive|regular|occasional|some|moderate|overnight|domestic|business|periodic) travel\b", 0.82),
           (r"\btravel(?:s|ing|ling)? (?:to|between|throughout|across) (?:client|customer|other|various|job|assigned|field|regional|outlying|local) (?:sites?|locations?|offices?|areas?|stores?|accounts?|facilities?|cities)\b", 0.88),
           (r"\b(?:local |overnight )?travel (?:opportunity|position|role)\b", 0.85),
           (r"\b(?:conduct|perform)s?(?:ing)? (?:thorough )?(?:onsite|on-site|field) (?:assessments?|inspections?|visits?)\b", 0.84),
           (r"\bvisit(?:s|ing)? (?:client|customer|retail|store|job|patient|member) (?:sites?|locations?|homes?|stores?|facilities?)\b", 0.84)]
_TR_ANY_HINT = re.compile(
    r"\b(?:travel\w*|field\s+(?:tech\w*|engineer\w*|service|work|operations|visit\w*|rep\w*|sales|inspect\w*|crew|staff)|"
    r"(?:client|customer|site|home|patient|store|branch|facility)\s+visits?|"
    r"visit(?:s|ing)?\s+(?:client|customer|store|site|home|patient)|"
    r"mileage|overnight\b|onsite\s+assessment|on-site\s+assessment|driver'?s?\s+licen\w*|in[- ]home|flight\b)\b",
    IC,
)


def travel_required(t: str) -> Decision | None:
    neg = _first(_TR_NEG, t)
    if neg:
        return _dec("travel_required", "no", neg)
    pos = _first(_TR_POS, t)
    if pos:
        return _dec("travel_required", "yes", pos)
    if not _TR_ANY_HINT.search(t):
        return Decision("travel_required", "unknown", "", 0.85, "t1")
    return None


# --- relocation_required -----------------------------------------------------------------------
_RL_NEG = [(r"\bno relocation (?:is )?(?:required|necessary|needed)\b", 0.9),
           (r"\brelocation (?:is )?not (?:required|necessary|needed)\b", 0.9),
           (r"\bnot (?:required|expected) to relocate\b", 0.9)]
_RL_POS = [(r"\b(?:must|will|required to|need to|able to) (?:be willing to )?relocate\b", 0.9),
           (r"\brelocation (?:is )?(?:required|mandatory)\b", 0.92),
           (r"\bability to relocate\s*:", 0.90),
           (r"\brelocate before starting work\b", 0.90),
           (r"\bwilling(?:ness)? (?:to|or) relocate\b", 0.85),
           (r"\bopen to relocat(?:ion|ing)\b", 0.6)]
_RL_ANY_HINT = re.compile(r"\brelocat\w*", IC)


def relocation_required(t: str) -> Decision | None:
    neg = _first(_RL_NEG, t)
    if neg:
        return _dec("relocation_required", "no", neg)
    pos = _first(_RL_POS, t)
    if pos:
        return _dec("relocation_required", "yes", pos)
    if not _RL_ANY_HINT.search(t):
        return Decision("relocation_required", "unknown", "", 0.88, "t1")
    return None


# --- customer_facing ---------------------------------------------------------------------------
_CF_NEG = [(r"\bno (?:direct )?(?:customer|client) (?:contact|interaction)\b", 0.9), (r"\bnon[- ](?:customer|client)[- ]facing\b", 0.9),
           (r"\bnot (?:a )?(?:customer|client)[- ]facing\b", 0.9)]
_CF_POS = [(r"\b(?:customer|client|patient)[- ]facing\b", 0.90),
           (r"\binterfac(?:e|es|ing) with (?:internal and external )?(?:customers|clients|patients|guests)\b", 0.90),
           (r"\b(?:handl(?:e|ing)|resolv(?:e|ing)|respond(?:ing)? to|answer(?:ing)?)\s+(?:customer|client|patient|guest)\s+(?:inquiries|questions|requests|concerns|issues|complaints|calls|emails)\b", 0.90),
           (r"\b(?:interact|work|communicate|engage|collaborate|partner|deal)s?(?:ing)? (?:directly |closely |effectively )?with (?:our |the |team members and )?(?:customers|clients|patients|guests|members|residents)\b", 0.88),
           (r"\bcommunications? (?:to|with) (?:our )?(?:customers|clients|patients|guests)\b", 0.88),
           (r"\b(?:maximiz|improv|enhanc)(?:e|es|ing)\s+(?:our\s+|the\s+)?(?:customer|client|guest|patient)\s+(?:experience|satisfaction)\b", 0.88),
           (r"\b(?:deliver|provide|ensure|build|maintain|exceed|drive)(?:s|ing)? (?:a |an )?(?:world-class |exceptional |outstanding |excellent |quality |strong )?(?:customer|client|guest|patient) (?:experience|satisfaction|expectations|relationships?)\b", 0.86),
           (r"\b(?:provide|provides|providing|deliver|delivers|delivering|perform|performs|performing) (?:excellent |outstanding |quality |exceptional )?(?:customer|client)(?:/client)? service\b", 0.86),
           (r"\b(?:quality )?service to (?:our )?(?:customers|clients|patients|guests)\b", 0.86),
           (r"\b(?:meet(?:ing)? customer needs|provide clients with)\b", 0.86),
           (r"\b(?:care (?:for|to)|treat(?:ing)?|transport(?:ing)?|assist(?:ing)?) (?:diverse |our |the )?(?:patients|residents)\b", 0.86),
           (r"\b(?:patient (?:treatment|education|care plans|needs)|patient-centered|nursing (?:care|services) (?:for|to) patients|(?:supporting|providing|delivering|excellence in)\s+(?:direct\s+|quality\s+|efficient\s+)?patient\s+care)\b", 0.86),
           (r"\b(?:front\s+desk|receptionist|cashier|sales\s+associate|retail\s+associate|customer\s+service\s+(?:representative|associates?)|customer\s+success\s+manager|beauty\s+advisor)\b", 0.86),
           (r"\b(?:primary|first)\s+point\s+of\s+contact\s+(?:for|with)\s+(?:[\w]+\s+){0,2}(?:customers|clients|patients|guests|residents|investors|members|firms)\b", 0.86),
           (r"\b(?:meet(?:ing)?|exceed(?:ing)?)\s+(?:our\s+|the\s+)?(?:customer|client|patient|guest|resident)\s+(?:needs|expectations)\b", 0.86),
           (r"\b(?:calls|meetings|appointments|tours)\s+with\s+(?:[\w]+\s+){0,2}(?:customers|clients|patients|guests|residents|prospects)\b", 0.86),
           (r"\b(?:managing|manage|build(?:ing)?|maintain(?:ing)?)\s+(?:our\s+|a\s+|the\s+)?(?:diverse\s+)?(?:client|customer)\s+(?:portfolio|relationships?|accounts?)\b", 0.86),
           (r"\b(?:teach(?:ing|es)?|educat(?:e|es|ing)|instruct(?:s|ing)?|prepar(?:e|ing))\s+(?:[\w\-,]+\s+){0,3}students\b", 0.86),
           (r"\b(?:resident\s+(?:relations|retention|satisfaction)|residents\s+and\s+clients)\b", 0.86),
           (r"\b(?:in[- ]home|in[- ]store|in[- ]person)\s+(?:design\s+)?(?:appointments|consultations|visits)\s+(?:alongside|with)\s+(?:customers|clients|patients)\b", 0.86),
           (r"\b(?:serve|serving|assist|assisting|greet|greeting|support|supporting) (?:our |the )?(?:customers|clients|patients|guests)\b", 0.82),
           (r"\bcustomer service\b", 0.55), (r"\bclient (?:relationships?|meetings?|calls?)\b", 0.72)]


def customer_facing(t: str) -> Decision | None:
    neg = _first(_CF_NEG, t)
    if neg:
        return _dec("customer_facing", "no", neg)
    return _dec("customer_facing", "yes", _first(_CF_POS, t))


# --- work_mode (text only; the platform remote_allowed column is NEVER read here) ----------------
_WM_ONSITE_NEG = [(r"\b(?:this (?:is )?(?:a )?)?(?:not|non)[- ]remote\b", 0.92), (r"\bno remote work\b", 0.92)]
_WM_HYBRID = [
    (r"\bhybrid\b(?!\s+(?:car|vehicle|cloud|model|approach|architecture|solar|electric|energy|learning|event|system|engine|powertrain|role of))", 0.88),
    (r"\b\d\s*(?:-|to|\u2013)?\s*\d?\s*days?\s+(?:per|a|each)?\s*(?:week\s+|month\s+)?(?:in|at|from|on[- ]?site)\s+(?:the\s+|our\s+|[\w\s]{1,25}\s+)?(?:office|onsite|on[- ]?site)\b", 0.90),
    (r"\b(?:in[- ]the[- ]office|in[- ]office)\s+\d\s+days?\b", 0.92),
]
_WM_REMOTE = [
    (r"\b(?:fully|100%|completely|entirely|100 percent)\s+(?:remote|distributed)\b", 0.95),
    (r"\bremote[- ](?:first|position|role|opportunity|job|work|environment)\b", 0.90),
    (r"\bremote(?:,\s*[a-z-]+){1,2}\s+(?:position|role|opportunity|job)\b", 0.90),
    (r"\b(?:this|the)\s+(?:position|role|job)\s+is\s+(?:a\s+)?(?:fully\s+)?remote\b", 0.92),
    (r"\(\s*remote\s*\)|\bremote\s*\((?:us|usa|u\.s\.)\)|\blocation\s*:\s*remote\b", 0.90),
    (r"\b(?:work(?:ing)?\s+(?:from\s+home|remotely)|work\s+from\s+anywhere|from\s+(?:a\s+)?home[- ]based\s+office|telecommut\w+)\b", 0.86),
]
_WM_ONSITE = [
    (r"\b(?:work|working|be|required to be|report)\s+(?:fully\s+)?(?:on[- ]?site|in[- ]office|in[- ]person)\b", 0.90),
    (r"\b(?:on[- ]?site|in[- ]office|in[- ]person)\s+(?:position|role|job|only|work|schedule|attendance)\b", 0.90),
    (r"\b(?:on[- ]?site|in[- ]office)\b(?!\s+(?:gym|fitness|parking|cafeteria|cafe|dining|childcare|daycare|clinic|medical|nurse|amenities|laundry|interview|events?|visit|support|assessments?|training|lab))", 0.82),
]


def work_mode(t: str, title: str = "") -> Decision | None:
    neg = _first(_WM_ONSITE_NEG, t)
    if neg:
        return _dec("work_mode", "onsite", neg)
    if title:
        m_title_onsite = re.search(r"(?:\(\s*on[- ]?site\s*\)|[-–|]\s*on[- ]?site\s*$)", title, IC)
        if m_title_onsite:
            return Decision("work_mode", "onsite", m_title_onsite.group(0).strip(), 0.92, "t1")
    h, r = _first(_WM_HYBRID, t), _first(_WM_REMOTE, t)
    if h:  # hybrid wins over a stray "remote" mention but with lower confidence when paired with remote
        m, c = h
        if re.search(r"hybrid\s*/\s*remote|remote\s*/\s*hybrid", t, IC):
            return Decision("work_mode", "hybrid", m.group(0).strip(), 0.65, "t1")
        return Decision("work_mode", "hybrid", m.group(0).strip(), c - (0.15 if r else 0), "t1")
    if title:
        m_title_remote = re.search(r"(?:\(\s*remote\s*\)|[-–|]\s*remote\s*$)", title, IC)
        if m_title_remote:
            return Decision("work_mode", "remote", m_title_remote.group(0).strip(), 0.90, "t1")
    if r:
        return _dec("work_mode", "remote", r)
    ons = _first(_WM_ONSITE, t)
    if ons:
        return _dec("work_mode", "onsite", ons)
    m_camel = re.search(r"\bemployment type\s*:\s*[^,\n]*,\s*(onsite|on-site|remote|hybrid)\b|\b(onsite|on-site)(?=[A-Z])", t, IC)
    if m_camel:
        tok = (m_camel.group(1) or m_camel.group(2)).lower()
        val = "remote" if "remote" in tok else "hybrid" if "hybrid" in tok else "onsite"
        return Decision("work_mode", val, m_camel.group(0).strip()[:200], 0.84, "t1")
    return None


# --- seniority (title + text) --------------------------------------------------------------------
_SN_TITLE = [
    ("intern", r"\bintern(?:ship)?\b|\bco-?op\b", 0.95),
    ("lead", r"(?<!to )(?<!to the )(?<!for )(?<!for the )\b(?:director|vp|vice president|chief|head of|svp|evp)\b", 0.88),
    ("lead", r"\b(?<!account )(?<!sales )executive\b(?!\s+assistant\b)", 0.85),
    ("lead", r"\bmanager\s+of\s+managers\b", 0.88),
    ("senior", r"\bprincipal\b", 0.80),
    ("senior", r"\bstaff\s+(?:software|systems|security|data|ml|ai|platform|backend|frontend|full[- ]?stack|devops|sre|cloud|product|design|research|engineer|developer|architect|scientist)\b", 0.82),
    ("mid", r"\bsenior\s+associate\b", 0.82),
    ("senior", r"\b(?:senior|sr\.?)\b(?!\s+associate\b)", 0.88),
    ("junior", r"\b(?:junior|jr\.?|entry[- ]level|trainee|new grad(?:uate)?|apprentice)\b", 0.90),
    ("senior", r"\b(?:manager|mgr|superintendent)\b(?!\s+of\s+managers)", 0.72),
    ("senior", r"\b(?:iv|4|iii|3)\b$", 0.60),
    ("mid", r"\b(?:ii|2)\b$", 0.55),
    ("junior", r"\b(?:i|1)\b$", 0.55),
]
_YEARS = re.compile(r"\b(\d{1,2})\s?\+?\s?(?:-|–|to)?\s?(\d{1,2})?\s?\+?\s?years?(?:\s+of)?\s+(?:[\w/]+\s+){0,2}experience\b", IC)


def seniority(title: str, text: str) -> Decision | None:
    best = None
    for v, p, c in _SN_TITLE:
        m = re.search(p, title, IC)
        if m and (best is None or c > best[2]):
            best = (v, m, c)
    if best:
        return Decision("seniority", best[0], best[1].group(0).strip(), best[2], "t1")
    m = re.search(r"\b(?:entry[- ]level|new grad(?:uate)?s?)\b", text, IC)
    if m:
        return Decision("seniority", "junior", m.group(0), 0.70, "t1")
    m = _YEARS.search(text)
    if m:
        n = int(m.group(1))
        if n < 25:
            v = "junior" if n <= 1 else "mid" if n <= 4 else "senior"
            return Decision("seniority", v, m.group(0).strip(), 0.60, "t1")
    return None


# --- salary_range -------------------------------------------------------------------------------
_NUM = r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
_CUR_TOK = r"(?:[$£€]|\bUSD\b|\bGBP\b|\bEUR\b)"
_UNIT_OPT = r"(?:\s*(?:/|per\s+)?(?:hr|hour|yr|year|annum|wk|week|mo|month)\.?)?"
_SAL = re.compile(
    rf"({_CUR_TOK})?\s?([$£€])?\s?{_NUM}\s?([kK])?{_UNIT_OPT}\s?(?:-|–|—|to|and|through)\s?(?:({_CUR_TOK})\s?)?(?:[$£€]\s?)?{_NUM}\s?([kK])?",
    IC,
)
_SAL1_AFTER = re.compile(
    rf"({_CUR_TOK})\s?(?:[$£€]\s?)?{_NUM}\s?([kK])?\s*(?:/\s*(hour|hr|year|yr|month|mo|week|wk)|(?:per\s+|an?\s+)?(hour|hr|hourly|year|yr|yearly|annum|annually|month|monthly|week|weekly|biweekly|salary)\b)",
    IC,
)
_SAL1_BEFORE = re.compile(
    rf"(?<![a-z])(hourly\s+(?:pay(?:\s+rate)?|rate|wage)|pay\s+rate|salary(?:\s+range)?|base\s+(?:pay|salary)|compensation|starting\s+(?:pay|rate|salary)|wage|pay(?=\s*[:\-–]))\s*[:\-–]?\s*\n?\s*({_CUR_TOK})\s?(?:[$£€]\s?)?{_NUM}\s?([kK])?",
    IC,
)
_BAD_AFTER = re.compile(
    r"\s*(?:million|billion|mm\b|bn\b|m\b|b\b|in\s+(?:revenue|sales|funding|assets)|pay\s+increase|increase\b|raise\b|differential|bonus|stipend|allowance|"
    r"users?\b|customers?\b|clients?\b|employees?\b|records?\b|requests?\b|sq\.?\s*ft\b|sqft\b|miles?\b|km\b|followers?\b|subscribers?\b|downloads?\b|visitors?\b|views?\b|patients?\b|students?\b|members?\b|items?\b|products?\b|units?\b|orders?\b)",
    IC,
)
_BAD_WINDOW = re.compile(r"\b(?:sign[- ]?on|signing\s+bonus|relocation|tuition|reimbursement|401\(?k\)?|matching|match(?:es|ing)?|deductible|copay|out[- ]of[- ]pocket|referral\s+bonus|retention\s+bonus|scholarship|grant|penalty|fine\b|valued?\s+at|value\s+of|given\s+over)\b", IC)
_PAY_CTX = re.compile(r"\b(?:salary|pay|compensation|wage|rate|base|ote|package|usd|gbp|eur|annual|year|yr|hour|hr)\b|[$£€]", IC)
_PERIOD = [("hourly", r"hour|/hr|hr\b|hourly"), ("yearly", r"year|/yr|yr\b|annum|annual|salary"), ("monthly", r"month|/mo\b"),
           ("weekly", r"week|/wk\b"), ("biweekly", r"biweekly")]
_CUR_MAP = {"$": "USD", "USD": "USD", "£": "GBP", "GBP": "GBP", "€": "EUR", "EUR": "EUR"}
_MONEYISH = re.compile(r"[$£€]\s?\d|\b(?:salary|compensation|pay range|hourly rate|per hour|annual(?:ly)?|base pay)\b", IC)
_SAL_PREFIX = re.compile(
    r"(?:salaries|salary(?:\s+range)?|base\s+(?:pay|salary)|pay\s+rate|hourly\s+(?:pay|rate|wage)|compensation)\s*(?:from|of|is|:|-|–)?\s*$",
    IC,
)


def _val(a: str, dec: str | None, k: str | None) -> float:
    v = float(a.replace(",", "") + ("." + dec if dec else ""))
    return v * 1000 if k else v


def _same_line_window(t: str, start: int, end: int) -> tuple[str, int]:
    """Return (clause_window, window_start) bounded by newlines and sentence/semicolon boundaries."""
    line_lo = t.rfind("\n", 0, start) + 1
    line_hi = t.find("\n", end)
    if line_hi == -1:
        line_hi = len(t)
    lo = max(line_lo, start - 35)
    hi = min(line_hi, end + 20)
    for sep in (". ", "; ", ".\t"):
        p = t.rfind(sep, lo, start)
        if p != -1:
            lo = max(lo, p + len(sep))
    m_dot = re.search(r"(?<!\d)\.(?=\s|[A-Z]|$)|;", t[end:hi])
    if m_dot:
        hi = end + m_dot.start()
    return t[lo:hi], lo


def _bad_context(t: str, start: int, end: int) -> bool:
    if _BAD_AFTER.match(t, end):
        return True
    win, win_lo = _same_line_window(t, start, end)
    bad = _BAD_WINDOW.search(win)
    if not bad:
        return False
    # If an explicit salary header precedes the match, a trailing bonus phrase after the match shouldn't cancel it.
    before_seg = t[max(0, start - 40): start]
    return not (win_lo + bad.start() >= end and bool(_SAL_PREFIX.search(before_seg)))


def _same_line_before(t: str, start: int) -> str:
    line_lo = t.rfind("\n", 0, start) + 1
    return t[max(line_lo, start - 35): start]


def _period(after: str, before: str, lo: float, hi: float) -> tuple[str, bool]:
    for name, p in _PERIOD:
        if re.search(p, after, IC):
            if name == "hourly" and hi > 500:
                continue
            if name == "monthly" and hi < 500:
                continue
            return name, True
    for name, p in _PERIOD:
        if re.search(p, before, IC):
            if name == "hourly" and hi > 500:
                continue
            if name == "monthly" and hi < 500:
                continue
            if name == "yearly" and hi <= 500:
                continue
            return name, True
    return ("yearly" if lo >= 1000 else "hourly"), False


def parse_salary(t: str) -> tuple[Decision | None, bool]:
    """Return (decision, any_money_signal). Plausibility filter drops '$5 million' and benefits noise."""
    for m in _SAL.finditer(t):
        c1a, c1b, n1, d1, k1, c2, n2, d2, k2 = m.groups()
        cur_tok = c1a or c1b or c2
        if not cur_tok and not (k2 and _PAY_CTX.search(t[max(0, m.start() - 40): m.end() + 40])):
            continue
        if _bad_context(t, m.start(), m.end()):
            continue
        lo, hi = _val(n1, d1, k1), _val(n2, d2, k2)
        if not k1 and k2 and lo >= 10 and lo * 1000 <= hi:
            lo *= 1000
        if lo > hi or hi < 7 or (lo < 1000 <= hi and not k1):  # "$20 - $4,000" is noise
            continue
        after = m.group(0) + " " + t[m.end(): m.end() + 25]
        before = _same_line_before(t, m.start())
        per, explicit = _period(after, before, lo, hi)
        if not explicit and 500 < lo < 10000 and not k1 and not k2:
            continue  # ambiguous weekly/biweekly/monthly without explicit unit
        if per == "hourly" and (lo < 7 or hi > 500):
            continue
        if per == "yearly" and hi < 1000:
            continue
        cur = _CUR_MAP.get((cur_tok or "$").upper(), "USD")
        d = Decision("salary_range", {"min": lo, "max": hi, "currency": cur, "period": per},
                     m.group(0).strip()[:200], 0.95 if explicit else 0.88, "t1")
        return d, True
    for m in _SAL1_BEFORE.finditer(t):
        lbl, cur_tok, n1, d1, k1 = m.groups()
        if _bad_context(t, m.start(), m.end()):
            continue
        lo = _val(n1, d1, k1)
        per, explicit = _period(t[m.end(): m.end() + 25], lbl, lo, lo)
        if not explicit and 500 < lo < 10000 and not k1:
            continue
        if (per == "hourly" and (lo < 7 or lo > 500)) or (per == "yearly" and lo < 1000):
            continue
        cur = _CUR_MAP.get(cur_tok.upper(), "USD")
        d = Decision("salary_range", {"min": lo, "max": lo, "currency": cur, "period": per},
                     m.group(0).strip()[:200], 0.90, "t1")
        return d, True
    for m in _SAL1_AFTER.finditer(t):
        cur_tok, n1, d1, k1, u1, u2 = m.groups()
        unit = u1 or u2
        if _bad_context(t, m.start(), m.end()):
            continue
        lo = _val(n1, d1, k1)
        per, _ = _period("/" + unit if u1 else unit, _same_line_before(t, m.start()), lo, lo)
        if (per == "hourly" and (lo < 7 or lo > 500)) or (per == "yearly" and lo < 1000):
            continue
        cur = _CUR_MAP.get(cur_tok.upper(), "USD")
        d = Decision("salary_range", {"min": lo, "max": lo, "currency": cur, "period": per},
                     m.group(0).strip()[:200], 0.88, "t1")
        return d, True
    return None, bool(_MONEYISH.search(t))


def salary_range(t: str) -> Decision | None:
    d, signal = parse_salary(t)
    if d:
        return d
    if not signal:  # nothing money-like anywhere: low-conf unknown (thresholded on val)
        return Decision("salary_range", "unknown", "", 0.50, "t1")
    return None


# Trigger patterns used for negative-evidence validation on val (enabled iff val miss rate <= 3%).
NEGATIVE_EVIDENCE_TRIGGERS: dict[str, re.Pattern[str]] = {
    "work_mode": re.compile(
        r"\b(?:remote\w*|hybrid|on[- ]?site|onsite|in[- ]?office|in[- ]?person|telecommut\w*|"
        r"work\s+from\s+(?:home|anywhere)|wfh|home[- ]based|virtual)\b", IC,
    ),
    "people_management": _PM_ROLE_HINT,
    "on_call": _OC_ANY_HINT,
    "travel_required": _TR_ANY_HINT,
    "relocation_required": _RL_ANY_HINT,
    "customer_facing": re.compile(
        r"\b(?:custom\w*|client\w*|patient\w*|guest\w*|resident\w*|member\w*|retail|sales|"
        r"front[- ]desk|reception\w*|cashier|hospitality|patron\w*|shopper\w*|consumer\w*|"
        r"account\s+(?:manager|executive|rep\w*)|call\s+center|help\s*desk|service\s+desk)\b", IC,
    ),
    "seniority": re.compile(
        r"\b(?:intern\w*|co-?op|junior|jr\.?|entry[- ]level|trainee|new\s+grad\w*|apprentice|"
        r"mid[- ]?level|associate|senior|sr\.?|lead|principal|staff|director|vp|vice\s+president|"
        r"chief|head\s+of|manager|mgr|executive|years?\s+(?:of\s+)?experience)\b", IC,
    ),
    "salary_range": _MONEYISH,
}
NEGATIVE_EVIDENCE_ENABLED = {"on_call", "travel_required", "relocation_required"}


def has_negative_evidence_trigger(field: str, title: str, description: str) -> bool:
    t = listing_text(title, description)
    if field == "salary_range":
        d, sig = parse_salary(t)
        return bool(d or sig)
    if field == "people_management":
        return bool(_PM_TITLE_MGMT.search(title) or _PM_ROLE_HINT.search(t))
    return bool(NEGATIVE_EVIDENCE_TRIGGERS[field].search(t))


def run_rules(title: str, description: str) -> dict[str, Decision]:
    t = listing_text(title, description)
    out = {}
    for f, fn in (("on_call", on_call), ("travel_required", travel_required),
                  ("relocation_required", relocation_required), ("customer_facing", customer_facing),
                  ("salary_range", salary_range)):
        d = fn(t)
        if d:
            out[f] = d
    for f, fn in (("work_mode", work_mode), ("people_management", people_management)):
        d = fn(t, title)
        if d:
            out[f] = d
    d = seniority(title, t)
    if d:
        out["seniority"] = d
    return out
