import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so plain `pytest` works

from eval.labels import consensus
from extract import rules
from extract.cascade import Cheap, is_correct, route, tune
from extract.llm_tier import build_schema, focus_text_with_meta, parse, trim
from extract.schema import Decision, enforce_evidence


@pytest.mark.parametrize("field,text,value", [
    ("travel_required", "Up to 30% travel to client sites", "yes"), ("travel_required", "There is no travel involved. No travel.", "no"),
    ("on_call", "Participate in an on-call rotation", "yes"), ("on_call", "This role has no on-call duties", "no"),
    ("relocation_required", "Must be willing to relocate to Austin", "yes"),
    ("people_management", "You will have 5 direct reports", "manages_people"),
    ("people_management", "An individual contributor role", "ic"),
    ("work_mode", "This is a fully remote position", "remote"), ("work_mode", "We follow a hybrid schedule", "hybrid"),
    ("customer_facing", "A customer-facing role", "yes"),
])
def test_rules_positive(field, text, value):
    d = rules.run_rules("Engineer", text)[field]
    assert d.value == value and d.evidence in text and 0 < d.conf <= 1


@pytest.mark.parametrize("field,text", [
    ("relocation_required", "We offer a relocation assistance package"), ("travel_required", "We are a travel industry leader"),
    ("people_management", "Mentor junior engineers and lead projects"), ("work_mode", "Remote sensing satellites"),
])
def test_rules_negative(field, text):
    assert field not in rules.run_rules("Engineer", text)


def test_on_call_negative_evidence_positive_and_negative():
    # No trigger -> conservative unknown at T1
    d = rules.run_rules("Engineer", "Take calls from customers")["on_call"]
    assert d.value == "unknown" and d.tier == "t1"
    # Trigger present without explicit yes/no -> leaves unresolved (None) for T2/T3 instead of guessing unknown
    assert "on_call" not in rules.run_rules("Engineer", "May assist with standby coverage on rare occasions")
    # Explicit positive and negative still resolve
    assert rules.run_rules("Engineer", "Participate in 24/7 support rotation")["on_call"].value == "yes"
    assert rules.run_rules("Engineer", "No after-hours or on-call duties; on-call is not required")["on_call"].value == "no"


def test_salary_range_and_noise():
    d = rules.run_rules("X", "Pay is $120,000 - $150,000 per year")["salary_range"]
    assert d.value == {"min": 120000.0, "max": 150000.0, "currency": "USD", "period": "yearly"}
    assert "salary_range" not in rules.run_rules("X", "We raised $5 million in funding. Salary competitive.")
    assert rules.run_rules("X", "No money talk here")["salary_range"].value == "unknown"


def test_evidence_substring_enforced():
    text = "Up to 30% travel"
    ok = enforce_evidence(Decision("travel_required", "yes", "30% travel", 0.9), text)
    bad = enforce_evidence(Decision("travel_required", "yes", "30% of the time", 0.9), text)
    empty = enforce_evidence(Decision("travel_required", "yes", "", 0.9), text)
    assert ok.value == "yes" and ok.faithful
    assert bad.value == empty.value == "unknown" and bad.faithful is False


def test_llm_parse_drops_fabricated_quote():
    out = parse(json.dumps({"on_call": "yes", "on_call_evidence": "pager duty"}), ["on_call"], "no such text", "t3")
    assert out["on_call"].value == "unknown"
    s = build_schema(["on_call", "salary_range"])
    assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])


def test_trim_drops_boilerplate_keeps_pay():
    t = trim("Build things. We are an equal opportunity employer. The range is $90,000 - $100,000 and EEO applies.")
    assert "equal opportunity" not in t and "$90,000" in t


def _cheap(f, v, conf, tier="t2"):
    d = Decision(f, v, "30% travel" if v != "unknown" else "", conf, tier)
    return Cheap({}, {f: d}, 0, 0) if tier == "t2" else Cheap({f: d}, {}, 0, 0)


def test_threshold_routing():
    th = {"t1": 0.9, "t2_pos": 0.8, "t2_unk": 0.9}
    text = "x 30% travel"
    assert route("travel_required", _cheap("travel_required", "yes", 0.85), th, text).tier == "t2"
    assert route("travel_required", _cheap("travel_required", "yes", 0.7), th, text) is None
    assert route("travel_required", _cheap("travel_required", "unknown", 0.85), th, text) is None
    assert route("travel_required", _cheap("travel_required", "yes", 0.95, "t1"), th, text).tier == "t1"
    assert route("travel_required", _cheap("travel_required", "yes", 0.95), th, "no quote here") is None  # fabricated quote escalates


def test_tune_picks_lowest_threshold_meeting_target_and_never_when_impossible():
    recs = [(_cheap("travel_required", "yes", c), g, "") for c, g in [(0.6, "no"), (0.7, "no"), (0.8, "yes"), (0.9, "yes"), (0.95, "yes")]]
    th, rep = tune(recs, "travel_required")
    assert th["t2_pos"] == 0.75 and rep["t2_pos"]["met"]
    bad = [(_cheap("travel_required", "yes", 0.9), "no", "")] * 3
    th, rep = tune(bad, "travel_required")
    assert th["t2_pos"] > 1 and not rep["t2_pos"]["met"]


def test_is_correct_platform_semantics():
    assert is_correct("work_mode", "hybrid", "other") and not is_correct("work_mode", "remote", "other")
    assert is_correct("seniority", "senior", None) is None
    g = {"min": 100, "max": 200, "currency": "USD", "period": "yearly"}
    assert is_correct("salary_range", "unknown", g) is False
    assert is_correct("salary_range", {**g, "min": 100.5}, g)
    assert not is_correct("salary_range", {**g, "currency": "EUR"}, g)
    assert not is_correct("salary_range", {**g, "period": "hourly"}, g)
    assert is_correct("salary_range", g, None) is None
    assert is_correct("salary_range", "unknown", None) is None
    assert not is_correct("work_mode", "unknown", "not_marked_remote")


def _votes(**by_lab):
    return {lab: {"j1": {"on_call": v}} for lab, v in by_lab.items()}


def test_consensus_majority_and_all_agree_when_fewer_than_three():
    descs = {"j1": "text"}
    gold, dis, _ = consensus.build(_votes(a="yes", b="yes", c="no"), descs)
    assert gold[0]["on_call"]["value"] == "yes"
    assert dis[0]["disagreements"]["on_call"]["accepted"] == "yes"
    gold, dis, _ = consensus.build(_votes(a="yes", b="no"), descs)  # two labellers must agree
    assert not gold and dis[0]["disagreements"]["on_call"]["votes"] == {"a": "yes", "b": "no"}


def test_consensus_validation_and_kappa():
    descs = {"j1": "needs on-call duty"}
    ok = json.dumps({"job_id": "j1", "on_call": {"value": "yes", "evidence": "on-call duty"}})
    assert consensus.validate_line(ok, descs)[1] == {"on_call": "yes"}
    for bad in [{"value": "yes", "evidence": "not in text"}, {"value": "maybe", "evidence": ""}]:
        assert consensus.validate_line(json.dumps({"job_id": "j1", "on_call": bad}), descs)[1] == {}
    assert consensus.validate_line("garbage", descs) is None
    assert consensus.fleiss([["a", "a"], ["b", "b"], ["a", "a"], ["b", "b"]]) == 1.0
    assert consensus.cohen(["a", "b", "a", "b"], ["b", "a", "b", "a"]) == -1.0


@pytest.mark.parametrize("evidence", ["x"*201, 123, [], None])
def test_evidence_rejects_bad_types_and_overlong_quotes(evidence):
    assert enforce_evidence(Decision("on_call", "yes", evidence, .9), "x"*300).value == "unknown"


def test_invalid_value_and_salary_rejected():
    for field, value in [("on_call", "maybe"), ("salary_range", {"min": -1}),
                         ("salary_range", {"min": 1, "max": 2, "currency": "USD", "period": "unknown"})]:
        assert not enforce_evidence(Decision(field, value, "pay", .9), "pay").known


def test_dropped_t1_and_t2_unknown_never_accepted():
    th = {"t1": .5, "t2_pos": .5, "t2_unk": .5}
    for tier in ("t1", "t2"):
        c = _cheap("on_call", "yes", 1, tier)
        assert route("on_call", c, th, "no exact evidence") is None
        assert route("on_call", c, th, "no exact evidence") is None


def test_partial_votes_are_unanimous_per_listing_field():
    votes = {"agent1": {"j1": {"on_call": "yes"}}, "agent2": {"j2": {"on_call": "no"}}}
    gold, _, report = consensus.build(votes, {"j1": "", "j2": ""})
    assert len(gold) == 2 and gold[0]["on_call"]["of"] == 1
    assert report["fields"]["on_call"]["pairwise_n"]["agent1-agent2"] == 0
    assert report["fields"]["on_call"]["fleiss_kappa"] is None


def test_partial_malformed_and_conflicting_duplicates(tmp_path):
    p = tmp_path / "agent1_00.jsonl"
    first = {"job_id": "j", "on_call": {"value": "yes", "evidence": "on call"}}
    second = {"job_id": "j", "on_call": {"value": "unknown", "evidence": ""}}
    p.write_text(json.dumps(first)+"\n{broken\n"+json.dumps(second)+"\n"+json.dumps(first))
    votes = consensus.load_votes(tmp_path, {"j": "on call"})
    assert votes["agent1"]["j"] == {}
    for invalid in ("[]", "null", "42", '{"job_id":"missing"}'):
        assert consensus.validate_line(invalid, {"j": "on call"}) is None
    over = {"job_id": "j", "on_call": {"value": "yes", "evidence": "a"*201}}
    assert consensus.validate_line(json.dumps(over), {"j": "a"*250})[1] == {}


def test_llm_malformed_output_returns_all_unknown():
    for content in ("{partial", "null", "[]"):
        assert parse(content, ["on_call"], "on call", "t3")["on_call"].value == "unknown"


def test_salary_scoring_denominator_independent_of_prediction():
    from eval.eval_fields import score
    g = {"min": 100, "max": 200, "currency": "USD", "period": "yearly"}
    decs = [Decision("salary_range", g), Decision("salary_range", "unknown")]
    assert score("salary_range", decs, [None, g])["n"] == 1
    assert score("salary_range", list(reversed(decs)), [None, g])["n"] == 1
    report = score("salary_range", [Decision("salary_range", g), Decision("salary_range")], [g, g])
    assert report["accuracy"] == .5 and report["f1_ci95_bootstrap"][0] < report["f1_ci95_bootstrap"][1]


def test_cascade_batches_only_unresolved_fields(monkeypatch):
    from extract.cascade import run_cascade
    calls = []
    def fake(text, fields):
        calls.append(fields)
        return {f: Decision(f, "unknown", tier="t3") for f in fields}, {"prompt": 12, "completion": 4, "latency": .1}
    monkeypatch.setattr("extract.llm_tier.extract", fake)
    c = _cheap("travel_required", "yes", .99, "t1")
    thresholds = {f: {"t1": .9, "t2_pos": .9, "t2_unk": .9} for f in ("travel_required", "on_call")}
    d, info = run_cascade("", "30% travel", c, list(thresholds), thresholds)
    assert calls == [["on_call"]] and d["travel_required"].tier == "t1"
    assert info["escalated"] == ["on_call"]


def test_platform_labels_preserve_currency_and_period():
    from eval.eval_fields import platform_label
    g = platform_label({"min_salary": "10", "max_salary": "20", "currency": "USD", "pay_period": "HOURLY", "remote_allowed": ""})
    assert g["salary_range"] == {"min": 10., "max": 20., "currency": "USD", "period": "hourly"}
    assert g["work_mode"] == "not_marked_remote" and g["seniority"] is None


def test_unknown_never_passes_dealbreaker_filter():
    from extract.schema import passes_dealbreaker
    assert not passes_dealbreaker(Decision("on_call", "unknown", faithful=True), {"unknown", "no"})
    no = enforce_evidence(Decision("on_call", "no", "No on-call"), "No on-call duties")
    assert passes_dealbreaker(no, {"no"})
    assert not passes_dealbreaker(Decision("on_call", "no"), {"no"})


def test_llm_rate_limit_retry_headers_and_disk_cache(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from extract import llm_tier
    calls, sleeps = [], []
    class RateLimit(Exception):
        def __init__(self):
            self.status_code = 429
            self.body = {"error": {"message": "tokens per minute"}}
            self.response = SimpleNamespace(headers={"retry-after": "1"})
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RateLimit()
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"on_call":"unknown","on_call_evidence":""}'), finish_reason="stop")],
                                     usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8))
        return SimpleNamespace(headers={"x-ratelimit-remaining-tokens": "5000", "x-ratelimit-reset-tokens": "2s"}, parse=lambda: completion)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    monkeypatch.setattr(llm_tier, "CACHE", tmp_path)
    monkeypatch.setattr(llm_tier, "_groq", lambda: fake)
    monkeypatch.setattr(llm_tier, "_pause", sleeps.append)
    monkeypatch.setattr(llm_tier, "_state", {"remaining_tokens": None, "remaining_requests": None, "unavailable": None})
    first = llm_tier.call([{"role": "user", "content": "listing"}], build_schema(["on_call"]))
    monkeypatch.setattr(llm_tier, "CACHE_ONLY", True)
    second = llm_tier.call([{"role": "user", "content": "listing"}], build_schema(["on_call"]))
    with pytest.raises(llm_tier.LLMUnavailable, match="cached-only"):
        llm_tier.call([{"role": "user", "content": "uncached listing"}], build_schema(["on_call"]))
    assert len(calls) == 2 and 2 in sleeps and second["cache_hit"]
    assert first["usage"] == second["usage"] == {"prompt": 20, "completion": 8}
    assert len(list(tmp_path.glob("*.error.json"))) == 1
    assert first["headers"]["x-ratelimit-remaining-tokens"] == "5000"


def test_llm_daily_limit_opens_circuit(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from extract import llm_tier
    calls = []
    class DailyLimit(Exception):
        def __init__(self):
            self.status_code = 429
            self.body = {"error": {"message": "TPD daily quota"}}
            self.response = SimpleNamespace(headers={})
    def create(**kwargs):
        calls.append(kwargs)
        raise DailyLimit()
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    monkeypatch.setattr(llm_tier, "CACHE", tmp_path)
    monkeypatch.setattr(llm_tier, "_groq", lambda: fake)
    monkeypatch.setattr(llm_tier, "_pause", lambda _: None)
    monkeypatch.setattr(llm_tier, "_state", {"remaining_tokens": None, "remaining_requests": None, "unavailable": None})
    for _ in range(2):
        with pytest.raises(llm_tier.LLMUnavailable, match="daily"):
            llm_tier.call([{"role": "user", "content": "listing"}], build_schema(["on_call"]))
    assert len(calls) == 1


def test_perfect_macro_f1_bootstrap_stays_perfect():
    from eval.eval_fields import score
    ds = [Decision('on_call', v, tier='t2') for v in ('yes', 'unknown', 'unknown')]
    report = score('on_call', ds, ['yes', 'unknown', 'unknown'])
    assert report['macro_f1'] == 1 and report['f1_ci95_bootstrap'] == [1, 1]
    gs = [{'min': i, 'max': i+1, 'currency': 'USD', 'period': 'hourly'} for i in range(20)]
    report = score('salary_range', [Decision('salary_range', g) for g in gs], gs)
    assert report['macro_f1'] == 1 and report['f1_ci95_bootstrap'] == [1, 1]


def test_failed_call_is_not_a_correct_unknown_prediction():
    from eval.eval_fields import score
    failed = score('on_call', [Decision('on_call', tier='none')], ['unknown'])
    predicted = score('on_call', [Decision('on_call', tier='t2')], ['unknown'])
    assert failed['accuracy'] == 0 and failed['unresolved_n'] == 1
    assert predicted['accuracy'] == 1 and predicted['unresolved_n'] == 0


def test_request_specific_400_does_not_disable_later_calls(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from extract import llm_tier
    calls = []
    class BadRequest(Exception):
        def __init__(self):
            self.status_code = 400
            self.body = {'error': {'message': 'failed_generation'}}
            self.response = SimpleNamespace(headers={})
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise BadRequest()
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{}'), finish_reason='stop')],
                                     usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8))
        return SimpleNamespace(headers={}, parse=lambda: completion)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    monkeypatch.setattr(llm_tier, 'CACHE', tmp_path)
    monkeypatch.setattr(llm_tier, '_groq', lambda: fake)
    monkeypatch.setattr(llm_tier, '_pause', lambda _: None)
    monkeypatch.setattr(llm_tier, '_state', {'remaining_tokens': None, 'remaining_requests': None, 'unavailable': None})
    with pytest.raises(llm_tier.LLMUnavailable, match='400'):
        llm_tier.call([{'role': 'user', 'content': 'first listing'}], {})
    assert llm_tier._state['unavailable'] is None
    assert llm_tier.call([{'role': 'user', 'content': 'second listing'}], {})['usage']['prompt'] == 20
    assert len(calls) == 2


def test_unresolved_is_an_error_without_inventing_a_target_class():
    from eval.eval_fields import score
    report = score('on_call', [Decision('on_call', 'yes', tier='t3'), Decision('on_call', tier='none')], ['yes', 'unknown'])
    assert report['accuracy'] == .5 and report['macro_f1'] == .5


def test_rare_positive_class_metrics_and_low_confidence():
    from eval.eval_fields import score
    on_call_rep = score(
        'on_call',
        [Decision('on_call', 'yes', tier='t1'), Decision('on_call', 'unknown', tier='t2'), Decision('on_call', 'yes', tier='t1')],
        ['yes', 'yes', 'unknown'],
    )
    assert on_call_rep['low_confidence'] is True
    pm = on_call_rep['positive_class']
    assert pm['tp'] == 1 and pm['pred_n'] == 2 and pm['gold_n'] == 2
    assert pm['precision'] == 0.5 and pm['recall'] == 0.5
    reloc_rep = score('relocation_required', [Decision('relocation_required', 'unknown', tier='t2')], ['yes'])
    assert reloc_rep['low_confidence'] is True
    assert reloc_rep['positive_class']['recall'] == 0.0
    assert reloc_rep['positive_class']['precision'] is None
    travel_rep = score('travel_required', [Decision('travel_required', 'yes', tier='t1')], ['yes'])
    assert travel_rep['low_confidence'] is False


@pytest.mark.parametrize("text,expected", [
    ("Pay is $120,000 - $150,000 per year", {"min": 120000.0, "max": 150000.0, "currency": "USD", "period": "yearly"}),
    ("Pay: $45/hr", {"min": 45.0, "max": 45.0, "currency": "USD", "period": "hourly"}),
    ("Base salary 120k–150k depending on level", {"min": 120000.0, "max": 150000.0, "currency": "USD", "period": "yearly"}),
    ("Base pay is USD $80,000.00/Yr. - USD $95,000.00/Yr.", {"min": 80000.0, "max": 95000.0, "currency": "USD", "period": "yearly"}),
    ("Hourly Pay: $18.00", {"min": 18.0, "max": 18.0, "currency": "USD", "period": "hourly"}),
    ("Salary Range\n$125,000.00 Salary", {"min": 125000.0, "max": 125000.0, "currency": "USD", "period": "yearly"}),
    ("Salary/Hourly Rate\n$70,000 – $80,000", {"min": 70000.0, "max": 80000.0, "currency": "USD", "period": "yearly"}),
    ("Contract length : About 6 months\nPay rate : $60 to $65", {"min": 60.0, "max": 65.0, "currency": "USD", "period": "hourly"}),
])
def test_salary_rules_positive(text, expected):
    d = rules.run_rules("Engineer", text)["salary_range"]
    assert d.value == expected and d.evidence in text and d.conf >= 0.88


@pytest.mark.parametrize("text", [
    "We raised $5 million in funding. Salary competitive.",
    "Get a $1.00 per hour pay increase after 6 months; salary competitive.",
    "Tuition reimbursement up to $5,250 per year. Competitive pay.",
    "Serving 50k-100k users daily with competitive salary.",
    "Referral bonus of $20 - $4,000 available with competitive pay.",
])
def test_salary_rules_negative(text):
    d = rules.run_rules("Engineer", text).get("salary_range")
    assert d is None or d.value == "unknown"


@pytest.mark.parametrize("title,text,expected", [
    ("Software Engineering Intern", "Build tools", "intern"),
    ("Junior Data Analyst", "Analyze data", "junior"),
    ("Senior Associate, Digital Strategy", "Plan strategy", "mid"),
    ("Sr. Software Engineer", "Write Python", "senior"),
    ("Staff Software Engineer", "Lead architecture", "senior"),
    ("Director of Engineering", "Lead org", "lead"),
    ("VP of Product", "Own roadmap", "lead"),
    ("Manager of Managers", "Lead leaders", "lead"),
    ("Software Engineer", "Requires 5+ years of experience in Python", "senior"),
])
def test_seniority_rules_positive(title, text, expected):
    d = rules.run_rules(title, text)["seniority"]
    assert d.value == expected and d.evidence in f"{title}\n{text}"


@pytest.mark.parametrize("title,text", [
    ("Executive Assistant to VP of Sales", "Calendar support"),
    ("Account Executive", "Sell software"),
    ("Staff Accountant", "Close the books"),
    ("Associate", "At least 18 years of age and 100 years of company history"),
])
def test_seniority_rules_no_false_lead_or_years(title, text):
    d = rules.run_rules(title, text).get("seniority")
    assert d is None or (d.value != "lead" and "years" not in d.evidence.lower())


@pytest.mark.parametrize("title,text,expected", [
    ("Engineer", "This is a remote-first role", "remote"),
    ("Engineer", "A remote, field-based position", "remote"),
    ("Assistant Controller | Bank | Remote", "Accounting", "remote"),
    ("Engineer", "Work 3 days a week in the office", "hybrid"),
    ("Engineer", "This is an on-site position", "onsite"),
    ("Engineer", "Required to work in-office daily", "onsite"),
    ("Design Engineer - Onsite", "Flexible telecommuting policy", "onsite"),
])
def test_work_mode_rules_positive(title, text, expected):
    d = rules.run_rules(title, text)["work_mode"]
    assert d.value == expected and d.evidence in f"{title}\n{text}"


def test_work_mode_rules_negative():
    assert "work_mode" not in rules.run_rules("Engineer", "Hybrid cloud platform with on-site gym and cafeteria")


@pytest.mark.parametrize("title,text,expected", [
    ("Engineering Manager", "You will have 5 direct reports", "manages_people"),
    ("Team Lead", "Manage a team of 8 engineers", "manages_people"),
    ("Supervisor", "Supervise staff on the floor", "manages_people"),
    ("Manager", "Experienced people manager needed", "manages_people"),
    ("Safety Specialist", "Direct Reports: None. Inspect equipment.", "ic"),
    ("Coordinator", "Will not have direct reports.", "ic"),
    ("Software Engineer", "Build backend APIs and write tests.", "ic"),
])
def test_people_management_rules_positive(title, text, expected):
    d = rules.run_rules(title, text)["people_management"]
    assert d.value == expected and d.evidence in f"{title}\n{text}"


@pytest.mark.parametrize("title,text", [
    ("Production Supervisor", "Individual contributor or early people leader"),
    ("Engineering Manager", "Build great products"),
])
def test_people_management_not_falsely_ic(title, text):
    d = rules.run_rules(title, text).get("people_management")
    assert d is None or d.value != "ic"


@pytest.mark.parametrize("field,text,expected", [
    ("travel_required", "Traveling required within work geography", "yes"),
    ("travel_required", "Travel Requirement: <10%", "yes"),
    ("travel_required", "Travel Requirement: None", "no"),
    ("travel_required", "Will require travel for test trips", "yes"),
    ("travel_required", "Build backend services in Python", "unknown"),
    ("relocation_required", "Ability to Relocate: Las Vegas: Relocate before starting work", "yes"),
    ("relocation_required", "Build backend services in Python", "unknown"),
    ("customer_facing", "Interfaces with customers during witness testing", "yes"),
    ("customer_facing", "Handling customer inquiries daily", "yes"),
    ("customer_facing", "Maximizing guest satisfaction", "yes"),
])
def test_travel_reloc_cf_rules_positive(field, text, expected):
    d = rules.run_rules("Specialist", text)[field]
    assert d.value == expected and (expected == "unknown" or d.evidence in text)


def test_t2_calibration_rescues_compressed_scores():
    from extract.cascade import calibrate_score
    # 15 samples where raw confidence 0.15-0.40 is 100% accurate (poorly calibrated low conf)
    recs = [(_cheap("relocation_required", "unknown", 0.12 + 0.02 * i), "unknown", "") for i in range(15)]
    th, rep = tune(recs, "relocation_required", target=0.95)
    assert rep["t2_unk"]["met"] and rep["t2_unk"]["calibration"] in ("platt", "isotonic")
    assert calibrate_score(0.15, th.get("cal_unk")) >= th["t2_unk"]


def test_new_token_budget_stops_uncached_calls_and_allows_cache(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from extract import llm_tier
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"on_call":"unknown","on_call_evidence":""}'), finish_reason="stop")],
                                     usage=SimpleNamespace(prompt_tokens=60, completion_tokens=40))
        return SimpleNamespace(headers={}, parse=lambda: completion)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    monkeypatch.setattr(llm_tier, "CACHE", tmp_path)
    monkeypatch.setattr(llm_tier, "_groq", lambda: fake)
    monkeypatch.setattr(llm_tier, "_state", {"remaining_tokens": None, "remaining_requests": None, "unavailable": None})
    monkeypatch.setattr(llm_tier, "NEW_TOKEN_BUDGET", 100)
    monkeypatch.setattr(llm_tier, "_new_tokens_used", 0)
    schema = build_schema(["on_call"])
    first = llm_tier.call([{"role": "user", "content": "listing 1"}], schema)
    assert first["cache_hit"] is False and llm_tier._new_tokens_used == 100
    assert llm_tier.call([{"role": "user", "content": "listing 1"}], schema)["cache_hit"] is True
    with pytest.raises(llm_tier.LLMUnavailable, match="budget"):
        llm_tier.call([{"role": "user", "content": "listing 2"}], schema)
    assert len(calls) == 1


def test_round2_salary_clause_and_ambiguous_period():
    d1 = rules.run_rules("Nurse", "Competitive starting salaries from $110,092 – $138,620 DOE Sign-On Bonus Eligible")["salary_range"]
    assert d1.value == {"min": 110092.0, "max": 138620.0, "currency": "USD", "period": "yearly"}
    d2 = rules.run_rules("Clerk", "Projects start at $17.00 per hour. Optional 401(k) plans.")["salary_range"]
    assert d2.value == {"min": 17.0, "max": 17.0, "currency": "USD", "period": "hourly"}
    # Mid-range figure without explicit unit must NOT be guessed as yearly
    assert "salary_range" not in rules.run_rules("Nurse", "Pay: $2,301.12")
    # Benefits noise on same clause still rejected
    d_bad = rules.run_rules("Engineer", "Tuition reimbursement up to $5,250 per year. Competitive pay.").get("salary_range")
    assert d_bad is None or d_bad.value == "unknown"


def test_round2_people_management_work_mode_seniority_cf():
    assert rules.run_rules("Coordinator", "Budgetary Responsibility: No\nDirect Reports: No")["people_management"].value == "ic"
    assert rules.run_rules("Coordinator", "Direct Reports: -")["people_management"].value == "ic"
    assert rules.run_rules("Director", "Oversee the team and budgets")["people_management"].value == "manages_people"
    assert rules.run_rules("Events", "Mostly remote, 1- 4 days at the Law Rocks office")["work_mode"].value == "hybrid"
    assert rules.run_rules("Sales", "Desire to work from a home-based office")["work_mode"].value == "remote"
    assert "work_mode" not in rules.run_rules("Sales", "3 days of PTO and home-based business products")
    assert rules.run_rules("Relationship Mgr, Commercial", "Manage accounts")["seniority"].value == "senior"
    assert rules.run_rules("Registered Nurse IV", "Patient care")["seniority"].value == "senior"
    assert rules.run_rules("Associate", "Primary point of contact for investors")["customer_facing"].value == "yes"
    assert rules.run_rules("Manager", "Managing a client portfolio")["customer_facing"].value == "yes"
    assert "customer_facing" not in rules.run_rules("Safety Specialist", "Ensure clean patient care operations in backend")


def test_focus_text_keeps_late_triggers_and_falls_back():
    filler = "Build internal backend services and collaborate with engineers. " * 90  # > 5000 chars
    text = f"Backend Engineer\nWe build reliable systems.\n{filler}\nAbility to travel up to 20% to client sites."
    focused, used_fb = focus_text_with_meta(text, ["travel_required"])
    assert not used_fb
    assert "Backend Engineer" in focused
    assert "Ability to travel up to 20% to client sites." in focused
    assert len(focused) < 1200
    # Fallback to trim when no field trigger matches
    plain = "Software Engineer\nWrite clean Python code and unit tests every day."
    fb_text, used_fb2 = focus_text_with_meta(plain, ["relocation_required"])
    assert used_fb2 and fb_text == trim(plain)


def test_cascade_skips_llm_when_all_fields_resolved(monkeypatch):
    from extract.cascade import run_cascade
    called = []
    monkeypatch.setattr("extract.llm_tier.extract", lambda *a, **k: called.append(1))
    c = Cheap(
        {"on_call": Decision("on_call", "unknown", "", 0.88, "t1"),
         "relocation_required": Decision("relocation_required", "unknown", "", 0.88, "t1")},
        {}, 0, 0,
    )
    ths = {f: {"t1": 0.85, "t2_pos": 1.01, "t2_unk": 1.01} for f in ("on_call", "relocation_required")}
    out, info = run_cascade("Engineer", "Build APIs", c, ["on_call", "relocation_required"], ths)
    assert called == [] and info["escalated"] == [] and info["usage"] is None
    assert out["on_call"].tier == "t1" and out["relocation_required"].tier == "t1"


def test_per_field_focus_policy_work_mode_seniority_and_section_drop():
    filler = "Collaborate across teams to build scalable workflows and pipelines. " * 15
    text = (
        "Quality Control Inspector\n"
        "Join our Mission Support Division in Collegeville, PA.\n"
        f"{filler}\n"
        "Qualifications\n"
        "Completion of a J.D. degree or Bachelor's degree.\n"
        "Minimum of four years of leadership experience in regulated labs.\n"
        "20/20 vision and hands-on supervision of testing.\n"
        "Health insurance, dental and vision insurance, 401(k).\n"
        "Travel up to 20% to client sites."
    )
    wm_focus, fb1 = focus_text_with_meta(text, ["work_mode", "travel_required"])
    sen_focus, fb2 = focus_text_with_meta(text, ["seniority"])
    other_focus, fb3 = focus_text_with_meta(text, ["travel_required"])
    assert not fb1 and not fb2 and not fb3
    for out in (wm_focus, sen_focus):
        assert "Mission Support Division" in out
        assert "Qualifications" in out
        assert "J.D. degree" in out
        assert "four years of leadership experience" in out
        assert "20/20 vision" in out
        assert "vision insurance" not in out
    assert "Qualifications" not in other_focus
    assert "Travel up to 20% to client sites." in other_focus


def test_json_validate_failed_400_falls_back_and_caches(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from extract import llm_tier

    calls = []

    class JsonValidateFailed(Exception):
        def __init__(self):
            self.status_code = 400
            self.body = {"error": {"code": "json_validate_failed", "message": "Failed to generate JSON"}}
            self.response = SimpleNamespace(headers={"x-ratelimit-remaining-tokens": "5000"})

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) <= 2:
            raise JsonValidateFailed()
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"on_call":"unknown","on_call_evidence":""}'), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=10),
        )
        return SimpleNamespace(headers={}, parse=lambda: completion)

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    monkeypatch.setattr(llm_tier, "CACHE", tmp_path)
    monkeypatch.setattr(llm_tier, "_groq", lambda: fake)
    monkeypatch.setattr(llm_tier, "_pause", lambda _: None)
    monkeypatch.setattr(llm_tier, "_state", {"remaining_tokens": None, "remaining_requests": None, "unavailable": None})
    schema = build_schema(["on_call"])
    res = llm_tier.call([{"role": "system", "content": "Extract."}, {"role": "user", "content": "listing"}], schema)
    assert res["fallback_mode"] == "json_object" and res["cache_hit"] is False
    assert calls[0]["temperature"] == 0 and calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["temperature"] == 0.2 and calls[1]["response_format"]["type"] == "json_schema"
    assert calls[2]["response_format"]["type"] == "json_object"
    cached = llm_tier.call([{"role": "system", "content": "Extract."}, {"role": "user", "content": "listing"}], schema)
    assert cached["cache_hit"] is True and len(calls) == 3
