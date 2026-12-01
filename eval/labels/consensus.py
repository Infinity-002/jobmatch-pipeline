"""Validate partial labeller files, merge available votes, and quantify agreement.

Three valid voters need two agreeing votes. With one or two available voters,
all must agree. Missing/invalid fields abstain; unknown is a valid label.
The guide's empty-evidence IC exception applies to labels only, not extraction.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from extract.schema import ENUMS, HIDDEN_FIELDS, MAX_EVIDENCE

HERE = Path(__file__).parent
FIELDS = {f: set(ENUMS[f]) for f in HIDDEN_FIELDS}
LABELLERS = ("agent1", "agent2", "agent3")


def validate_line(line: str, descs: dict[str, str]) -> tuple[str, dict[str, str]] | None:
    try:
        o = json.loads(line)
        if not isinstance(o, dict):
            return None
        jid = str(o["job_id"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if jid not in descs:
        return None
    out = {}
    for f, vals in FIELDS.items():
        x = o.get(f)
        if not isinstance(x, dict) or not isinstance(x.get("value"), str) or x["value"] not in vals:
            continue
        v, ev = x["value"], x.get("evidence", "")
        if not isinstance(ev, str) or len(ev) > MAX_EVIDENCE:
            continue
        if v == "unknown" or (v == "ic" and ev == "") or (ev and ev in descs[jid]):
            out[f] = v
    return jid, out


def load_votes(raw_dir: Path, descs: dict[str, str], snapshots: dict[str, str] | None = None) -> dict:
    votes, conflicts = {}, set()
    snapshots = snapshots if snapshots is not None else {p.name: p.read_text(errors="replace") for p in sorted(raw_dir.glob("*.jsonl"))}
    for name, content in snapshots.items():
        lab = Path(name).stem.rsplit("_", 1)[0]
        if lab not in LABELLERS:
            continue
        for line in content.splitlines():
            r = validate_line(line, descs)
            if not r:
                continue
            target = votes.setdefault(lab, {}).setdefault(r[0], {})
            for f, v in r[1].items():
                key = (lab, r[0], f)
                if key in conflicts:
                    continue
                if f in target and target[f] != v:
                    target.pop(f)
                    conflicts.add(key)  # conflicting duplicates abstain instead of last-writer wins
                else:
                    target[f] = v
    return votes


def cohen(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n**2
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def fleiss(rows: list[list[str]]) -> float | None:
    if not rows or len(rows[0]) < 2 or len({len(r) for r in rows}) != 1:
        return None
    n, total = len(rows[0]), len(rows)
    cats = {v for r in rows for v in r}
    pe = sum((sum(r.count(c) for r in rows) / (total * n)) ** 2 for c in cats)
    po = sum((sum(r.count(c)**2 for c in cats) - n) / (n * (n - 1)) for r in rows) / total
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def build(votes: dict, descs: dict[str, str]) -> tuple[list[dict], list[dict], dict]:
    labs = sorted(votes)
    gold_rows, dis_rows = [], []
    for jid in descs:
        gold, review = {}, {}
        for f in FIELDS:
            vs = {lab: votes[lab][jid][f] for lab in labs if f in votes[lab].get(jid, {})}
            cnt = Counter(vs.values())
            accepted = None
            if cnt:
                top, k = cnt.most_common(1)[0]
                if k >= (2 if len(vs) >= 3 else len(vs)):
                    accepted = top
                    gold[f] = {"value": top, "n_votes": k, "of": len(vs)}
            if len(vs) < 3 or len(cnt) > 1:
                review[f] = {"votes": vs, "accepted": accepted, "missing": [lab for lab in LABELLERS if lab not in vs]}
        if gold:
            gold_rows.append({"job_id": jid, "labellers": labs, **gold})
        if review:
            dis_rows.append({"job_id": jid, "disagreements": review})
    rep = {"labellers": labs, "expected_labellers": list(LABELLERS),
           "complete": len(labs) == 3 and all(all(f in votes[lab].get(j, {}) for f in FIELDS) for lab in labs for j in descs),
           "listings_labelled": {lab: len(votes[lab]) for lab in labs}, "fields": {}}
    for f in FIELDS:
        full = [j for j in descs if all(f in votes[lab].get(j, {}) for lab in labs)] if labs else []
        pair, pair_n = {}, {}
        for a, b in itertools.combinations(labs, 2):
            overlap = [j for j in descs if f in votes[a].get(j, {}) and f in votes[b].get(j, {})]
            pair[f"{a}-{b}"] = cohen([votes[a][j][f] for j in overlap], [votes[b][j][f] for j in overlap])
            pair_n[f"{a}-{b}"] = len(overlap)
        rep["fields"][f] = {
            "n_fully_labelled": len(full), "fleiss_n_raters": len(labs),
            "fleiss_kappa": fleiss([[votes[lab][j][f] for lab in labs] for j in full]),
            "pairwise_cohen": pair, "pairwise_n": pair_n,
            "gold_n": sum(f in r for r in gold_rows),
            "gold_dist": dict(Counter(r[f]["value"] for r in gold_rows if f in r)),
            "gold_by_available_voters": dict(Counter(r[f]["of"] for r in gold_rows if f in r)),
        }
    return gold_rows, dis_rows, rep


def main(verbose: bool = True) -> dict:
    sample = [json.loads(line) for line in (HERE / "sample.jsonl").read_text().splitlines()]
    descs = {str(r["job_id"]): r["description"] for r in sample}
    snapshots = {p.name: p.read_text(errors="replace") for p in sorted((HERE / "raw").glob("*.jsonl"))}
    votes = load_votes(HERE / "raw", descs, snapshots)
    gold, dis, rep = build(votes, descs)
    quotes = {}
    rep["input_files"] = {}
    for name, content in snapshots.items():
        invalid = Counter()
        unusable = 0
        lab = Path(name).stem.rsplit("_", 1)[0]
        for line in content.splitlines():
            parsed = validate_line(line, descs)
            if parsed is None:
                unusable += 1
                continue
            jid, valid = parsed
            raw = json.loads(line)
            for f in FIELDS:
                if f not in valid:
                    invalid[f] += 1
                elif votes.get(lab, {}).get(jid, {}).get(f) == valid[f]:
                    quotes[(jid, f, valid[f])] = raw[f].get("evidence", "")
        rep["input_files"][name] = {"lines": len(content.splitlines()), "unusable_lines": unusable,
            "invalid_fields": dict(invalid), "sha256": hashlib.sha256(content.encode()).hexdigest()}
    for row in gold:
        for f in FIELDS:
            if f in row:
                row[f]["evidence"] = quotes.get((row["job_id"], f, row[f]["value"]), "")
    for name, rows in (("gold", gold), ("disagreements", dis)):
        (HERE / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (HERE / "consensus_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    if verbose:
        print(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    main()
