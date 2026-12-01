"""Cascade routing (T1 rules -> T2 GLiNER2 -> T3 LLM), per-field threshold tuning, T2 calibration and scoring."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from . import llm_tier
from .gliner_tier import run_gliner
from .rules import run_rules
from .schema import FIELDS, UNKNOWN, Decision, enforce_evidence, listing_text

GRID = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
NEVER = 1.01  # threshold that no confidence reaches: the tier never decides this field
MIN_CAL_SAMPLES = 12


@dataclass
class Cheap:
    """Everything the cheap tiers produce for one listing (tuning and routing both read this)."""
    t1: dict[str, Decision]
    t2: dict[str, Decision]
    lat_t1: float
    lat_t2: float


def _fit_isotonic(xs: list[float], ys: list[bool]) -> list[list[float]]:
    """Pool Adjacent Violators Algorithm (PAVA), returning sorted [x_max, prob] step pairs."""
    if not xs:
        return []
    groups: list[list[float]] = []
    for x, y in sorted(zip(xs, ys), key=lambda pair: (pair[0], pair[1])):
        if groups and groups[-1][0] == x:
            groups[-1][1] += int(y)
            groups[-1][2] += 1
        else:
            groups.append([float(x), float(int(y)), 1.0])
    blocks: list[list[float]] = []
    for x_max, sy, cnt in groups:
        blocks.append([x_max, sy, cnt])
        while len(blocks) >= 2 and (blocks[-2][1] / blocks[-2][2]) > (blocks[-1][1] / blocks[-1][2]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b2[0], b1[1] + b2[1], b1[2] + b2[2]])
    return [[b[0], b[1] / b[2]] for b in blocks]


def _fit_platt(xs: list[float], ys: list[bool], l2: float = 0.5) -> tuple[float, float]:
    """L2-regularized 1D logistic calibration with non-decreasing monotonicity guard."""
    n = len(xs)
    mean_y = sum(ys) / n
    a, b = 1.0, math.log((mean_y + 0.05) / (1.0 - mean_y + 0.05))
    b0 = b
    for _ in range(80):
        g_a, g_b, h_aa, h_ab, h_bb = l2 * a, l2 * (b - b0), l2, 0.0, l2
        for x, y in zip(xs, ys):
            z = max(-30.0, min(30.0, a * x + b))
            p = 1.0 / (1.0 + math.exp(-z))
            diff = p - float(y)
            w = p * (1.0 - p) + 1e-6
            g_a += diff * x
            g_b += diff
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-7:
            break
    if a < 0.0:
        return 0.0, math.log((mean_y + 1e-4) / (1.0 - mean_y + 1e-4))
    return float(a), float(b)


def _fit_cal(method: str, xs: list[float], ys: list[bool]) -> dict:
    if method == "isotonic":
        return {"type": "isotonic", "points": _fit_isotonic(xs, ys)}
    a, b = _fit_platt(xs, ys)
    return {"type": "platt", "a": a, "b": b}


def calibrate_score(conf: float, cal: dict | None) -> float:
    """Map raw confidence via fitted VAL calibrator (identity when cal is None)."""
    if not cal:
        return conf
    if cal["type"] == "isotonic":
        pts = cal["points"]
        if not pts:
            return conf
        for x_max, val in pts:
            if conf <= x_max:
                return val
        return pts[-1][1]
    if cal["type"] == "platt":
        z = max(-30.0, min(30.0, cal["a"] * conf + cal["b"]))
        return 1.0 / (1.0 + math.exp(-z))
    return conf


def cheap_pass(title: str, description: str, fields: list[str]) -> Cheap:
    t0 = time.perf_counter()
    t1 = run_rules(title, description)
    lat1 = time.perf_counter() - t0
    text = listing_text(title, description)
    t2, lat2 = run_gliner(text, [f for f in fields])
    return Cheap({f: enforce_evidence(d, text) for f, d in t1.items() if f in fields},
                 {f: enforce_evidence(d, text) for f, d in t2.items()}, lat1, lat2)


def _ok(d: Decision | None) -> bool:
    return d is not None and "dropped" not in d.extra and d.faithful is not False


def route(field: str, c: Cheap, th: dict, text: str) -> Decision | None:
    """Return the cheap-tier Decision if some tier is confident enough, else None (escalate to T3)."""
    d1 = c.t1.get(field)
    if d1 is not None and d1.conf >= th["t1"] and _ok(enforce_evidence(d1, text)):
        return d1
    d2 = c.t2.get(field)
    if d2 is not None:
        d2 = enforce_evidence(d2, text)
        if d2.known and calibrate_score(d2.conf, th.get("cal_pos")) >= th["t2_pos"]:
            return d2
        if not d2.known and "dropped" not in d2.extra and calibrate_score(d2.conf, th.get("cal_unk")) >= th["t2_unk"]:
            return d2
    return None


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 0.01 * max(abs(b), 1)


def is_correct(field: str, pred, gold) -> bool | None:
    """True/False, or None when the listing cannot judge this prediction (no gold / unverifiable)."""
    if field == "salary_range":
        if gold is None:
            return None  # no label: the denominator must not depend on the prediction
        return (isinstance(pred, dict)
                and all(gold[k] is None or _close(pred.get(k), gold[k]) for k in ("min", "max"))
                and pred.get("currency") == gold["currency"] and pred.get("period") == gold["period"])
    if gold is None:
        return None
    if field == "work_mode":
        if pred == UNKNOWN:
            return False
        return (pred == "remote") == (gold == "remote")
    return pred == gold


def _pick_raw(cands: list[tuple[float, bool]], target: float, grid: list[float]) -> tuple[float, dict]:
    for g in grid:
        acc = [ok for c, ok in cands if c >= g]
        if acc and sum(acc) / len(acc) >= target:
            return g, {"threshold": g, "n": len(acc), "precision": round(sum(acc) / len(acc), 3),
                       "met": True, "calibration": "raw"}
    best = max(((sum(ok for c, ok in cands if c >= g) / n, g, n) for g in grid if (n := sum(c >= g for c, _ in cands))),
               default=None)
    return NEVER, {"threshold": NEVER, "n": 0, "precision": None, "met": False, "calibration": "raw",
                   "best_possible": best and {"precision": round(best[0], 3), "at": best[1], "n": best[2]}}


def _pick_t2(cands: list[tuple[float, bool]], target: float) -> tuple[float, dict | None, dict]:
    """Select raw or 5-fold OOF-validated calibrated (Platt/isotonic) T2 threshold on VAL."""
    th_raw, rep_raw = _pick_raw(cands, target, GRID)
    if len(cands) < MIN_CAL_SAMPLES:
        return th_raw, None, rep_raw
    best_th, best_cal, best_rep = th_raw, None, rep_raw
    best_n = rep_raw["n"]
    xs = [c for c, _ in cands]
    ys = [ok for _, ok in cands]
    for method in ("platt", "isotonic"):
        oof_scores: list[float] = []
        for idx, (x, _) in enumerate(cands):
            fold = idx % 5
            tr_x = [xs[i] for i in range(len(cands)) if i % 5 != fold]
            tr_y = [ys[i] for i in range(len(cands)) if i % 5 != fold]
            cal_f = _fit_cal(method, tr_x, tr_y)
            oof_scores.append(calibrate_score(x, cal_f))
        cal_full = _fit_cal(method, xs, ys)
        for g in GRID:
            acc_oof = [ys[i] for i, s in enumerate(oof_scores) if s >= g]
            full_scores = [calibrate_score(x, cal_full) for x in xs]
            acc_full = [ys[i] for i, s in enumerate(full_scores) if s >= g]
            if acc_oof and sum(acc_oof) / len(acc_oof) >= target and acc_full and sum(acc_full) / len(acc_full) >= target:
                if len(acc_full) > best_n:
                    best_n = len(acc_full)
                    best_th = g
                    best_cal = cal_full
                    best_rep = {
                        "threshold": g,
                        "n": len(acc_full),
                        "precision": round(sum(acc_full) / len(acc_full), 3),
                        "oof_n": len(acc_oof),
                        "oof_precision": round(sum(acc_oof) / len(acc_oof), 3),
                        "met": True,
                        "calibration": method,
                    }
                break
    return best_th, best_cal, best_rep


def tune(records: list[tuple[Cheap, object, str]], field: str, target: float = 0.95) -> tuple[dict, dict]:
    """Pick the LOWEST thresholds (most cheap decisions) whose accepted decisions are >= target correct on val."""
    rep: dict = {"target": target}
    c1 = [(c.t1[field].conf, ok) for c, g, _ in records if field in c.t1 and _ok(c.t1[field])
          and (ok := is_correct(field, c.t1[field].value, g)) is not None]
    t1, rep["t1"] = _pick_raw(c1, target, sorted({c for c, _ in c1}) or [NEVER])
    left = [(c, g) for c, g, _ in records if not (field in c.t1 and _ok(c.t1[field]) and c.t1[field].conf >= t1)]
    pos = [(c.t2[field].conf, ok) for c, g in left if field in c.t2 and _ok(c.t2[field]) and c.t2[field].known
           and (ok := is_correct(field, c.t2[field].value, g)) is not None]
    unk = [(c.t2[field].conf, ok) for c, g in left if field in c.t2 and _ok(c.t2[field]) and not c.t2[field].known
           and (ok := is_correct(field, UNKNOWN, g)) is not None]
    t2_pos, cal_pos, rep["t2_pos"] = _pick_t2(pos, target)
    t2_unk, cal_unk, rep["t2_unk"] = _pick_t2(unk, target)
    thresholds: dict = {"t1": t1, "t2_pos": t2_pos, "t2_unk": t2_unk}
    if cal_pos is not None:
        thresholds["cal_pos"] = cal_pos
    if cal_unk is not None:
        thresholds["cal_unk"] = cal_unk
    return thresholds, rep


def run_cascade(title: str, description: str, c: Cheap, fields: list[str], ths: dict, llm: bool = True) -> tuple[dict, dict]:
    """Route each field; escalate the rest in ONE LLM call. Returns (decisions, info)."""
    text = listing_text(title, description)
    out, esc = {}, []
    for f in fields:
        d = route(f, c, ths[f], text)
        if d:
            out[f] = d
        else:
            esc.append(f)
    info = {"escalated": esc, "usage": None, "error": None}
    if esc and llm:
        try:
            dec, usage = llm_tier.extract(text, esc)
            out.update(dec)
            info["usage"] = usage
        except llm_tier.LLMUnavailable as e:
            info["error"] = str(e)
    for f in esc:
        out.setdefault(f, Decision(f, UNKNOWN, "", 0.0, "none"))
    return out, info


__all__ = ["FIELDS", "Cheap", "calibrate_score", "cheap_pass", "is_correct", "route", "run_cascade", "tune"]
