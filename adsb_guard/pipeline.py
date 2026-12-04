"""End-to-end run: simulate → attack → features → rules + ML → trust → alerts → metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import attacks, model as ml, rules, simulate, trust
from .features import build_features

RECOVERY_S = 30   # after an attack on a real aircraft, its next 30 s are not scored


def detect(df: pd.DataFrame, anomaly_model: ml.AnomalyModel, mode: str = "fused") -> pd.DataFrame:
    f = build_features(df)
    r = rules.apply_rules(f)
    f = f.join(r)
    f["ml_score"] = anomaly_model.score(f)
    f["ml_flag"] = f["ml_score"] >= anomaly_model.threshold
    rule_pen = f["rule_penalty"].to_numpy(dtype=float)
    ml_score = f["ml_score"].to_numpy()
    if mode == "rules":
        ml_score = np.zeros_like(ml_score)
    elif mode == "ml":
        rule_pen = np.zeros_like(rule_pen)
    f["penalty"] = trust.penalties(rule_pen, ml_score, anomaly_model.threshold)
    hits = f["rule_hits"] if mode != "ml" else pd.Series("", index=f.index)
    ml_tag = np.where(f["ml_flag"] & (mode != "rules"), "ML_ANOMALY", "")
    f["reasons"] = [",".join(x for x in (h, m) if x) for h, m in zip(hits, ml_tag)]
    f["trust"] = trust.trust_scores(f, f["penalty"].to_numpy())
    return f


def scoring_mask(f: pd.DataFrame, events: pd.DataFrame) -> np.ndarray:
    """Rows to score at message level: drop each victim's short recovery window."""
    keep = np.ones(len(f), dtype=bool)
    for e in events.itertuples():
        m = ((f["icao"] == e.icao) & (f["t"] >= e.t_end) & (f["t"] < e.t_end + RECOVERY_S)
             & (f["label"] == 0))
        keep &= ~m.to_numpy()
    return keep


def _prf(y, p):
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=round(prec, 3), recall=round(rec, 3), f1=round(f1, 3),
                tp=tp, fp=fp, fn=fn)


def evaluate(f: pd.DataFrame, events: pd.DataFrame, al: pd.DataFrame) -> dict:
    mask = scoring_mask(f, events)
    y = f["label"].to_numpy().astype(bool)[mask]
    pred = (f["trust"].to_numpy() < trust.ALERT_BELOW)[mask]

    ev_rows, matched = [], set()
    for e in events.itertuples():
        hit = al[(al["icao"] == e.icao) & (al["t_open"] <= e.t_end + 10) & (al["t_close"] >= e.t_start)]
        detected = len(hit) > 0
        ttd = int(max(hit["t_open"].min() - e.t_start, 0)) if detected else None
        matched.update(hit.index)
        ev_rows.append(dict(event_id=e.event_id, attack=e.attack, icao=e.icao, callsign=e.callsign,
                            t_start=e.t_start, t_end=e.t_end, detected=detected,
                            time_to_detect_s=ttd,
                            reasons=",".join(sorted(set(",".join(hit["reasons"]).split(",")) - {""}))))
    ev = pd.DataFrame(ev_rows)
    false_alerts = int(len(al) - len(matched))
    n_aircraft = f["icao"].nunique()
    return dict(
        messages=int(len(f)),
        aircraft=int(n_aircraft),
        attack_events=int(len(events)),
        events_detected=int(ev["detected"].sum()),
        event_recall=round(float(ev["detected"].mean()), 3),
        median_time_to_detect_s=float(ev["time_to_detect_s"].dropna().median())
        if ev["detected"].any() else None,
        false_alerts=false_alerts,
        message_level=_prf(y, pred),
        per_event=ev.to_dict(orient="records"),
    )


def run(seed: int = 7, attack_seed: int = 11, n_aircraft: int = 30, duration: int = 600,
        anomaly_model: ml.AnomalyModel | None = None, mode: str = "fused"):
    anomaly_model = anomaly_model or ml.train()
    clean, tracks, used = simulate.simulate_traffic(n_aircraft, duration, seed)
    df, events = attacks.inject(clean, tracks, used, seed=attack_seed)
    f = detect(df, anomaly_model, mode)
    al = trust.alerts(f)
    return f, events, al, evaluate(f, events, al)
