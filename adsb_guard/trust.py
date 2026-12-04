"""Per-aircraft trust score (0-100) and alerting.

Trust works like a leaky bucket. Every message subtracts `0.25 x penalty`,
where the penalty (0-100) combines the rules and the ML score, and trust
**recovers slowly** at +2 points per second. That way, a single noisy message
barely matters, but an aircraft that keeps misbehaving (even mildly) goes red and
stays red for a while.

An **alert** opens when an aircraft's trust stays below 40 for 3 seconds, and
closes when it climbs back above 60. The gap between 40 and 60 stops the alert
flapping on and off.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DRAIN = 0.25
RECOVER_PER_S = 2.0
ML_WEIGHT = 40.0
ALERT_BELOW = 40.0
ALERT_FOR_S = 3
CLEAR_ABOVE = 60.0


def penalties(rule_penalty: np.ndarray, ml_score: np.ndarray, ml_threshold: float) -> np.ndarray:
    ml_pen = np.where(ml_score >= ml_threshold, ML_WEIGHT * ml_score, 0.0)
    return np.clip(np.maximum(rule_penalty, ml_pen) + 0.25 * np.minimum(rule_penalty, ml_pen), 0, 100)


def trust_scores(df: pd.DataFrame, penalty: np.ndarray) -> np.ndarray:
    """Run the trust filter per aircraft in time order. Returns trust per row."""
    order = np.lexsort((df["t"].to_numpy(), df["icao"].to_numpy()))
    icao = df["icao"].to_numpy()[order]
    t = df["t"].to_numpy()[order]
    pen = penalty[order]
    out = np.empty(len(order))
    trust, last_icao, last_t = 100.0, None, 0
    for i in range(len(order)):
        if icao[i] != last_icao:
            trust, last_icao, last_t = 100.0, icao[i], t[i]
        trust = min(100.0, trust + RECOVER_PER_S * max(t[i] - last_t, 0))
        trust = max(0.0, trust - DRAIN * pen[i])
        last_t = t[i]
        out[i] = trust
    result = np.empty(len(order))
    result[order] = out
    return result


def alerts(df: pd.DataFrame, trust_col: str = "trust") -> pd.DataFrame:
    """Turn the trust time series into alert episodes (one row per alert)."""
    rows = []
    for icao, g in df.sort_values("t").groupby("icao"):
        low_since, open_at, worst, reasons = None, None, 100.0, set()
        recent: list = []                      # (t, reasons) of the last 30 s, to explain the alert
        for t, trust, hits in zip(g["t"], g[trust_col], g["reasons"]):
            recent = [(rt, rh) for rt, rh in recent if rt > t - 30] + [(t, hits)]
            if open_at is None:
                if trust < ALERT_BELOW:
                    low_since = t if low_since is None else low_since
                    if t - low_since >= ALERT_FOR_S:
                        open_at, worst = t, trust
                        reasons = {r for _, rh in recent for r in rh.split(",") if r}
                else:
                    low_since = None
            if open_at is not None:
                worst = min(worst, trust)
                reasons.update(r for r in hits.split(",") if r)
                if trust > CLEAR_ABOVE:
                    rows.append((icao, open_at, t, worst, reasons))
                    open_at, low_since = None, None
        if open_at is not None:
            rows.append((icao, open_at, int(g["t"].iloc[-1]), worst, reasons))
    return pd.DataFrame(
        [dict(icao=i, t_open=a, t_close=b, min_trust=round(w, 1), reasons=",".join(sorted(r)))
         for i, a, b, w, r in rows],
        columns=["icao", "t_open", "t_close", "min_trust", "reasons"])
