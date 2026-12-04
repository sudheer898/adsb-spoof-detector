"""Command line entry point.

    python -m adsb_guard run         # one scenario: metrics + dashboard data
    python -m adsb_guard benchmark   # 10 random scenarios x 3 detector modes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import model as ml
from . import pipeline
from .rules import RULE_CODES, RULES

ROOT = Path(__file__).resolve().parent.parent
REASON_BITS = RULE_CODES + ["ML_ANOMALY"]


def _bitmask(reasons: str) -> int:
    m = 0
    for r in reasons.split(","):
        if r in REASON_BITS:
            m |= 1 << REASON_BITS.index(r)
    return m


def export_dashboard(f: pd.DataFrame, events: pd.DataFrame, al: pd.DataFrame,
                     metrics: dict, benchmark: dict | None, path: Path) -> None:
    """Write a compact, columnar JSON replay for the web dashboard."""
    f = f.sort_values(["t", "icao"])
    keys = (f["icao"] + np.where(f["stream"] == "clone", "*", "")).to_numpy()
    frames = []
    for t, g in f.groupby("t", sort=True):
        idx = g.index
        frames.append([
            int(t),
            keys[f.index.get_indexer(idx)].tolist(),
            g["lat"].round(4).tolist(),
            g["lon"].round(4).tolist(),
            g["alt_ft"].astype(int).tolist(),
            g["gs_kt"].astype(int).tolist(),
            g["track_deg"].round(0).astype(int).tolist(),
            g["trust"].round(0).astype(int).tolist(),
            [_bitmask(r) for r in g["reasons"]],
            g["event_id"].astype(int).tolist(),
        ])
    callsigns = dict(zip(f["icao"], f["callsign"]))
    data = {
        "meta": {"duration": int(f["t"].max()) + 1, "aircraft": int(f["icao"].nunique()),
                 "receivers": [{"name": n, "lat": la, "lon": lo} for n, la, lo, _ in
                               __import__("adsb_guard.geo", fromlist=["RECEIVERS"]).RECEIVERS],
                 "reasons": REASON_BITS,
                 "reason_text": {c: d for c, d, *_ in RULES} | {
                     "ML_ANOMALY": "The anomaly model (Local Outlier Factor) finds this aircraft's recent behaviour unlike normal traffic"}},
        "callsigns": callsigns,
        "frame_fields": ["t", "key", "lat", "lon", "alt_ft", "gs_kt", "track", "trust",
                         "reasons", "event_id"],
        "frames": frames,
        "events": events.to_dict(orient="records"),
        "alerts": al.to_dict(orient="records"),
        "metrics": {k: v for k, v in metrics.items() if k != "per_event"},
        "per_event": metrics["per_event"],
        "benchmark": benchmark,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def benchmark(model: ml.AnomalyModel, n: int = 10) -> dict:
    rows = []
    for i in range(n):
        for mode in ("rules", "ml", "fused"):
            _, _, _, m = pipeline.run(seed=100 + i, attack_seed=200 + i, anomaly_model=model, mode=mode)
            rows.append(dict(scenario=i, mode=mode, event_recall=m["event_recall"],
                             false_alerts=m["false_alerts"],
                             ttd=m["median_time_to_detect_s"],
                             msg_precision=m["message_level"]["precision"],
                             msg_recall=m["message_level"]["recall"],
                             msg_f1=m["message_level"]["f1"],
                             per_attack=[(e["attack"], e["detected"], e["time_to_detect_s"])
                                         for e in m["per_event"]]))
    df = pd.DataFrame(rows)
    summary = {}
    for mode, g in df.groupby("mode"):
        per_attack: dict = {}
        ttd_by_attack: dict = {}
        for evs in g["per_attack"]:
            for k, det, ttd in evs:
                per_attack.setdefault(k, []).append(det)
                if det and ttd is not None:
                    ttd_by_attack.setdefault(k, []).append(ttd)
        summary[mode] = dict(
            scenarios=int(len(g)),
            event_recall=round(float(g["event_recall"].mean()), 3),
            false_alerts_per_scenario=round(float(g["false_alerts"].mean()), 2),
            median_time_to_detect_s=round(float(g["ttd"].dropna().median()), 1),
            message_precision=round(float(g["msg_precision"].mean()), 3),
            message_recall=round(float(g["msg_recall"].mean()), 3),
            message_f1=round(float(g["msg_f1"].mean()), 3),
            detection_rate_by_attack={k: round(float(np.mean(v)), 2) for k, v in sorted(per_attack.items())},
            median_ttd_by_attack_s={k: round(float(np.median(v)), 1) for k, v in sorted(ttd_by_attack.items())},
        )
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="adsb_guard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="run the demo scenario and export dashboard data")
    b = sub.add_parser("benchmark", help="evaluate rules vs ML vs fused on many scenarios")
    b.add_argument("-n", type=int, default=10)
    args = ap.parse_args(argv)

    print("Training anomaly model on attack-free traffic ...")
    model = ml.train()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    if args.cmd == "benchmark":
        summary = benchmark(model, args.n)
        (results / "benchmark.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return

    f, events, al, metrics = pipeline.run(anomaly_model=model)
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default))
    al.to_csv(results / "alerts.csv", index=False)
    bench_path = results / "benchmark.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else None
    export_dashboard(f, events, al, metrics, bench, ROOT / "web" / "data" / "scenario.json")
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_event"}, indent=2))
    print(pd.DataFrame(metrics["per_event"])[["attack", "callsign", "detected", "time_to_detect_s"]]
          .to_string(index=False))
