"""Unsupervised anomaly model.

A Local Outlier Factor (LOF) model learns what *normal* traffic looks like from
an attack-free simulation, so it never sees an attack while training. It works on
the *persistent* behaviour of each aircraft: rolling medians of the kinematic and
radio residuals over the last 10 messages, plus the missing-receiver rate. That
lets it catch lies that are small but steady, and that never cross a single
rule's threshold (for example, a slow position drift).

The alarm threshold is calibrated on a second, independent attack-free
simulation, at its 99.9th percentile. Settings were picked on validation
scenarios (seeds 300-305), never on the test scenarios used in the benchmark.

Anomalies only count in the "bad" direction. LOF also flags points that are
unusually *clean* (for example, a weak aircraft heard by one receiver, so its
signal-pattern residual is exactly 0). So a message is only scored if at least
one feature is above its normal 90th percentile.

An aircraft's first 10 messages are not scored: its history features are still
warming up, and "no history yet" is not the same as "anomalous".

Isolation Forest and a robust-covariance (MCD) model were also tried; see
docs/04-results.md for why LOF was kept.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

from .features import ML_FEATURES, build_features
from .simulate import simulate_traffic

WARMUP_MSGS = 10
THRESHOLD_PCT = 99.9
N_NEIGHBORS = 50
TRAIN_SEED, CALIBRATION_SEED = 1234, 4321

CLIP = {"velocity_resid_kt": 500.0, "vrate_resid_fpm": 10_000.0,
        "rssi_spread_db": 30.0, "offset_shift_db": 30.0, "gap_rate": 1.0}


def _matrix(f: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.log1p(f[c].clip(0, CLIP[c.removesuffix("_r10")]))
                            for c in ML_FEATURES])


def _clean_features(seed: int, n_aircraft: int, duration: int) -> pd.DataFrame:
    clean, _, _ = simulate_traffic(n_aircraft=n_aircraft, duration=duration, seed=seed)
    f = build_features(clean)
    return f[f["n_seen"] >= WARMUP_MSGS]


@dataclass
class AnomalyModel:
    lof: LocalOutlierFactor
    lo: float          # median raw score on clean calibration data
    hi: float          # 99.99th percentile raw score on clean calibration data
    threshold: float   # alarm level on the 0-1 scale
    p90: np.ndarray    # per-feature 90th percentile on clean data (one-sided gate)

    def score(self, f: pd.DataFrame) -> np.ndarray:
        X = _matrix(f)
        s = np.clip((-self.lof.score_samples(X) - self.lo) / (self.hi - self.lo), 0.0, 1.0)
        worse_than_normal = (X > self.p90).any(axis=1)
        return np.where((f["n_seen"].to_numpy() >= WARMUP_MSGS) & worse_than_normal, s, 0.0)


def train(n_aircraft: int = 40, duration: int = 600) -> AnomalyModel:
    lof = LocalOutlierFactor(n_neighbors=N_NEIGHBORS, novelty=True)
    X_train = _matrix(_clean_features(TRAIN_SEED, n_aircraft, duration))
    lof.fit(X_train)
    cal = _clean_features(CALIBRATION_SEED, n_aircraft, duration)
    raw = -lof.score_samples(_matrix(cal))
    lo, hi = float(np.percentile(raw, 50)), float(np.percentile(raw, 99.99))
    model = AnomalyModel(lof, lo, hi, 1.0, np.percentile(X_train, 90, axis=0))
    gated = model.score(cal)
    model.threshold = float(np.percentile(gated, THRESHOLD_PCT))
    return model
