import numpy as np
import pandas as pd
import pytest

from adsb_guard import attacks, geo, model, pipeline, simulate, trust


@pytest.fixture(scope="module")
def anomaly_model():
    return model.train()


def test_haversine_paris_london():
    d = geo.haversine_m(48.8566, 2.3522, 51.5074, -0.1278)
    assert 340_000 < d < 345_000


def test_destination_bearing_roundtrip():
    lat, lon = geo.destination(48.85, 2.35, 73.0, 50_000)
    assert abs(geo.haversine_m(48.85, 2.35, lat, lon) - 50_000) < 1
    assert geo.angle_diff(geo.bearing_deg(48.85, 2.35, lat, lon), 73.0) < 0.5


def test_angle_diff_wraps():
    assert geo.angle_diff(359, 1) == pytest.approx(2)


def test_rssi_falls_with_distance():
    assert geo.expected_rssi_dbm(50_000) > geo.expected_rssi_dbm(150_000)


def test_clean_traffic_raises_no_alerts(anomaly_model):
    clean, _, _ = simulate.simulate_traffic(n_aircraft=30, duration=600, seed=555)
    clean["label"] = 0
    f = pipeline.detect(clean, anomaly_model)
    assert len(trust.alerts(f)) == 0


def test_every_demo_attack_is_detected(anomaly_model):
    _, events, _, metrics = pipeline.run(anomaly_model=anomaly_model)
    missed = [e["attack"] for e in metrics["per_event"] if not e["detected"]]
    assert not missed, f"missed: {missed}"
    assert metrics["false_alerts"] == 0
    assert set(events["attack"]) == {"ghost_ground", "ghost_drone", "teleport", "drift",
                                     "subtle_drift", "altitude", "duplicate_icao"}


def test_ml_catches_subtle_drift_before_rules(anomaly_model):
    """The slow drift stays under every rule threshold; the ML model should see it first."""
    def ttd(mode):
        _, _, _, m = pipeline.run(anomaly_model=anomaly_model, mode=mode)
        e = next(e for e in m["per_event"] if e["attack"] == "subtle_drift")
        return e["time_to_detect_s"] if e["detected"] else 10**6
    assert ttd("fused") < 60 < ttd("rules")


def test_trust_stays_in_range(anomaly_model):
    f, _, _, _ = pipeline.run(anomaly_model=anomaly_model)
    assert f["trust"].between(0, 100).all()


def test_trust_recovers_after_single_bad_message():
    df = pd.DataFrame({"icao": ["A"] * 30, "t": np.arange(30)})
    pen = np.zeros(30)
    pen[5] = 80
    tr = trust.trust_scores(df, pen)
    assert tr[5] == pytest.approx(80)       # one bad message: -20 points
    assert tr[-1] == pytest.approx(100)     # fully recovered later
    assert tr.min() > trust.ALERT_BELOW     # never alerts


def test_duplicate_icao_is_flagged():
    clean, tracks, used = simulate.simulate_traffic(n_aircraft=5, duration=200, seed=3)
    df, events = attacks.inject(clean, tracks, used, seed=4,
                                scenario=[("duplicate_icao", 50, 100)])
    from adsb_guard.features import build_features
    f = build_features(df)
    clone = f[(f["attack"] == "duplicate_icao")]
    assert (clone["dup_distance_km"] > 5).mean() > 0.5
