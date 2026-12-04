"""Attack injection.

ADS-B has no authentication, so anyone with a cheap software-defined radio can
transmit fake messages. Each function below adds one attack *event* to a clean
scenario and labels the affected messages with the attack type and an event id.

| Attack          | What the attacker does                                              |
| --------------- | ------------------------------------------------------------------- |
| ghost_ground    | Injects a fake aircraft from a rooftop radio near Paris             |
| ghost_drone     | Injects a fake aircraft from a radio on a drone, with power tuned   |
|                 | so the receivers see a plausible signal strength on average         |
| teleport        | Hijacks a real aircraft's identity and moves it 35 km away          |
| drift           | Slowly pulls a real aircraft's reported position off its true path  |
| subtle_drift    | The same at half the rate (~29 kt), below every rule threshold      |
| altitude        | Reports a steady descent while claiming level flight                |
| duplicate_icao  | Broadcasts a second, fake copy of a real aircraft's identity        |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import geo
from .simulate import Track, broadcast, fly, new_callsign, new_icao, random_flight

ROOFTOP_SPOOFER = (48.93, 2.52, 150.0)     # lat, lon, alt_ft
DRONE_SPOOFER = (49.02, 2.18, 3_000.0)


def _slice(track: Track, a: int, b: int) -> Track:
    return Track(*(getattr(track, f)[a:b] for f in Track.__dataclass_fields__))


def _label(df: pd.DataFrame, attack: str, event_id: int, stream: str = "main") -> pd.DataFrame:
    df = df.copy()
    df["attack"] = attack
    df["event_id"] = event_id
    df["stream"] = stream
    return df


def _matched_power(claimed: Track, spoofer) -> float:
    """dB offset that makes the receivers, on average, see a plausible RSSI.

    A careful attacker sets the power so the signal looks right overall, which
    gets the message heard by every receiver. What it cannot fix is the
    *pattern* across receivers, because the radio is in the wrong place.
    """
    diffs = []
    for rx in geo.RECEIVERS:
        want = geo.expected_rssi_dbm(geo.slant_range_m(claimed.lat, claimed.lon, claimed.alt_ft, rx))
        got = geo.expected_rssi_dbm(geo.slant_range_m(spoofer[0], spoofer[1], spoofer[2], rx))
        diffs.append(np.median(want - got))
    return float(np.mean(diffs))


def _replace_window(df, icao, a, b, new_rows):
    keep = ~((df["icao"] == icao) & (df["t"] >= a) & (df["t"] < b))
    return pd.concat([df[keep], new_rows], ignore_index=True)


def ghost(df, tracks, used, rng, t0, dur, event_id, spoofer, kind, tune_power):
    claimed = random_flight(rng, dur)
    icao, cs = new_icao(rng, used), new_callsign(rng)
    power = _matched_power(claimed, spoofer) if tune_power else rng.uniform(10, 25)
    rows = broadcast(rng, icao, cs, claimed, tx_lat=spoofer[0], tx_lon=spoofer[1],
                     tx_alt_ft=spoofer[2], tx_offset_db=power, t_start=t0)
    tracks[icao] = (cs, claimed, power)
    return pd.concat([df, _label(rows, kind, event_id)], ignore_index=True)


def ghost_ground(df, tracks, used, rng, t0, dur, event_id):
    return ghost(df, tracks, used, rng, t0, dur, event_id, ROOFTOP_SPOOFER, "ghost_ground", False)


def ghost_drone(df, tracks, used, rng, t0, dur, event_id):
    return ghost(df, tracks, used, rng, t0, dur, event_id, DRONE_SPOOFER, "ghost_drone", True)


def _victim(tracks, rng, exclude):
    choices = [k for k in tracks if k not in exclude]
    return choices[rng.integers(len(choices))]


def teleport(df, tracks, used, rng, t0, dur, event_id, victim):
    cs, true, offset = tracks[victim]
    seg = _slice(true, t0, t0 + dur)
    lat, lon = geo.destination(seg.lat, seg.lon, rng.uniform(0, 360), 35_000)
    fake = Track(seg.t - t0, lat, lon, seg.alt_ft, seg.gs_kt, seg.track_deg, seg.vrate_fpm)
    rows = broadcast(rng, victim, cs, fake, tx_lat=seg.lat, tx_lon=seg.lon,
                     tx_alt_ft=seg.alt_ft, tx_offset_db=offset, t_start=t0)
    return _replace_window(df, victim, t0, t0 + dur, _label(rows, "teleport", event_id))


def drift(df, tracks, used, rng, t0, dur, event_id, victim, rate_ms=30.0, kind="drift"):
    cs, true, offset = tracks[victim]
    seg = _slice(true, t0, t0 + dur)
    pull = rate_ms * np.arange(dur)                    # metres; 30 m/s is ~58 kt
    side = (seg.track_deg + rng.choice([-90, 90])) % 360
    lat, lon = geo.destination(seg.lat, seg.lon, side, pull)
    fake = Track(seg.t - t0, lat, lon, seg.alt_ft, seg.gs_kt, seg.track_deg, seg.vrate_fpm)
    rows = broadcast(rng, victim, cs, fake, tx_lat=seg.lat, tx_lon=seg.lon,
                     tx_alt_ft=seg.alt_ft, tx_offset_db=offset, t_start=t0)
    return _replace_window(df, victim, t0, t0 + dur, _label(rows, kind, event_id))


def subtle_drift(df, tracks, used, rng, t0, dur, event_id, victim):
    """Same as drift but at 15 m/s (~29 kt): below every rule threshold."""
    return drift(df, tracks, used, rng, t0, dur, event_id, victim, rate_ms=15.0, kind="subtle_drift")


def altitude(df, tracks, used, rng, t0, dur, event_id, victim):
    cs, true, offset = tracks[victim]
    seg = _slice(true, t0, t0 + dur)
    fake_alt = np.maximum(seg.alt_ft - 3_500.0 / 60.0 * np.arange(dur), 1_000.0)
    fake = Track(seg.t - t0, seg.lat, seg.lon, fake_alt, seg.gs_kt, seg.track_deg, seg.vrate_fpm)
    rows = broadcast(rng, victim, cs, fake, tx_lat=seg.lat, tx_lon=seg.lon,
                     tx_alt_ft=seg.alt_ft, tx_offset_db=offset, t_start=t0)
    return _replace_window(df, victim, t0, t0 + dur, _label(rows, "altitude", event_id))


def duplicate_icao(df, tracks, used, rng, t0, dur, event_id, victim):
    cs, true, _ = tracks[victim]
    k = min(t0, len(true.t) - 1)
    lat, lon = geo.destination(true.lat[k], true.lon[k], rng.uniform(0, 360), 60_000)
    clone = fly(rng, dur, lat, lon, true.track_deg[k], true.gs_kt[k], true.alt_ft[k], 0.0)
    power = _matched_power(clone, DRONE_SPOOFER)
    rows = broadcast(rng, victim, cs, clone, tx_lat=DRONE_SPOOFER[0], tx_lon=DRONE_SPOOFER[1],
                     tx_alt_ft=DRONE_SPOOFER[2], tx_offset_db=power, t_start=t0)
    # While two streams share one identity, that identity can't be trusted, so the
    # genuine stream is labelled as affected too.
    real = (df["icao"] == victim) & (df["t"] >= t0) & (df["t"] < t0 + dur)
    df = df.copy()
    df.loc[real, "attack"] = "duplicate_icao"
    df.loc[real, "event_id"] = event_id
    return pd.concat([df, _label(rows, "duplicate_icao", event_id, "clone")], ignore_index=True)


# Default scenario: (attack, start second, duration)
SCENARIO = [
    ("ghost_ground", 40, 150),
    ("teleport", 90, 60),
    ("ghost_drone", 150, 180),
    ("drift", 220, 120),
    ("altitude", 300, 90),
    ("duplicate_icao", 360, 120),
    ("ghost_ground", 430, 140),
    ("subtle_drift", 120, 150),
    ("teleport", 480, 50),
]

VICTIM_ATTACKS = {"teleport": teleport, "drift": drift, "subtle_drift": subtle_drift,
                  "altitude": altitude,
                  "duplicate_icao": duplicate_icao}
GHOST_ATTACKS = {"ghost_ground": ghost_ground, "ghost_drone": ghost_drone}


def inject(df, tracks, used, seed: int = 11, scenario=SCENARIO):
    """Apply every attack in `scenario`; returns the labelled DataFrame and an events table."""
    rng = np.random.default_rng(seed)
    genuine = list(tracks)
    victims: set = set()
    events = []
    for event_id, (kind, t0, dur) in enumerate(scenario):
        if kind in GHOST_ATTACKS:
            before = set(tracks)
            df = GHOST_ATTACKS[kind](df, tracks, used, rng, t0, dur, event_id)
            icao = (set(tracks) - before).pop()
        else:
            icao = _victim({k: tracks[k] for k in genuine}, rng, victims)
            victims.add(icao)
            df = VICTIM_ATTACKS[kind](df, tracks, used, rng, t0, dur, event_id, icao)
        events.append(dict(event_id=event_id, attack=kind, icao=icao,
                           callsign=tracks[icao][0], t_start=t0, t_end=t0 + dur))
    df = df.sort_values(["t", "icao"]).reset_index(drop=True)
    df["label"] = (df["attack"] != "none").astype(int)
    return df, pd.DataFrame(events)
