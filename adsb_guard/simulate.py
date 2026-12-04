"""Synthetic ADS-B traffic over the Paris region.

Each aircraft follows a realistic kinematic path (cruise, climb or descent with
occasional coordinated turns). Every second it broadcasts a position message,
which the three ground receivers hear with a signal strength (RSSI) that depends
on the distance from the *physical transmitter*. For genuine aircraft, that is
the aircraft itself. For spoofed messages, it is the attacker's radio on the ground.

The output is one row per received message, in the same spirit as a decoded
ADS-B feed (for example, OpenSky state vectors), plus ground-truth labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import geo

AIRLINES = ["AFR", "EZY", "RYR", "DLH", "KLM", "BAW", "TVF", "VLG", "SWR", "IBE"]
MSG_DROPOUT = 0.08          # probability a broadcast is not decoded at all
RX_DROPOUT = 0.05           # probability one receiver misses a decoded message
RX_SENSITIVITY_DBM = -100.0 # weaker signals are not decoded
SHADOWING_DB = 1.5          # random fading on each receiver's RSSI
TX_POWER_SPREAD_DB = 3.0    # transponders differ in output power


@dataclass
class Track:
    """True (or fake) kinematic state of one transmitter, one row per second."""
    t: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt_ft: np.ndarray
    gs_kt: np.ndarray
    track_deg: np.ndarray
    vrate_fpm: np.ndarray


def fly(rng: np.random.Generator, duration: int, lat0: float, lon0: float,
        heading0: float, gs0: float, alt0: float, vrate0: float,
        alt_floor: float = 2_000.0, alt_ceiling: float = 39_000.0) -> Track:
    """Integrate a plausible flight path at 1 Hz."""
    t = np.arange(duration)
    lat = np.empty(duration); lon = np.empty(duration)
    alt = np.empty(duration); gs = np.empty(duration)
    trk = np.empty(duration); vr = np.empty(duration)

    # Turn schedule: a few coordinated turns at 1.5-3 deg/s.
    turn_rate = np.zeros(duration)
    for _ in range(rng.integers(0, 3)):
        start = rng.integers(0, max(1, duration - 60))
        length = rng.integers(15, 45)
        turn_rate[start:start + length] = rng.choice([-1, 1]) * rng.uniform(1.5, 3.0)

    la, lo, h, s, a, v = lat0, lon0, heading0, gs0, alt0, vrate0
    for i in range(duration):
        lat[i], lon[i], trk[i], gs[i], alt[i], vr[i] = la, lo, h, s, a, v
        h = (h + turn_rate[i]) % 360.0
        s = float(np.clip(s + rng.normal(0, 0.3), 140, 520))
        a = a + v / 60.0
        if a <= alt_floor or a >= alt_ceiling:      # level off
            a = float(np.clip(a, alt_floor, alt_ceiling))
            v = 0.0
        la, lo = geo.destination(la, lo, h, s * geo.KT_TO_MS)
    return Track(t, lat, lon, alt, gs, trk, vr)


def random_flight(rng: np.random.Generator, duration: int) -> Track:
    """Draw a cruise, climb or descent flight starting within ~180 km of Paris."""
    phase = rng.choice(["cruise", "climb", "descent"], p=[0.5, 0.25, 0.25])
    lat0, lon0 = geo.destination(geo.RECEIVER_LAT, geo.RECEIVER_LON,
                                 rng.uniform(0, 360), rng.uniform(10_000, 180_000))
    heading = rng.uniform(0, 360)
    if phase == "cruise":
        alt, vr, gs = rng.uniform(28_000, 39_000), 0.0, rng.uniform(420, 490)
    elif phase == "climb":
        alt, vr, gs = rng.uniform(4_000, 15_000), rng.uniform(1_500, 2_800), rng.uniform(260, 380)
    else:
        alt, vr, gs = rng.uniform(15_000, 32_000), -rng.uniform(1_200, 2_500), rng.uniform(260, 400)
    return fly(rng, duration, lat0, lon0, heading, gs, round(alt, -2), vr)


def broadcast(rng: np.random.Generator, icao: str, callsign: str, claimed: Track,
              tx_lat=None, tx_lon=None, tx_alt_ft=None, tx_offset_db: float = 0.0,
              t_start: int = 0, t_end: int | None = None) -> pd.DataFrame:
    """Turn a track into received messages.

    `claimed` is what the message *says*. `tx_*` is where the radio physically
    is; it defaults to the claimed position (a genuine aircraft).
    """
    n = len(claimed.t)
    tx_lat = claimed.lat if tx_lat is None else np.broadcast_to(tx_lat, n)
    tx_lon = claimed.lon if tx_lon is None else np.broadcast_to(tx_lon, n)
    tx_alt = claimed.alt_ft if tx_alt_ft is None else np.broadcast_to(tx_alt_ft, n)

    rows = {
        "t": claimed.t + t_start,
        "icao": icao,
        "callsign": callsign,
        # Reported values carry realistic quantisation and sensor noise.
        "lat": claimed.lat + rng.normal(0, 3e-5, n),
        "lon": claimed.lon + rng.normal(0, 4e-5, n),
        "alt_ft": np.round(claimed.alt_ft / 25.0) * 25.0,
        "gs_kt": np.round(claimed.gs_kt + rng.normal(0, 1.0, n)),
        "track_deg": np.round((claimed.track_deg + rng.normal(0, 0.5, n)) % 360.0, 1),
        "vrate_fpm": np.round(claimed.vrate_fpm / 64.0) * 64.0,
    }
    for rx in geo.RECEIVERS:
        name, _, _, ralt = rx
        dist = geo.slant_range_m(tx_lat, tx_lon, tx_alt, rx)
        horizon = geo.radio_horizon_m(np.maximum(tx_alt, 0.0), ralt)
        rssi = geo.expected_rssi_dbm(dist) + tx_offset_db + rng.normal(0, SHADOWING_DB, n)
        heard = (dist <= horizon) & (rssi > RX_SENSITIVITY_DBM)
        heard &= rng.random(n) > RX_DROPOUT
        rows[f"rssi_{name}"] = np.where(heard, np.round(rssi, 1), np.nan)

    df = pd.DataFrame(rows)
    keep = rng.random(n) > MSG_DROPOUT
    if t_end is not None:
        keep &= df["t"].to_numpy() < t_end
    rssi_cols = [f"rssi_{r[0]}" for r in geo.RECEIVERS]
    keep &= df[rssi_cols].notna().any(axis=1).to_numpy()
    return df[keep].reset_index(drop=True)


def new_icao(rng: np.random.Generator, used: set) -> str:
    while True:
        code = f"{rng.integers(0x380000, 0x3C0000):06X}"   # French address block
        if code not in used:
            used.add(code)
            return code


def new_callsign(rng: np.random.Generator) -> str:
    return f"{rng.choice(AIRLINES)}{rng.integers(100, 9999)}"


def simulate_traffic(n_aircraft: int = 30, duration: int = 600, seed: int = 7):
    """Clean traffic: returns (messages, {icao: (callsign, Track, tx_offset_db)}, used icao set)."""
    rng = np.random.default_rng(seed)
    used: set = set()
    tracks, frames = {}, []
    for _ in range(n_aircraft):
        icao, cs = new_icao(rng, used), new_callsign(rng)
        trk = random_flight(rng, duration)
        offset = float(rng.normal(0, TX_POWER_SPREAD_DB))
        tracks[icao] = (cs, trk, offset)
        frames.append(broadcast(rng, icao, cs, trk, tx_offset_db=offset))
    df = pd.concat(frames, ignore_index=True)
    df["attack"] = "none"
    df["event_id"] = -1
    df["stream"] = "main"
    return df, tracks, used
