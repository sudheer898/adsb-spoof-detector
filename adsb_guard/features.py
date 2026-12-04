"""Per-message features.

Each feature asks one physical question about a message: *could a real
aircraft, at the position it claims, have produced this?*

Kinematics (does the track obey physics?)
    implied_speed_kt     speed needed to cover the distance since ~5 s ago
    velocity_resid_kt    gap between that implied velocity and the reported velocity
    vrate_resid_fpm      gap between the altitude change and the reported vertical rate
Radio (does the signal fit the claimed position?)
    rssi_spread_db       how inconsistent the signal strength is across the 3 receivers
                         after removing a common power offset. One transmitter can only
                         fake the right strength at one place.
    offset_shift_db      change of the common power offset compared with this
                         aircraft's own recent history
    coverage_gap         receivers that should have heard the message but did not
    gap_rate             share of the aircraft's last 20 messages with a coverage gap
    *_r10                rolling median of a residual over the last 10 messages
    beyond_horizon       a receiver heard a position that is below its radio horizon
Identity
    dup_distance_km      distance between two messages with the same ICAO address
                         in the same second
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import geo
from .simulate import RX_SENSITIVITY_DBM

LOOKBACK_S = 5
FEATURES = ["implied_speed_kt", "velocity_resid_kt", "vrate_resid_fpm", "rssi_spread_db",
            "offset_shift_db", "coverage_gap", "gap_rate", "beyond_horizon", "dup_distance_km"]
ROLLED = ["velocity_resid_kt", "vrate_resid_fpm", "rssi_spread_db", "offset_shift_db"]
# The model sees each residual twice: now, and as a rolling median over the
# aircraft's last 10 messages, which exposes small but *persistent* lies.
ML_FEATURES = [f"{c}_r10" for c in ROLLED] + ["gap_rate"]
RX_NAMES = [r[0] for r in geo.RECEIVERS]


def _kinematics(df: pd.DataFrame) -> pd.DataFrame:
    cur = df.reset_index().rename(columns={"index": "_row"}).sort_values("t")
    cur["t_ref"] = cur["t"] - LOOKBACK_S
    prev = cur[["icao", "t", "lat", "lon", "alt_ft", "gs_kt", "track_deg", "vrate_fpm"]]
    prev = prev.rename(columns=lambda c: c if c == "icao" else f"p_{c}").sort_values("p_t")
    m = pd.merge_asof(cur, prev, left_on="t_ref", right_on="p_t", by="icao",
                      direction="backward", allow_exact_matches=True)
    dt = (m["t"] - m["p_t"]).to_numpy(dtype=float)
    ok = np.isfinite(dt) & (dt > 0) & (dt <= 30)
    dt = np.where(ok, dt, np.nan)

    dist = geo.haversine_m(m["p_lat"], m["p_lon"], m["lat"], m["lon"])
    brg = np.radians(geo.bearing_deg(m["p_lat"], m["p_lon"], m["lat"], m["lon"]))
    v = dist / dt / geo.KT_TO_MS                                   # knots
    ve_i, vn_i = v * np.sin(brg), v * np.cos(brg)

    def vec(gs, trk):
        r = np.radians(trk)
        return gs * np.sin(r), gs * np.cos(r)

    ve1, vn1 = vec(m["gs_kt"], m["track_deg"])
    ve0, vn0 = vec(m["p_gs_kt"], m["p_track_deg"])
    ve_r, vn_r = (ve0 + ve1) / 2, (vn0 + vn1) / 2

    out = pd.DataFrame(index=m["_row"].to_numpy())
    out["implied_speed_kt"] = np.nan_to_num(v)
    out["velocity_resid_kt"] = np.nan_to_num(np.hypot(ve_i - ve_r, vn_i - vn_r))
    climb = (m["alt_ft"] - m["p_alt_ft"]) / dt * 60.0
    out["vrate_resid_fpm"] = np.nan_to_num(np.abs(climb - (m["p_vrate_fpm"] + m["vrate_fpm"]) / 2))
    return out.sort_index()


def _radio(df: pd.DataFrame) -> pd.DataFrame:
    resid, exps, in_los, horizon_hit = [], [], [], []
    for rx in geo.RECEIVERS:
        name, _, _, ralt = rx
        dist = geo.slant_range_m(df["lat"], df["lon"], df["alt_ft"], rx)
        exp = geo.expected_rssi_dbm(dist)
        horizon = geo.radio_horizon_m(df["alt_ft"], ralt)
        heard = df[f"rssi_{name}"].notna()
        resid.append(df[f"rssi_{name}"] - exp)
        exps.append(exp.to_numpy() if hasattr(exp, "to_numpy") else exp)
        in_los.append((dist < 0.9 * horizon).to_numpy())
        horizon_hit.append(heard & (dist > 1.1 * horizon))
    r = pd.concat(resid, axis=1)
    common = r.mean(axis=1)                         # this transmitter's power offset
    spread = r.sub(common, axis=0).abs().max(axis=1).where(r.notna().sum(axis=1) >= 2, 0.0)
    heard = pd.concat([df[f"rssi_{n}"].notna() for n in RX_NAMES], axis=1).to_numpy()
    # A receiver "should" hear the message if it is in line of sight and, given the
    # power this transmitter shows at the receivers that did hear it, the signal
    # would arrive comfortably above the sensitivity limit.
    predicted = np.column_stack(exps) + common.fillna(0.0).to_numpy()[:, None]
    should = np.column_stack(in_los) & (predicted > RX_SENSITIVITY_DBM + 5)

    out = pd.DataFrame(index=df.index)
    out["rssi_offset_db"] = common
    out["rssi_spread_db"] = spread.fillna(0.0)
    out["coverage_gap"] = (should & ~heard).sum(axis=1)
    out["beyond_horizon"] = np.column_stack(horizon_hit).any(axis=1).astype(int)
    return out


def _offset_shift(df: pd.DataFrame, offset: pd.Series) -> pd.Series:
    """Change in the common power offset versus the aircraft's previous 30 messages."""
    tmp = pd.DataFrame({"icao": df["icao"], "t": df["t"], "o": offset}).sort_values("t")
    base = tmp.groupby("icao")["o"].transform(
        lambda s: s.shift(1).rolling(30, min_periods=10).median())
    return (tmp["o"] - base).abs().fillna(0.0).reindex(df.index)


def _gap_rate(df: pd.DataFrame) -> pd.Series:
    """Share of this aircraft's last 20 messages with a coverage gap.

    A single missed message is normal (radio dropouts). A transmitter that is
    *always* missing from a receiver that should hear it is not in the sky where
    it claims to be.
    """
    tmp = pd.DataFrame({"icao": df["icao"], "t": df["t"],
                        "g": (df["coverage_gap"] > 0).astype(float)}).sort_values("t")
    rate = tmp.groupby("icao")["g"].transform(lambda s: s.rolling(20, min_periods=8).mean())
    return rate.fillna(0.0).reindex(df.index)


def _duplicates(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=df.index)
    g = df.groupby(["icao", "t"])
    sizes = g["lat"].transform("size")
    multi = df[sizes > 1]
    for _, grp in multi.groupby(["icao", "t"]):
        la, lo = grp["lat"].to_numpy(), grp["lon"].to_numpy()
        d = geo.haversine_m(la[:, None], lo[:, None], la[None, :], lo[None, :]).max() / 1000
        out.loc[grp.index] = d
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return `df` with every feature column added (index preserved)."""
    df = df.copy()
    kin = _kinematics(df)
    rad = _radio(df)
    df = df.join(kin).join(rad)
    df["offset_shift_db"] = _offset_shift(df, df["rssi_offset_db"])
    df["n_seen"] = df.sort_values("t").groupby("icao").cumcount().reindex(df.index)
    df["gap_rate"] = _gap_rate(df)
    order = df.sort_values("t").index
    for c in ROLLED:
        df[f"{c}_r10"] = (df.loc[order].groupby("icao")[c]
                          .transform(lambda s: s.rolling(10, min_periods=3).median())
                          .reindex(df.index).fillna(0.0))
    df["dup_distance_km"] = _duplicates(df)
    return df
