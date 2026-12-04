"""Geodesy and radio helpers.

Small, dependency-free functions used by the simulator and the detectors.
Distances are in metres, angles in degrees, speeds in knots unless stated.
"""
from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
KT_TO_MS = 0.514444
FT_TO_M = 0.3048

# Ground receivers used throughout the demo (name, lat, lon, antenna altitude m).
# Three sites around Paris so that the signal strength of one message can be
# compared across receivers (a single spoofer cannot match all three).
RECEIVERS = [
    ("PAR", 48.85, 2.35, 60.0),
    ("RMS", 49.25, 4.03, 90.0),
    ("ORL", 47.90, 1.90, 110.0),
]
RECEIVER_LAT, RECEIVER_LON, RECEIVER_ALT_M = RECEIVERS[0][1:]

# 1090 MHz free-space path loss model for the expected received signal strength.
TX_POWER_DBM = 54.0        # typical ADS-B transponder output (~250 W)
FREQ_MHZ = 1090.0
SYSTEM_GAINS_DB = -10.0    # cables, antenna pattern, etc.


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. Works on scalars or numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing from point 1 to point 2, in degrees [0, 360)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def destination(lat, lon, bearing, distance_m):
    """Point reached by travelling `distance_m` from (lat, lon) on `bearing`."""
    lat1 = np.radians(lat)
    lon1 = np.radians(lon)
    brg = np.radians(bearing)
    d = distance_m / EARTH_RADIUS_M
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(brg))
    lon2 = lon1 + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(lat1),
                             np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 540.0) % 360.0 - 180.0


def angle_diff(a, b):
    """Smallest absolute difference between two headings, in degrees [0, 180]."""
    d = np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)
    return d


def slant_range_m(lat, lon, alt_ft, receiver=RECEIVERS[0]):
    """3-D distance from a receiver to an aircraft (or a ground transmitter)."""
    _, rlat, rlon, ralt = receiver
    ground = haversine_m(rlat, rlon, lat, lon)
    dz = np.asarray(alt_ft) * FT_TO_M - ralt
    return np.sqrt(ground ** 2 + dz ** 2)


def expected_rssi_dbm(distance_m):
    """Free-space path-loss prediction of the received power for a given range."""
    d_km = np.maximum(np.asarray(distance_m, dtype=float) / 1000.0, 0.01)
    fspl = 20 * np.log10(d_km) + 20 * np.log10(FREQ_MHZ) + 32.44
    return TX_POWER_DBM + SYSTEM_GAINS_DB - fspl


def radio_horizon_m(alt_ft, receiver_alt_m=RECEIVER_ALT_M):
    """Line-of-sight radio horizon between a receiver and an aircraft (4/3 earth)."""
    r = EARTH_RADIUS_M * 4.0 / 3.0
    h_ac = np.maximum(np.asarray(alt_ft) * FT_TO_M, 0.0)
    return np.sqrt(2 * r * h_ac) + np.sqrt(2 * r * receiver_alt_m)
