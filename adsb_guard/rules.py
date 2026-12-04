"""Physics and radio rules.

Each rule returns a boolean per message plus a penalty (0-100) that lowers the
aircraft's trust score. Hard physical impossibilities carry the biggest penalties.
Thresholds are set well above what normal traffic produces in the simulation
(see docs/03-detection-method.md for the numbers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# code, description, feature, threshold, penalty
RULES = [
    ("IMPOSSIBLE_SPEED", "Implied speed above 750 kt", "implied_speed_kt", 750.0, 80),
    ("VELOCITY_MISMATCH", "Position change disagrees with reported velocity by > 40 kt",
     "velocity_resid_kt", 40.0, 45),
    ("VRATE_MISMATCH", "Altitude change disagrees with reported vertical rate by > 1500 fpm",
     "vrate_resid_fpm", 1_500.0, 45),
    ("RSSI_PATTERN", "Signal strength pattern across receivers off by > 4.5 dB",
     "rssi_spread_db", 4.5, 35),
    ("POWER_SHIFT", "Transmit power changed by > 5 dB versus this aircraft's history",
     "offset_shift_db", 5.0, 30),
    ("MISSING_RECEIVER", "Receivers in range keep missing this aircraft (> 60% of last 20)",
     "gap_rate", 0.6, 40),
    ("BEYOND_HORIZON", "Heard from a position below the receiver's radio horizon",
     "beyond_horizon", 0.5, 80),
    ("DUPLICATE_ICAO", "Same ICAO address seen in two places > 5 km apart",
     "dup_distance_km", 5.0, 90),
]
RULE_CODES = [r[0] for r in RULES]


def apply_rules(f: pd.DataFrame) -> pd.DataFrame:
    """Add one boolean column per rule, plus `rule_penalty` and `rule_hits` (codes)."""
    out = pd.DataFrame(index=f.index)
    penalty = np.zeros(len(f))
    for code, _, feat, thr, pen in RULES:
        hit = (f[feat] > thr).to_numpy()
        out[code] = hit
        penalty = np.maximum(penalty, np.where(hit, pen, 0))   # worst rule wins
    n_hits = out[RULE_CODES].sum(axis=1).to_numpy()
    penalty = np.minimum(100, penalty + 10 * np.maximum(n_hits - 1, 0))  # extra rules stack a little
    out["rule_penalty"] = penalty
    codes = np.array(RULE_CODES)
    out["rule_hits"] = [",".join(codes[row]) for row in out[RULE_CODES].to_numpy()]
    return out
