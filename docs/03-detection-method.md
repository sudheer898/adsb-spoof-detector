# Detection method

## 1. Features (`adsb_guard/features.py`)

Each feature asks one physical question about a message.

| Feature | How it's computed | Normal traffic (median / 99.9th pct) |
| --- | --- | --- |
| `implied_speed_kt` | Distance to the same aircraft's position ~5 s earlier ÷ time | 400 / 490 kt |
| `velocity_resid_kt` | Vector gap between that implied velocity and the reported velocity | 2.9 / 17 kt |
| `vrate_resid_fpm` | Gap between the altitude change and the reported vertical rate | 8 / 308 fpm |
| `rssi_spread_db` | Residual of each receiver's RSSI against the expected value; remove the common offset (unknown transmitter power), then take the largest remaining deviation | 1.2 / 4.2 dB |
| `offset_shift_db` | Change in the common power offset versus the aircraft's previous 30 messages | 0.6 / 3.5 dB |
| `gap_rate` | Share of the last 20 messages where a receiver *should* have heard it and didn't | 0.10 / 0.40 |
| `beyond_horizon` | A receiver heard a position that is below its radio horizon | never |
| `dup_distance_km` | Distance between two messages with the same ICAO address in the same second | never |
| `*_r10` | Rolling median of a residual over the last 10 messages (for the ML model) | — |

The ~5 s look-back for kinematics averages out position noise. One-second differences would turn
3 m of noise into ±27 kt of fake speed error.

**Why the spread, not the raw RSSI?** Real transponders differ in power by several dB, so a raw
residual can't separate "weak transponder" from "wrong place". Subtracting the common offset
removes the unknown power. What remains is the *geometry*, and a spoofer cannot fake the geometry
from a single radio.

**"Should have heard it"** combines line of sight with the power the transmitter shows at the
receivers that did hear it. A weak but genuine transponder is not expected at distant receivers.
A ghost that is loud at Paris but silent at Reims is caught.

## 2. Rules (`adsb_guard/rules.py`)

Each threshold sits well above the normal 99.9th percentile:

| Rule | Fires when | Penalty |
| --- | --- | --- |
| `IMPOSSIBLE_SPEED` | implied speed > 750 kt | 80 |
| `VELOCITY_MISMATCH` | velocity residual > 40 kt | 45 |
| `VRATE_MISMATCH` | vertical-rate residual > 1,500 fpm | 45 |
| `RSSI_PATTERN` | RSSI spread > 4.5 dB | 35 |
| `POWER_SHIFT` | power offset shift > 5 dB | 30 |
| `MISSING_RECEIVER` | gap rate > 0.6 | 40 |
| `BEYOND_HORIZON` | heard from below the radio horizon | 80 |
| `DUPLICATE_ICAO` | same address > 5 km apart in the same second | 90 |

A message's rule penalty is its worst rule, plus 10 for each additional rule that fires (capped at 100).

## 3. Anomaly model (`adsb_guard/model.py`)

- **Algorithm:** Local Outlier Factor (k = 50, novelty mode), on log-scaled rolling medians of the
  four residuals plus `gap_rate`.
- **Training:** an attack-free simulation of 40 aircraft (seed 1234). The model never sees an attack.
- **Calibration:** the alarm threshold is the 99.9th percentile of scores on a *second* clean
  simulation (seed 4321).
- **One-sided gate:** LOF also flags points that are unusually *clean*, for example a weak
  aircraft heard by one receiver, whose spread is exactly 0. So a message is scored only if at
  least one feature is above its normal 90th percentile.
- **Warm-up:** an aircraft's first 10 messages are not scored, because its history features
  aren't ready yet.

Why rolling medians? A single message's residual is noisy, but a lie that keeps going shifts the
*median*. That is exactly what the rules miss in the subtle drift.

## 4. Fusion and trust (`adsb_guard/trust.py`)

```
ml_penalty   = 40 × ml_score            (only when ml_score ≥ threshold)
penalty      = max(rule, ml) + 0.25 × min(rule, ml)
trust        = min(100, trust + 2 × Δt)  then  trust − 0.25 × penalty   (clamped to 0–100)
alert opens  when trust < 40 for ≥ 3 s;   closes when trust > 60
```

- **Leaky bucket:** one bad message costs at most 25 points, and the aircraft recovers in about
  12 s, so isolated noise never alerts. A lie that keeps going drains trust within seconds.
- **Hysteresis** (open below 40, close above 60) stops alerts flapping on and off.
- Each alert records the reasons seen in the 30 s before it opened, plus any during it, so the
  analyst knows *why*.

## 5. Evaluation (`adsb_guard/pipeline.py`)

- **Event level:** an attack is detected if an alert for its ICAO address overlaps the attack
  window (plus 10 s). *Time to detect* is from attack start to alert open.
- **False alerts:** alerts that don't match any attack.
- **Message level:** precision, recall and F1 of "trust < 40" against the labels, excluding the
  recovery windows.
- **Modes:** `rules` (ML off), `ml` (rules off) and `fused`, all on identical scenarios.
