# Results and limitations

Reproduce with `python -m adsb_guard benchmark` (writes `results/benchmark.json`).

## Test set

There are **10 unseen scenarios** (traffic seeds 100–109, attack seeds 200–209). Each has 30 genuine
aircraft over 10 minutes (~16,800 messages) and 9 attack events, for 90 events in total.

## Overall

| Metric | Rules only | ML only | Fused |
| --- | --- | --- | --- |
| Attacks detected (event recall) | 97.8% | 86.7% | **98.9%** |
| Median time to detect | 13.5 s | 19.0 s | **12.5 s** |
| False alerts per scenario | **0.0** | 0.4 | 0.3 |
| Message precision | **1.000** | 0.977 | 0.979 |
| Message recall | 0.764 | 0.813 | **0.889** |
| Message F1 | 0.864 | 0.887 | **0.931** |

## By attack (detection rate · median time to detect)

| Attack | Rules only | ML only | Fused |
| --- | --- | --- | --- |
| Ghost, rooftop radio | 100% · 20 s | 100% · 23 s | 100% · 19 s |
| Ghost, drone radio | 90% · 14 s | 90% · 22 s | 90% · 14 s |
| Teleport | 95% · 5 s | 45% · 15 s | 100% · 5 s |
| Drift (≈58 kt) | 100% · 14 s | 100% · 18 s | 100% · 13 s |
| Subtle drift (≈29 kt) | 100% · **155 s** | 100% · 19.5 s | 100% · **19.5 s** |
| Altitude spoof | 100% · 12 s | 100% · 15.5 s | 100% · 11 s |
| Duplicate identity | 100% · 4 s | 100% · 10.5 s | 100% · 4 s |

## What the numbers say

1. **The physics and radio rules do most of the work.** They detect 97.8% of attacks with zero
   false alerts. Sudden lies, such as a teleport or a duplicate identity, are caught in about 5 s.
2. **The ML model earns its place on slow, steady lies.** The subtle drift never crosses a rule
   threshold. The rules only "detect" it when the position snaps back at the end of the attack
   (≈155 s). The LOF model sees the shifted rolling median and alerts in ≈20 s, which is **8× faster**.
3. **The ML model is weak on short, sharp events.** A 50-second teleport barely moves a 10-message
   rolling median, so ML-only catches only 45% of teleports. Fusion keeps the best of both.
4. **The cost of fusion** is about 0.3 false alerts per 10-minute, 30-aircraft scenario, against 0
   for rules only. In operations that is a tunable trade-off: raising the ML threshold lowers false
   alerts but slows the subtle-drift detection.

## Model selection (validation scenario, seeds 300/400)

Each model was trained on clean traffic, and its threshold was set at the 99.9th percentile of clean
scores. The table shows the share of attack messages each model flags:

| Model | Altitude | Drift | Subtle drift | Duplicate | Ghost drone | Ghost ground | Teleport | Normal flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | 0.00 | 0.06 | 0.00 | 0.47 | 0.00 | 0.83 | 0.08 | 0.13% |
| Robust covariance (MCD) | 0.00 | 0.94 | 0.94 | 0.96 | 0.47 | 1.00 | 0.13 | 0.23% |
| **Local Outlier Factor** | **0.96** | **0.94** | **0.94** | **0.96** | **0.86** | **1.00** | **0.62** | 0.83% |

Isolation Forest splits on one feature at a time, and with these heavy-tailed features its scores
saturate, so extreme but one-dimensional anomalies (such as a vertical-rate lie) don't stand out.
MCD assumes one elliptical cloud, but normal traffic has several modes (cruise, climb, descent).
LOF compares *local* density, which suits that multi-modal shape. Its higher raw flag rate is absorbed
by the one-sided gate and the trust score: only 0.3 false *alerts* per scenario.

## Demo scenario (seed 7/11)

On the scenario shown in the dashboard, all **9/9** attacks are detected, with **0 false alerts**
and a median time to detect of 11 s. Message-level precision is 0.997, recall 0.915 and F1 0.954.

## Limitations and next steps

- **Simulated data.** The next step is to replay real recorded traffic (for example, OpenSky
  Network state vectors with per-receiver RSSI) to measure false alerts on real traffic. Detection
  can't be measured on real data without labelled attacks.
- **Simple radio model.** Free-space loss with Gaussian fading. Terrain, antenna patterns and
  multipath would widen normal RSSI spreads, and the thresholds would need recalibrating per site.
- **Three receivers.** One drone ghost in 10 was missed because its geometry happened to fit. Adding
  **time-difference-of-arrival (multilateration)** would localise the real transmitter directly.
- **A stronger attacker** with several synchronised radios could shape the RSSI pattern. Combining
  checks across modalities (TDOA, Doppler, cross-checks with primary radar) is the long-term defence.
- **Fixed thresholds.** Thresholds and ML weights could be learned per region and per time of day.
