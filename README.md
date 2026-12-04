# ADS-B Guard: Spoofing Detection with Physics, Radio and ML

[![CI](https://github.com/sudheer898/adsb-spoof-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/sudheer898/adsb-spoof-detector/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-live-34d399)](https://sudheer898.github.io/adsb-spoof-detector/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

**ADS-B** is the radio broadcast in which aircraft announce their identity, position and speed
about once a second. Air traffic control, collision avoidance and flight-tracking apps all
rely on it, yet it has **no authentication**. Anyone with a ~€30 software-defined radio can
inject fake aircraft or falsify real ones.

ADS-B Guard gives every aircraft a live **trust score (0–100)**. For each message it asks:
*could a real aircraft, at the position it claims, have produced this?* The answer combines:

- **physics rules:** impossible speeds, and movement that contradicts the reported velocity or climb rate;
- **multi-receiver radio checks:** a spoofer's radio is in one place, so the signal-strength
  *pattern* across three receivers gives it away;
- **an unsupervised anomaly model** (Local Outlier Factor), which catches small but *persistent*
  lies that never cross a rule threshold.

### ▶ [Open the live dashboard](https://sudheer898.github.io/adsb-spoof-detector/)

> All traffic and attacks are **simulated**. No real radio signals are transmitted or recorded.

---

## Results

Evaluated on **10 unseen test scenarios** (30 aircraft, 10 minutes and 9 attacks each). The model
never sees an attack during training, and all settings were tuned on separate validation scenarios.

| | Rules only | ML only | **Fused** |
| --- | --- | --- | --- |
| Attacks detected | 97.8% | 86.7% | **98.9%** |
| Median time to detect | 13.5 s | 19.0 s | **12.5 s** |
| False alerts per 10-min scenario | **0.0** | 0.4 | 0.3 |
| Message-level F1 | 0.864 | 0.887 | **0.931** |

**Headline finding:** a *subtle drift* (≈29 kt off the true path) stays under every rule threshold.
The rules only notice it when the position snaps back at the end, a median of **155 s** after
it starts. The anomaly model watches each aircraft's persistent behaviour and flags it in **19.5 s**.

| Attack | Detected (fused) | Median time to detect: rules → fused |
| --- | --- | --- |
| Ghost aircraft, rooftop radio | 100% | 20 s → 19 s |
| Ghost aircraft, drone radio (power tuned) | 90% | 14 s → 14 s |
| Teleport (identity hijack, 35 km jump) | 100% | 5 s → 5 s |
| Position drift (≈58 kt) | 100% | 14 s → 13 s |
| **Subtle drift (≈29 kt)** | 100% | **155 s → 19.5 s** |
| Altitude spoof | 100% | 12 s → 11 s |
| Duplicate identity (ICAO clone) | 100% | 4 s → 4 s |

Full analysis, model comparison and limitations: [`docs/04-results.md`](docs/04-results.md).

## How it works

```mermaid
flowchart LR
    SIM["Traffic simulator<br/>30 aircraft · 3 receivers"] --> ATK["Attack injection<br/>7 techniques"]
    ATK --> FEAT["Feature extraction<br/>kinematics · radio · identity"]
    FEAT --> RULES["8 physics / radio rules"]
    FEAT --> ML["Local Outlier Factor<br/>trained on clean traffic"]
    RULES --> TRUST["Trust score 0–100<br/>per aircraft"]
    ML --> TRUST
    TRUST --> ALERT["Alerts + reasons"]
    ALERT --> DASH["Web dashboard"]
```

| Check | Question it answers |
| --- | --- |
| `IMPOSSIBLE_SPEED` | Did the aircraft just move faster than 750 kt? |
| `VELOCITY_MISMATCH` | Does its movement match the speed and heading it reports? |
| `VRATE_MISMATCH` | Does its altitude change match the climb rate it reports? |
| `RSSI_PATTERN` | Does the signal strength at 3 receivers fit the claimed position? |
| `POWER_SHIFT` | Did its transmitter power suddenly change? |
| `MISSING_RECEIVER` | Do receivers that should hear it keep missing it? |
| `BEYOND_HORIZON` | Was it heard from below a receiver's radio horizon? |
| `DUPLICATE_ICAO` | Is the same identity broadcasting from two places? |
| `ML_ANOMALY` | Is its recent behaviour unlike anything in normal traffic? |

**Trust score:** each message drains `0.25 × penalty` points, and trust recovers at +2 points per
second. An alert opens when trust stays below 40 for 3 s and closes above 60. One noisy message
never raises an alert, but a lie that keeps going always does.

Details: [`docs/03-detection-method.md`](docs/03-detection-method.md).

## Dashboard

The [live dashboard](https://sudheer898.github.io/adsb-spoof-detector/) replays the demo scenario:

- **Live:** a map with aircraft coloured by trust and 60-second trails, a fleet list sorted lowest
  trust first, an alert feed, and a detail panel with a trust history and plain-English reasons.
  Turn on **Show ground truth** to see which aircraft were really attacked.
- **Results:** benchmark KPIs, rules vs ML vs fused, and per-attack breakdowns.
- **Method:** how and why it works, plus its limitations.

## Quick start

```bash
git clone https://github.com/sudheer898/adsb-spoof-detector
cd adsb-spoof-detector
pip install -r requirements.txt

python -m adsb_guard benchmark   # 10 test scenarios × 3 detector modes → results/benchmark.json
python -m adsb_guard run         # demo scenario → results/ + web/data/scenario.json
python -m pytest                 # 10 tests

python -m http.server -d web 8000   # open http://localhost:8000
```

## Repository layout

```
adsb_guard/
  geo.py        geodesy, free-space path loss, radio horizon
  simulate.py   realistic traffic + 3-receiver reception model
  attacks.py    7 spoofing attacks with ground-truth labels
  features.py   kinematic, radio and identity features
  rules.py      8 physics/radio rules with penalties
  model.py      Local Outlier Factor anomaly model
  trust.py      leaky-bucket trust score + alert episodes
  pipeline.py   end-to-end run + evaluation
  cli.py        `run` and `benchmark` commands, dashboard export
web/            static dashboard (Leaflet), deployed to GitHub Pages
tests/          pytest suite
results/        metrics.json, benchmark.json, alerts.csv
docs/           background, simulation, method, results
```

## Documentation

1. [Background and threat model](docs/01-background.md)
2. [Simulation and attacks](docs/02-simulation-and-attacks.md)
3. [Detection method](docs/03-detection-method.md)
4. [Results and limitations](docs/04-results.md)

## Skills demonstrated

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Anomaly detection (LOF)` · `Feature engineering` ·
`Model evaluation & validation` · `Detection engineering` · `Radio / physical-layer security` ·
`Geospatial computing` · `JavaScript` · `Leaflet` · `pytest` · `GitHub Actions`

---

**Author:** Jogi Sudheer Reddy, MSc Data Science & Cybersecurity, ESAIP School of Engineering ·
[GitHub @sudheer898](https://github.com/sudheer898)

Released under the [MIT License](LICENSE).
