# Simulation and attacks

## Why simulate?

Labelled spoofing attacks against real traffic don't exist in public data, and creating them by
transmitting is illegal. A careful simulation gives **exact ground truth**: we know which message
is fake and when each attack starts, so detection can be measured properly.

## Traffic (`adsb_guard/simulate.py`)

| Aspect | Model |
| --- | --- |
| Region | Within ~180 km of Paris |
| Aircraft | 30 per scenario: 50% cruise (FL280–390, 420–490 kt), 25% climb, 25% descent |
| Motion | 1 Hz integration on a sphere, with 0–2 coordinated turns (1.5–3°/s) per flight |
| Reported values | Position noise ≈3 m, altitude in 25 ft steps, vertical rate in 64 fpm steps, speed ±1 kt, track ±0.5° |
| Receivers | Paris (PAR), Reims (RMS) and Orléans (ORL) |
| Signal strength | Free-space path loss at 1090 MHz, plus each transponder's power offset (σ = 3 dB), plus fading (σ = 1.5 dB) |
| Reception | Line of sight (4/3-earth radio horizon), −100 dBm sensitivity, 8% of messages lost, 5% per-receiver misses |

The key modelling decision is to keep two positions apart. The message *claims* a position, but the
**signal strength is computed from where the radio physically is**. For a genuine aircraft these
are the same. For a spoofer they are not, and that difference is what the radio checks exploit.

## Attacks (`adsb_guard/attacks.py`)

| Attack | Mechanics | Physical radio location |
| --- | --- | --- |
| `ghost_ground` | A new identity flies a realistic path | Rooftop near Paris (150 ft), random power |
| `ghost_drone` | A new identity flies a realistic path | Drone at 3,000 ft, power tuned so receivers see a plausible average strength |
| `teleport` | A real aircraft's position is shifted 35 km for 50–60 s | The real aircraft |
| `drift` | The reported position slides sideways at 30 m/s (≈58 kt) for 120 s | The real aircraft |
| `subtle_drift` | The same at 15 m/s (≈29 kt), below every rule threshold | The real aircraft |
| `altitude` | Reports a 3,500 fpm descent while claiming level flight | The real aircraft |
| `duplicate_icao` | A second copy of a real identity flies 60 km away | Drone radio |

The default demo scenario runs **9 events** over 10 minutes, including two `ghost_ground` and two
`teleport`. Victims are chosen at random and are never attacked twice.

## Labels

- Every message produced by, or altered by, an attack carries `attack` and `event_id`.
- For `duplicate_icao`, the genuine aircraft's messages during the attack are labelled too: while
  two transmitters share one identity, that identity cannot be trusted.
- After an attack on a real aircraft, its next **30 s** are excluded from message-level scoring.
  This is the "recovery window": the snap back to the true position is a consequence of the
  attack, not a false alarm.

## Reproducibility

Everything is seeded. The demo is traffic seed 7 with attack seed 11. The test benchmark uses seeds
100–109 / 200–209, model validation uses 300–305 / 400–405, and the model's training and
calibration data use 1234 and 4321.
