# Background and threat model

## What ADS-B is

**ADS-B** (Automatic Dependent Surveillance–Broadcast) is how most aircraft tell the world where
they are. About once a second, the transponder broadcasts a message on **1090 MHz** that includes:

- a 24-bit **ICAO address** (the aircraft's unique identity) and its callsign;
- its **position** (from the aircraft's own GNSS), altitude and vertical rate;
- its **ground speed** and track.

Ground stations, other aircraft and hobbyist receivers decode these messages. Air traffic control,
collision-avoidance systems and flight trackers all rely on them.

## Why it can be spoofed

ADS-B was designed for openness, not security:

- **No authentication.** Any transmitter can claim any identity and any position.
- **No encryption.** Anyone can read every message, which makes realistic fakes easy.
- **Cheap hardware.** A ~€30 software-defined radio can transmit on 1090 MHz.

Researchers have repeatedly shown that ghost aircraft can be injected into receivers and
flight-tracking apps. Transmitting on aviation frequencies is illegal and dangerous. This project
is purely a **simulation**: nothing is transmitted.

## Threat model

| Attacker capability | Covered by |
| --- | --- |
| Inject a fake aircraft from a fixed radio on the ground | `ghost_ground` |
| Inject a fake aircraft from an elevated radio (drone), tuning its power to look plausible | `ghost_drone` |
| Take over a real aircraft's identity and broadcast it somewhere else | `teleport` |
| Slowly pull a real aircraft's reported position off its true path | `drift`, `subtle_drift` |
| Falsify a real aircraft's altitude | `altitude` |
| Clone an identity so that two aircraft share it | `duplicate_icao` |

**Out of scope:** jamming (denial of service), attacks on the aircraft's own GNSS receiver, and an
attacker with several coordinated radios, which is discussed under limitations.

## Defender's position

The defender runs **three ground receivers** (Paris, Reims and Orléans) and sees only what they decode:
each message's content, plus the **received signal strength (RSSI)** at each receiver. Real
deployments often have more data, such as time of arrival for multilateration. That extension is
listed in [04-results.md](04-results.md#limitations-and-next-steps).
