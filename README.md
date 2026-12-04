# ADS-B Guard

Detecting ADS-B spoofing with physics rules, multi-receiver radio checks and an unsupervised
anomaly model, fused into a per-aircraft trust score.

```bash
pip install -r requirements.txt
python -m adsb_guard benchmark
python -m adsb_guard run
python -m pytest
```
