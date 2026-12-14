# Motor Health Platform

Turns unplanned motor breakdowns into planned maintenance. One manager app, one model per motor.

- **Layer 1, hard limits** (amps, temperature, stall): instant, no AI.
- **Layer 2, anomaly detection** (Isolation Forest, trained on normal data only): the early warning.
- **Layer 3, fault naming** (Random Forest): names known faults after an alarm.

Honest claim: early warning for slow faults, instant protection against sudden electrical dangers. Not every fault.

## Layout
`app.py` Streamlit app | `src/features.py` shared features | `src/ingest.py` ZIP/CSV/JSON reader and sampling-rate detection |
`src/quality_gate.py` green/yellow/red (prototype and production profiles) | `src/train_mafaulda.py` reference model | `src/train_uploaded.py` per-motor model and 11-step report |
`src/bundle.py` Jetson bundle | `src/inference.py` decision loop with `--shadow`, `--relay` and `--live` (also inside every bundle) | `models/` trained models and registry | `data/` feature cache

## Measured results (MaFaulDa portion, 113 recordings, held-out files)
| | Primary split | Mean over 5 splits |
|---|---|---|
| Stage 1 AUC | 0.851 | 0.925 +/- 0.043 |
| False alarms, unseen normal | 18.1% | 8.6% +/- 9.0% |
| Stage 2 accuracy (speed-balanced split) | 81.3% | random-file split 74.3% +/- 5.7% |

Faults flagged (windows): imbalance 87%, underhang 86%, overhang 81%, vertical misalignment 48%, horizontal misalignment 23%.
The earlier reference run reported AUC 0.877 / 0% false alarms / Stage 2 35%; those depended on one file split. See the Reference model page.

## Known limitations
- The reference model is green under the prototype profile and yellow under the production profile (125 s of normal data against 300 s wanted, wide speed range, 18% false alarms on the primary split). It is a demonstration and is never armed to a relay.
- Raw MaFaulDa files were not reachable from the build environment; the model trains from `data/mafaulda_features.csv`. Seven of its 47 columns (aux_0..aux_6) have no recoverable definition, so the reference bundle plays cached windows and does not accept raw files.
- Misalignment is poorly detected. Fault naming only knows the faults it was trained on.
- Hard-limit defaults derived from data (1.5x highest normal amps) are placeholders: set them from the motor nameplate.
- Not tested on a real Jetson Orin Nano, a real ESP32, real sensors or a real relay. Live mode was tested with a replayed stream and a simulated ESP32 over a serial loopback; the ESP32 sketch is an untested template. Test in shadow mode on the board before demo day. ONNX export is not included; `.joblib` needs a matching scikit-learn.
- Google Fonts (Barlow) load from the internet; offline the app falls back to Arial.
- `tests/make_test_upload.py` makes generated fixtures for plumbing tests only. Their scores say nothing about real motors.

## Profiles
| | Prototype (default) | Production |
|---|---|---|
| Normal data to pass | 20 s, 3 recordings | 300 s, 5 recordings |
| AUC | pass 0.70, fail below 0.55 | pass 0.85, fail below 0.70 |
| False alarms | pass below 20%, fail above 40% | pass below 10%, fail above 20% |
| Rate, dead sensors, spread | information | review items |
| Relay can be armed | unless red | only green |

A bundle is exported unless the gate is red. The relay is armed only when you tick it at export.
