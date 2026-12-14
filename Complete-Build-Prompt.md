# Complete Build Prompt — Predictive Maintenance Motor Health Platform

Copy everything inside the code block below and give it to the AI/developer
building the project. It contains all decisions, technical details, safety
rules, and acceptance criteria discussed.

```text
Build a complete, professional predictive-maintenance project for factory
motors. Deliver working code, trained models, a Streamlit web app for the
factory manager, and a Jetson Orin Nano deployment bundle exporter.
Explain technical terms simply inline while explaining, because the project
owner is a beginner in ML. Do not skip steps. Do not invent results.

======================================================================
1. BUSINESS GOAL
======================================================================
Turn unplanned motor breakdowns into planned maintenance.
- A factory manager opens one web app and sees every motor: health,
  status, alert history, operating mode (shadow / warning / relay).
- The system warns early for slow-developing faults (imbalance,
  misalignment, bearing wear, friction) so repair can be planned.
- Sudden dangers (overcurrent, overtemperature, stalled motor) are
  handled by instant hard safety limits, separate from AI.
- Honest claim only: warn early for slow faults, protect instantly
  against sudden electrical dangers. Never claim to predict every fault.

======================================================================
2. CORE IDEA — REFERENCE / PRETRAINED MODEL + PER-MOTOR MODEL
======================================================================
Train the MAIN reference model on the MaFaulDa dataset (real motor rig
data). This is the pretrained parent model and the proof that the method
works on real data.

Then the factory manager can upload ANY motor dataset as a ZIP folder
containing JSON or CSV files. The app trains/calibrates a per-motor
child model from the uploaded data, using the MaFaulDa reference
pipeline (same feature definitions, same training/calibration/validation
method, same quality gate), creates a health page for that motor, and
exports a ready bundle file to upload to the Jetson Orin Nano.

Important transfer rule (domain shift):
- What transfers from MaFaulDa: pipeline code, feature definitions,
  training method, threshold-calibration method, quality-gate rules,
  Stage 2 fault-classification proof.
- What does NOT transfer: raw weights, scaler values, absolute RMS,
  threshold numbers, sampling rate. Every motor gets its own scaler,
  threshold, and calibrated model child. One project, many motors:
  shared codebase/dashboard, per-motor model. 10 motors = 10
  deployments of 1 project, not 10 projects.

======================================================================
3. DATASETS
======================================================================
3.1 MaFaulDa — main reference dataset (real data)
Official page: https://www02.smt.ufrj.br/~offshore/mfs/page_01.html
- SpectraQuest Machinery Fault Simulator, 1/4 CV DC motor, 700-3600 rpm.
- 1,951 sequences: normal 49, imbalance 333, horizontal misalignment
  197, vertical misalignment 301, underhang bearing 558, overhang
  bearing 513.
- Each sequence: 50 kHz sampling, 5 seconds, 250,000 samples.
  Sampling rate means readings per second; 50,000 x 5 = 250,000 rows.
- Each CSV: 8 columns, no header: tachometer, underhang accelerometer
  x/y/z (columns 2-4), overhang accelerometer x/y/z (columns 5-7),
  microphone (column 8).
- Download only a portion, not the full 13 GB. The server supports
  range requests, so individual CSV files can be extracted from inside
  each package zip (e.g. with the remotezip library). Reference portion
  already used: normal 25, imbalance 24, horizontal 16, vertical 16,
  underhang 16, overhang 16 = 113 files, evenly spread across speeds
  and subtypes. Provide a download script that recreates the exact
  portion and a manifest listing downloaded files.
- Raw portion is about 1.9 GB uncompressed; do not bundle raw CSVs in
  the project zip. Bundle extracted features CSV instead.

3.2 Any uploaded motor dataset (manager uploads ZIP of JSON or CSV)
Handle ANY dataset the manager sends, without prior knowledge of it.
The app must inspect it, extract features, train, test, and report
exactly what happened in the background (see section 7 report spec).
Accept all of these inside one ZIP:
- CSV files, with or without header. Detect columns among:
  shock,x,y,z,mic,hall,amps,rpm,temperature,tachometer, vibration axes,
  optional label column. If no header, infer column roles from count
  and value ranges, and state the inference in the background report.
- JSON files in common shapes: Edge Impulse style
  (payload.sensors + payload.values, interval_ms), or plain arrays /
  objects of sensor readings. Label from folder name, file name, or
  info.labels if present.
- Folder structure may be flat, or one subfolder per label
  (normal/, imbalance/, ...). Infer label from subfolder/file name;
  default label normal if unknown, and state that in the report.
- Sampling rate: the manager must NEVER be asked to determine it.
  The app detects it automatically, in this order:
  1. JSON metadata: interval_ms, frequency, sample_rate fields.
  2. Timestamp/time column in CSV/JSON: sampling rate =
     1 / median time difference between consecutive rows.
  3. Known dataset signature: file shape/columns matching a known
     public dataset use its documented rate, stated in the report.
  4. If still unknown: mark sampling rate UNKNOWN in the report,
     use sample-count windows (e.g. 50/500/5000 samples per window
     chosen from file length), skip FFT features, cap quality gate
     at YELLOW, and explain that frequency-based claims need the
     recording device settings. An optional advanced override field
     may exist for engineers, hidden by default, never required.
  Report detected rate and detection method for every upload.
- Whatever the sensors are: map them to canonical roles (vibration
  axes, current, speed, temperature, sound, other), drop dead or
  near-constant channels with a warning, and build features only from
  channels that actually carry signal.
- Do not assume any specific motor, fault list, sampling rate, or
  data quality. Measure everything from the uploaded files and report
  measurements, decisions, and test results in the app.

======================================================================
4. SAMPLING, FFT, FEATURES
======================================================================
- Vibration frequency: imbalance repeats once per rotation (1x running
  speed), misalignment often 2x, bearing faults at bearing multipliers
  (BPFO about 3x, BPFI about 5x, BSF about 1.87x, FTF about 0.375x)
  plus harmonics and resonance at hundreds to thousands of Hz.
- Nyquist rule: sample at least twice the fastest vibration to see,
  practically 2.5-5 times. Slower sampling creates false aliased
  frequencies; information is destroyed at recording time.
- FFT converts a time window into frequency peaks. Window length sets
  frequency resolution: 1-second window = 1 Hz resolution.
- MaFaulDa at 50 kHz: FFT features are honest and detailed.
- Uploaded data at low sampling (e.g. 5 Hz): FFT is meaningless;
  use slow features only and warn the user. Recollection target for a
  small DC motor: 500 Hz minimum, 1,000 Hz preferred vibration sampling.
- Windows: 1 second, stride 0.2 second (overlap), everywhere.
- Canonical features per window: per-axis mean/std/RMS/max/kurtosis/
  crest factor, magnitude mean/std/RMS, FFT dominant frequency and
  band-energy ratios (only if sampling >= 100 Hz), plus amps/RPM/
  temperature/mic mean/std when those channels are alive.
- Drop dead/near-constant channels automatically and warn.
- Amps/RPM are operating-condition confounders: record voltage/load;
  do not let the model learn "different speed = fault" uncontrolled.
- Scaler fitted on normal training data only, saved with the model,
  applied identically at inference. Feature order is part of the model.

======================================================================
5. THREE PROTECTION LAYERS (same sensors, different timescales)
======================================================================
Layer 1 — Hard safety limits, instant, no AI:
  amps above hard limit, temperature above hard limit,
  RPM = 0 with high amps (stalled), emergency stop.
  Instant relay cutoff. No model score, no confirmation windows.
Layer 2 — Anomaly detection, main predictive layer:
  Isolation Forest trained only on normal data. One anomaly score per
  window. Catches any deviation including unknown faults.
Layer 3 — Fault classification, extra:
  Random Forest trained on labelled faults. Names known faults after
  Layer 2 alarms. Cannot name unseen faults.
Label mapping: imbalance/friction -> Layers 2+3 (Layer 1 if amps/temp
spike); speed fluctuation -> Layer 2 after checking operating
condition; sudden stalling/failed -> Layer 1 first, Layer 2 records.

======================================================================
6. TRAINING, CALIBRATION, VALIDATION (exact method)
======================================================================
- Split by recording/file, NEVER by window. Windows from one recording
  in both train and test leak and inflate scores.
- Train split: normal recordings fit scaler + Stage 1 Isolation Forest.
  Labelled faults fit Stage 2 Random Forest.
- Calibration split: held-out normal recordings set warning threshold
  at 95th percentile of normal anomaly scores (sort normal scores,
  threshold near the top, accepting about 5% false-alarm target).
  Fault data is never used to set the threshold.
- Shutdown threshold: higher than warning, chosen on validation where
  false alarms are near zero but made faults still cross it.
  Example starting point: normalized score > 0.90 for 3 consecutive
  windows. At 200 ms stride that is about 0.4 s confirmation delay,
  not 3 seconds. Slow faults develop over days/weeks, so confirmation
  is safe and rejects knocks/glitches/start-up transients.
  0.90 and 3 are starting examples to validate per motor, not magic.
- Validation split: untouched normal + fault recordings. Report false
  alarm rate on normal, recall per fault class (never hide a weak
  class in an average), AUC, classifier accuracy + per-class F1.
- Reference MaFaulDa results already obtained with this method:
  Stage 1 AUC 0.877, false alarm 0% on validation normal windows,
  recall imbalance 73%, bearing 67-68%, vertical misalignment 29%,
  horizontal misalignment 11%. Stage 2 accuracy 35% on held-out files
  (speed variation confuses classification) — report this weakness
  honestly and improve with speed-normalized features and a fair split
  that does not put unseen speeds only in test.
- Models must be small CPU-only tree models (about 1-3 MB each).
  No GPU, no heavy deep learning, no specific laptop required.

======================================================================
7. QUALITY GATE — BACKGROUND TESTS ON EVERY UPLOAD
======================================================================
The app must test uploaded data before training/export. It must never
blindly turn bad data into a confident Jetson file.
Checks: schema/columns/units, sampling-rate consistency, normal
duration and recording count, fault recordings per class, dead or
near-constant sensors, NaN/outliers, normal consistency/bimodality
(between-recording RMS spread), operating-condition spread,
separability on held-out recordings (AUC, false alarm, recall per
fault), leakage (synthetic copies of same original in train+test,
synthetic-only training, validation only on synthetic).
Traffic light:
- GREEN: relay-enabled bundle allowed. Clean normal >= 5 min in
  >= 5 recordings, consistent sampling, no dead channels used,
  AUC > 0.85, false alarm < 10% on held-out real normal.
- YELLOW: shadow-only bundle, relay disabled, warnings on motor page.
  Limited data, low sampling, AUC 0.70-0.85, or false alarm 10-20%.
- RED: no relay export. Show what failed, why, and exact fix /
  recollection steps. Draft/shadow page only, marked not reliable.
Treat every upload the same way. Do not ask the user to declare a
data source. Judge the data itself.

Background report — the app must show, step by step, what happened:
1. Ingestion: files found by type, recordings per label, rows/samples
   per file, total duration, sampling rate detected or entered.
2. Schema mapping: columns/channels found, role assigned to each,
   channels dropped and why (dead, constant, missing, duplicate).
3. Cleaning: NaN/outlier handling, files rejected and why.
4. Windowing: window/stride used, windows produced per label.
5. Features: feature list extracted, FFT used or skipped and why
   (sampling-rate reason), scaler fitted on normal train only.
6. Split: train/calibration/validation recording counts per label,
   split by recording, never by window.
7. Training: model type and settings, files/windows trained on.
8. Calibration: warning/shutdown thresholds and how they were derived
   (percentiles of held-out normal scores).
9. Test results: AUC, false alarm rate on held-out normal, recall per
   fault class, classifier accuracy and per-class F1 if labels allow,
   confusion summary, charts of scores by class.
10. Quality-gate verdict: GREEN/YELLOW/RED, every check pass/fail with
    measured values, warnings, and exact fix steps for failures.
11. Export: bundle contents, relay_enabled true/false and why,
    Jetson shadow-mode run instructions.
Show this report in the app after training and save it as
report.json + report.md inside the exported bundle.

======================================================================
8. STREAMLIT APP — PROFESSIONAL FACTORY MANAGER PLATFORM
======================================================================
Professional front end, not a student demo: light factory-dashboard
theme, navy/teal palette, gradient header, dark sidebar navigation,
KPI cards, status badges, charts, styled buttons. No placeholder text.
Pages:
1. Dashboard: main-model KPIs (AUC, false alarm, files, windows),
   fault detection chart by class, motor cards with mode badges.
2. Main Model (MaFaulDa): reference/pretrained model details, Stage 1
   validation, Stage 2 classification with weaknesses stated,
   thresholds, training windows by class.
3. Motor Health (per motor): baseline stats, thresholds, health/status,
   playback anomaly-score chart, alert log, metrics, warnings, mode.
4. Simulator: manual input boxes (shock, vibration std, amps, RPM,
   temperature) -> Normal / Warning / Abnormal, hard limits first.
   For motors/datasets not connected to a microcontroller.
5. Upload & Train: upload ZIP (JSON/CSV) or single CSV, sampling rate
   auto-detected by the app (never asked from the manager),
   background quality gate with traffic light,
   train per-motor model, create motor health page, download Jetson
   bundle. Show progress and plain-language results.
6. Jetson Export: build/download bundle for main or uploaded motor.
7. System Guide: three layers, sampling/FFT, shadow->warning->relay,
   quality gate, per-motor calibration, judge-ready explanations.
Do not put slogans like "anomaly detection is the main idea" as a
header comment. Write manager language: health, warning, action.

======================================================================
9. JETSON ORIN NANO DEPLOYMENT BUNDLE
======================================================================
Export a ready bundle zip per motor:
  jetson_bundle_<motor_id>/
  ├── model files (Stage 1, Stage 2 if available, scaler)
  ├── metrics.json (thresholds, quality gate, false alarm, recall,
  │                 data source, warnings, relay_enabled true/false)
  ├── feature_config.json (window, stride, sampling, sensor columns,
  │                        feature list in exact order)
  ├── relay_config.json (relay_enabled, GPIO pin, manual reset)
  ├── inference.py (read sensors/serial -> hard limits -> features ->
  │                 anomaly score -> warning/shutdown decision -> log)
  ├── src/features.py (shared feature code)
  └── README.txt (copy to Jetson, shadow first, exact commands)
Rules:
- relay_enabled=true ONLY if quality gate is GREEN.
- Default run is shadow mode: python inference.py --shadow
  Predict, show, log "WOULD WARN / WOULD STOP", relay disabled.
- Relay mode only after shadow exit criteria: tens of normal hours
  across conditions, false alarm below about 5-10%, made faults
  caught, no sensor dropouts, human approval, manual override tested.
  Factory shadow period example about 2 weeks; demo compresses it
  with playback data. Exit by criteria, not calendar.
- Gradual switch: shadow -> warning (human decides) -> relay
  (high threshold + consecutive windows + manual reset).
- Model files are tied to Python/scikit-learn versions. Test the
  bundle in shadow mode on the Jetson Orin Nano itself before demo
  day; retrain on the Jetson if files will not load; or export ONNX
  as the portable format. Never first-test in front of judges.
- Relay wiring: separate motor power, common ground, manual override
  and reset, emergency stop independent of the model.

======================================================================
10. PROJECT STRUCTURE AND RUNNING
======================================================================
  predictive-maintenance/
  ├── app.py
  ├── requirements.txt
  ├── README.md, HOW_TO_RUN.md
  ├── src/features.py, quality_gate.py, train_mafaulda.py,
  │   train_uploaded.py, inference.py, download_mafaulda_portion.py
  ├── models/ (trained models, scalers, metrics, registry)
  └── data/ (mafaulda_features.csv, download_manifest.json)
Running instructions must use a virtual environment inside the project
folder. Never instruct global pip installs. Exact Windows PowerShell:
  py -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install -r requirements.txt
  python src\train_mafaulda.py
  python src\inference.py --shadow
  python -m streamlit run app.py
State Python/library versions used for training. Retrain locally so
model files match the user's versions.

======================================================================
11. HONESTY AND SAFETY RULES (non-negotiable)
======================================================================
- Never present synthetic metrics as real performance.
- Never deploy a synthetic-trained model to control a relay.
- Never copy MaFaulDa weights/threshold to another motor.
- Report weak classes and failed tests with numbers.
- Split by recording, never by window. Label leakage when present.
- Hard safety limits bypass AI. Emergency stop is human and instant.
- If data fails the quality gate, refuse relay export and explain fix.
- If a step cannot be done (download, hardware, Jetson access), say
  exactly what is blocked and give the user exact steps to do it.

======================================================================
12. ACCEPTANCE CRITERIA
======================================================================
- MaFaulDa main model trained and validated with real metrics shown.
- Manager can upload a ZIP of JSON/CSV, see quality-gate verdict,
  train a per-motor model, open its health page, download Jetson bundle.
- Bundle runs in shadow mode on Jetson Orin Nano with demo windows:
  normal -> continue, fault-like -> warning, then WOULD STOP after
  consecutive abnormal windows, relay disabled unless GREEN.
- App looks professional enough for a factory manager.
- All code compiles, training/inference commands run end to end,
  README/HOW_TO_RUN match actual commands and file names.
- Final delivery: project zip (no raw 1.9 GB dataset, features cache
  included), reference document, run instructions, known limitations.
```

## How to use this prompt

Give the whole code block to the builder AI/developer as one message. If it asks clarifying questions, answer from the reference file: MaFaulDa is the main pretrained reference, uploads are ZIP of JSON/CSV, export target is Jetson Orin Nano, relay only on GREEN quality gate, shadow mode first always.
