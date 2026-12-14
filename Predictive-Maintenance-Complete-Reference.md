# Predictive Maintenance for Factory Motors
## Complete Project Reference — Plan, Decisions, Architecture, Build Guide

**Team reference document. Prepared 2026-12-11.**
**Competition: about one week from 2026-12-09 (exact date/rules to confirm).**
**Main idea: anomaly detection. Classification is extra.**
**Deployment rule: no synthetic-trained model controls a relay automatically.**

---

# 1. Business goal

Turn unplanned motor breakdowns into planned maintenance.

- A factory motor that fails without warning stops production, wastes material,
  and forces emergency repair.
- A motor whose health is monitored continuously can be inspected or replaced
  during a planned stop, before it fails.
- The manager needs one clear page per motor: health, status, alert history,
  and whether the system is in shadow, warning, or relay mode.

**Honest claim:** the system warns early for slow-developing faults and
protects instantly against sudden electrical dangers. It does not predict
every fault, and it does not prevent faults with no precursor in the sensors.

# 2. Hardware and sensors

| Item | Role | Status / note |
|---|---|---|
| 5V DC motor | Team's own test motor | Data collected; recollection chance very low |
| MPU6050 | Vibration x, y, z | In collected data; sampling only 5 Hz, too slow for vibration FFT |
| ACS712 | Current, amps | In collected data; useful, confounded by voltage/load |
| Hall sensor | RPM / magnetic field | In collected data but near-constant, dead channel |
| Microphone | Sound | In collected data but near-constant, dead channel |
| Shock channel | Impact magnitude | Mirrors vibration noise |
| Temperature sensor | Overheating protection | **Not in collected data.** Deployment requirement, not yet proven |
| Jetson Nano / Orin Nano | Edge inference + relay decision | Exact board to confirm |
| Relay | Cut motor power | Separate motor power, common ground, manual override/reset |
| Microcontroller / serial link | Sensor reading to Jetson | ESP32 vs Arduino to confirm |

Sensor rules:
- Sensor firmly fixed to motor; motor firmly fixed to surface; nobody touching during recording.
- Same voltage/load/mounting/sampling rate for training, calibration, validation, deployment.
- Vibration sampling for real FFT work: at least 100 Hz, preferably 500–1000 Hz.
  At 5 Hz, only slow mean/std/amps/RPM features are honest; no FFT claims.
- Check every channel actually responds before recording. Drop dead channels.

# 3. Datasets — one job each, do not mix jobs

## 3.1 MaFaulDa — main real proof
- Real SpectraQuest machinery fault simulator, small DC motor, triaxial
  vibration + tachometer + microphone, 50/51.2 kHz, 5-second sequences.
- States: normal, imbalance, horizontal misalignment, vertical misalignment,
  underhang bearing, overhang bearing.
- Use for: Stage 1 + Stage 2 proof, real metrics, Streamlit playback demo,
  simulator reference, feature definitions.
- Do NOT copy weights, scaler, threshold, or absolute RMS to the 5V motor.
- Download only needed parts: Normal (~0.3 GB) + Imbalance first, not full 13 GB.
- Source: https://www02.smt.ufrj.br/~offshore/mfs/page_01.html
- **Status: download still to confirm by Maryam.**

## 3.2 Team original 5V data — anchor of truth, limited
- 40 Edge Impulse JSON files, 1,163 samples, sensors shock/x/y/z/mic/hall/amps/rpm,
  no temperature. Normal 24 files / 96.5 sec; imbalance 5; failed 4;
  speed_fluctuation 3; sudden_stalling 3; friction_fault 1.
- Mostly 5 Hz sampling; motor ~1,300–2,200 rpm, so vibration FFT is meaningless.
- Normal data is bimodal: clean cluster (mag RMS ~11.1) and shaken cluster
  (mag RMS ~15.9–22.2). Only a small clean subset is usable as baseline.
- Mic and hall are near-constant dead channels.
- Quick anomaly tests: AUC ~0.49–0.53. Not reliable for relay or classification.
- Use clean subset for: baseline definition, threshold calibration anchor,
  false-alarm validation, motor page identity.
- Do NOT use for: automatic relay shutdown, 6-class classification claims,
  recall claims.

## 3.3 Old synthetic (2,100 files) — pipeline test only
- Balanced 350/class, generated per-class distributions, normal variation
  collapsed to clean stereotype, 0 exact original rows.
- Synthetic→synthetic accuracy 1.000, anomaly AUC 0.930: measures generator.
- Synthetic→original: anomaly AUC 0.461, false alarm 75% on real normal,
  classifier accuracy 0.500, normal correct 17%.
- **Decision: unsafe for Jetson relay. Use only for pipeline/plumbing tests, labelled.**

## 3.4 Synthetic V2 bootstrap (1,500 files) — augmentation/demo
- Generated 2026-12-11 by bootstrap resampling original recordings:
  same label, rows resampled to 50, small scale + jitter.
  200 train + 50 test per class, same Edge Impulse JSON format.
- Preserves between-recording variation including noisy normal.
- **Leakage warning:** generation used all original recordings because fault
  classes exist only in testing folder and friction has 1 file. Testing on
  original files is not independent validation; scores are inflated.
- Use for: upload-app demo, motor page creation, simulator playback,
  Jetson inference-code testing in shadow mode, augmentation experiments.
- Do NOT use to authorise relay shutdown or report real accuracy.

## 3.5 Other real datasets considered
- CWRU bearing data: real rig, vibration only, backup.
- Paderborn: real PMSM, vibration + current; full set large, portions possible.
- PMSM Temperature: current/voltage/speed/temperature, slow sampling.
- NASA IMS: run-to-failure, weak fault-type labels.
- No single public real dataset has all team sensors at once.
- Synthetic public datasets were rejected by Maryam: real motors only for proof.

## 3.6 If recollection becomes possible
Minimum viable protocol, 1–2 hours:
- Fixed sensor/motor, same voltage/load, sampling ≥100 Hz for vibration.
- Normal: ≥5–10 minutes in ≥5 separate recordings.
- Made faults at same voltage: coin imbalance, loose mount, friction,
  ≥3 recordings each, 30–60 sec each, labelled at recording time.
- Hold out one whole normal + one fault recording as validation, never trained on.
- Record voltage, RPM, amps, mounting, sampling rate per run.

# 4. System architecture — three layers, same sensors

## Layer 1: Hard safety limits — instant, no AI
For sudden dangers that damage a motor in seconds:
- Amps above hard limit → instant relay cutoff
- Temperature above hard limit → instant cutoff (when sensor exists)
- RPM = 0 while amps high → stalled, instant cutoff
- Emergency stop button → instant, human
Simple if-rules. No model score, no confirmation windows.

## Layer 2: Anomaly detection — main predictive layer
- Train only on normal data. Output anomaly score per window.
- Window 1 sec, stride 200 ms (overlap) as starting design.
- Threshold from normal calibration data, e.g. 95th percentile:
  sort normal scores, threshold near top, accepting ~5% false alarm target.
- Warning threshold = calibrated percentile.
  Shutdown threshold = higher, validated, confirmed over consecutive windows.
- Catches any deviation, including unknown faults, as "abnormal".
- Model starting point: Isolation Forest. Alternatives: K-means distance
  (Edge Impulse), autoencoder later. Trees do not need GPU.

## Layer 3: Fault classification — extra
- Train only on labelled fault data. Names known faults after Layer 2 alarms.
- Starting point: Random Forest. Compare Logistic Regression; XGBoost optional.
- Cannot name unseen faults. MaFaulDa proves this layer; team data cannot
  support 6-class claims (1–5 files/class).

## Label mapping
| Label | Layer |
|---|---|
| Normal | Baseline, Layer 2 training/calibration |
| Imbalance | Layer 2 + Layer 3 |
| Friction | Layer 2 + Layer 3; Layer 1 if amps/temp spike |
| Speed fluctuation | Layer 2, after checking voltage/load condition |
| Sudden stalling | Layer 1 first, Layer 2 records |
| Failed | Layer 1 + alert; too late to predict that instance |

# 5. Features — canonical core, optional channels

Raw sensors differ per motor/dataset. Features are the common language.

Core vibration features per window:
- magnitude mean, std, RMS, max
- x/y/z mean and std
- shock mean and std
- kurtosis, crest factor where sampling allows
- FFT dominant frequency + band energies **only if sampling ≥100 Hz**

Optional features when channel is alive:
- amps mean/std, RPM mean/std, temperature mean/max, mic mean/std

Rules:
- Drop dead channels (near-constant) automatically, warn user.
- Amps/RPM are operating-condition confounders: record voltage/load,
  do not let model learn "different speed = fault" without control.
- Scaler fitted on normal training data only, saved with model,
  applied identically at inference. Formula z = (value − mean) / std.
- Feature order is part of the model. Save feature_config.json.

# 6. Training, calibration, validation — exact method

Split by recording/file, never by window. Windows from one recording in both
train and test leak and inflate scores.

1. **Train split:** normal recordings → fit scaler + Stage 1.
   Labelled faults → fit Stage 2 (MaFaulDa / synthetic demo only).
2. **Calibration split:** held-out normal recordings → set warning threshold
   at chosen percentile, e.g. 95th. Fault data is not used to set threshold.
3. **Validation split:** untouched normal + fault recordings →
   false alarm rate on normal, recall per fault, AUC.
   Report per fault, not only averages. Imbalance recall must be visible.
4. **Threshold trade-off:** lower threshold = higher recall, more false alarms.
   Higher threshold = fewer false alarms, more missed faults. Choose by
   validation + cost of false shutdown vs missed fault.
5. **Pretrained model meaning:** load weights trained on big real data,
   test with zero adjustment, calibrate scaler/threshold on local normal,
   fine-tune/retrain with local data. One parent, many per-motor children.
   Trees are retrained, not fine-tuned like neural nets.
6. **10 motors = 1 project, 10 deployments.** One codebase, one dashboard,
   one central dataset with motor_id, one parent pipeline, per-motor
   scaler/threshold/model child. Adding motor 11 is onboarding, not a new project.

# 7. Streamlit app — "One Upload, One Motor, One Health Page"

## Pages
1. **Home:** all motors, health, status, mode (shadow/warning/relay), last alert.
2. **Upload & Train:** upload CSV/ZIP/JSON readings, map columns, run quality
   gate in background, show traffic light, train if allowed, create motor page.
3. **Motor Health Page (per motor):** baseline stats, threshold, live/playback
   score chart, health score, status, alert log, metrics, warnings, mode.
4. **Simulator:** manual feature boxes → Normal/Abnormal output, what-if sliders,
   playback of recorded windows. For datasets not connected to a microcontroller.
5. **Jetson Export:** download bundle zip when quality gate allows.
6. **Live (optional):** serial/sensor stream when hardware is ready.

## Quality gate — background reliability tests on every upload
Checks:
- Schema: columns, units, sampling rate consistency, duration, labels.
- Quantity: clean normal duration/recordings; fault recordings per class.
- Sensor health: dead/constant channels, NaN, RPM=0 proportion, outliers.
- Normal consistency: bimodality, between-recording RMS/shock spread,
  RPM/amps operating spread.
- Separability: held-out AUC, false alarm rate, recall per fault, split by recording.
- Leakage: synthetic copies of same original in train+test; synthetic-only
  training; validation only on synthetic.

Traffic light:
- **GREEN:** export relay-enabled bundle. Clean normal ≥5 min/≥5 recordings,
  consistent sampling, no dead channels used, AUC >0.85, false alarm <10%.
- **YELLOW:** export shadow-only bundle, relay disabled, warnings on page.
  Limited data, low sampling, AUC 0.70–0.85, or false alarm 10–20%.
- **RED:** no deployment export. Show what failed, why, exact fix/recollection
  steps. Draft page only, marked not reliable.

Current data verdicts:
- Team original: RED for relay, YELLOW at best for clean-subset shadow page.
- Old synthetic: RED for deployment, pipeline test only.
- Synthetic V2: YELLOW/RED, shadow/demo only, leakage warning.
- MaFaulDa: GREEN for demo model, not for copying to 5V motor.

## Jetson bundle — ready file output
```
jetson_bundle_<motor_id>/
├── model.joblib (or model.onnx preferred) + requirements.txt
├── scaler.json
├── threshold.json
├── feature_config.json
├── metrics.json
├── inference.py
├── relay_config.json   (relay_enabled true/false, pin, manual reset)
└── README.txt
```
Copy to Jetson by USB/scp/SD card. Run shadow first:
`python inference.py --shadow`
Only after shadow exit criteria: `python inference.py --relay`
Prefer ONNX to avoid scikit-learn pickle version mismatch on JetPack ARM.
If joblib is used, pin exact versions and test on the Jetson itself.
Never first-test the bundle on stage.

# 8. Deployment modes and relay logic

## Shadow mode
Model deployed on Jetson, reads live sensors, predicts, shows on dashboard/
screen/alert log, relay disabled. Shows "WOULD WARN / WOULD STOP".
Purpose: measure false alarms on real normal running before trusting relay.
Required always for a new motor, remounted sensor, changed sampling/voltage,
new threshold, retrained model, or synthetic-augmented training.
Duration example ~2 weeks in a factory; real rule is exit criteria:
tens of normal hours across conditions, false alarm <~5–10%, made faults
caught, no sensor dropouts, human review, manual override tested.
Competition demo compresses shadow period with playback data.

## Warning mode
Alert manager, relay still disabled, human decides.

## Relay mode
Shutdown only at high validated threshold confirmed over consecutive windows.
Example starting point: score >0.90 for 3 consecutive windows.
Timing with 1 sec window / 200 ms stride: windows start 0.0, 0.2, 0.4 sec,
shutdown at ~1.4 sec from first window start, 0.4 sec confirmation delay.
Slow faults (imbalance, bearing, friction) develop over days/weeks;
0.4 sec confirmation does not destroy the motor. Confirmation rejects
knocks/glitches/start-up transients. False shutdowns cause managers to
disable the system, which is also a safety risk.
0.90 and 3 are starting examples, determined finally from validation:
warning from normal percentile, shutdown where false alarms near zero but
made faults still cross, confirmation length from stride + false alarm rate.
Manual reset required after shutdown. Hard Layer 1 limits bypass all of this.

# 9. Embedded AI reference — Texas Instruments paper
- TI application note 2024: CNN on vibration FFT features, bearing faults,
  99.33% accuracy in 0.59 ms, ~11 kB RAM on C2000 microcontroller.
- Use as citation that embedded deployment is feasible and models are
  retrained per specific system. Copy preprocessing idea, not TI hardware.
- Team demo remains Jetson + Python + Streamlit. Tree models are small
  (~1 MB), inference milliseconds, CPU only, no GPU needed.

# 10. Build plan and milestones

Cut order if time runs short: live hardware first, live upload training second.
Never cut: MaFaulDa proof, motor pages/simulator, honest metrics.

- **M1 MaFaulDa core:** download Normal+Imbalance, batch features, Stage 1/2,
  real metrics. Depends on Maryam download.
- **M2 Team motor shadow page:** clean original subset baseline + Synthetic V2
  augmentation, warnings, alert log.
- **M3 Streamlit app:** home, motor pages, simulator boxes, playback.
- **M4 Upload + quality gate + Jetson export:** traffic light, bundle zip.
- **M5 Jetson shadow test:** inference on recorded files, then live sensors,
  relay simulated, backup video.
- **M6 Presentation:** slides, judge Q&A, dry run, backup screenshots/video.

# 11. Judge Q&A — short answers

- **Why anomaly first?** Factories mostly run normal; labelled faults are rare;
  anomaly catches unknown faults. Classification only names known faults.
- **Why not train on synthetic and deploy?** Tested: 75% false alarm on real
  normal, AUC 0.461. Synthetic is labelled demo/augmentation only.
- **Why shadow mode?** Measure false alarms on the real motor before relay
  control. Exit by criteria, not calendar.
- **Why 3 windows?** 0.4 sec confirmation at 200 ms stride rejects spikes;
  slow faults develop over days; instant dangers use hard limits.
- **Does one model fit all motors?** No. One pipeline/project, per-motor
  scaler, threshold, and model child. 10 motors = 10 deployments.
- **What if uploaded data is unreliable?** Quality gate refuses relay export,
  shows failures and fix steps, creates draft/shadow page only.
- **What sensors are proven?** Vibration/amps/RPM in data; mic/hall dead;
  temperature is deployment design, not yet in data.

# 12. Decisions log

1. Real motor data for proof; synthetic public data rejected.
2. MaFaulDa main, CWRU/Paderborn backup/portion.
3. Anomaly detection main, classification extra.
4. Model A demo (MaFaulDa) never connects to hardware.
   Model B live (own motor normal) is only relay candidate, after shadow.
5. Old synthetic ruled unsafe for relay after synthetic→real tests.
6. Synthetic V2 made because recollection chance very low; shadow/demo only.
7. Streamlit upload app must include quality gate and refuse RED exports.
8. Jetson bundle export, shadow first, relay last, manual reset.
9. Three layers: hard limits instant, anomaly predictive, classification naming.
10. Threshold by normal percentile calibration, validation split by recording.

# 13. Open items for Maryam / team

- Confirm exact competition date, rules, presentation time, team roles.
- Confirm Jetson board exact model, microcontroller, sensor list actually working.
- Download MaFaulDa Normal + Imbalance, tell Muse file names / share if possible.
- Friend hardware status: ready date, sampling rate, temperature sensor working?
- Install Streamlit locally, run app, send screenshot/error if any.
- Test Jetson bundle in shadow mode with recorded files before demo day.
- Record backup demo video in case live hardware fails.
