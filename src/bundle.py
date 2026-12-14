"""Builds the Jetson Orin Nano bundle zip for a motor (or the MaFaulDa reference demo).

    jetson_bundle_<motor_id>/
      stage1.joblib, stage2.joblib (if built), scaler.json, metrics.json, feature_config.json, relay_config.json,
      inference.py, src/features.py, demo_windows.csv, report.json, report.md, requirements.txt, requirements-jetson.txt,
      shutdown_rules.txt, esp32/esp32_sensor_relay.ino, README.txt
Rules enforced here:
  - RED quality gate: no bundle.
  - The relay is armed only when the caller says so (arm_relay=True, the "I understand" tick-box in the app) AND the gate
    allows it (prototype: not RED, production: GREEN). The reference model is always shadow-only.
"""
from __future__ import annotations
import io, json, os, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

FILES = ["stage1.joblib", "stage2.joblib", "scaler.json", "metrics.json", "feature_config.json", "relay_config.json",
         "demo_windows.csv", "report.json", "report.md"]


ESP32_SKETCH = """// ESP32 sensor + relay firmware TEMPLATE. UNTESTED on hardware: check every pin and sensor on the bench first.
// Sends one CSV line per sample at a FIXED rate over USB serial. Cuts the relay when the Jetson says 'S',
// when the Jetson goes silent, or when a hard limit is exceeded. The relay stays off until the ESP32 is reset by a person.
//
// Edit: SAMPLE_HZ (must equal sampling_hz in feature_config.json), COLUMNS (must equal the training column names),
//       RELAY_PIN, RELAY_ACTIVE_LOW, AMPS_PIN, and the readSensors() body for your real sensors.
#include <Arduino.h>

const uint32_t SAMPLE_HZ   = __SAMPLE_HZ__;
const char*    COLUMNS     = "t_us,__COLUMNS__";   // t_us = microseconds, lets the recorder measure the true rate
const int      NCOLS       = __NCOLS__;
const int      RELAY_PIN   = 26;          // output that switches the motor supply
const bool     RELAY_ACTIVE_LOW = false;  // true if the relay board switches ON when the pin is LOW
const int      AMPS_PIN    = 34;          // analog input of the current sensor (e.g. ACS712)
const float    AMPS_HARD_LIMIT = __AMPS_LIMIT__;   // amps; 0 disables
const uint32_t HEARTBEAT_TIMEOUT_MS = 3000;       // no 'H' from the Jetson for this long -> motor off

bool motorOn = false, tripped = false;
uint32_t lastBeat = 0, nextTick = 0;

void motor(bool on) {
  motorOn = on;
  digitalWrite(RELAY_PIN, (on != RELAY_ACTIVE_LOW) ? HIGH : LOW);
}

// Replace with your sensor reads (MPU6050 over I2C, ACS712 on ADC, ...). Return one value per column, in COLUMNS order.
void readSensors(float* v) {
  float amps = (analogRead(AMPS_PIN) - 2048) * (3.3f / 4095.0f) / 0.100f;   // ACS712-20A: 100 mV per amp (check yours)
  // NOTE: the hard-limit check in loop() reads v[0] as the current. Put the current in column 0 or change that line.
  // v[0] = accelX; v[1] = accelY; v[2] = accelZ; ...
  v[0] = amps;
}

void setup() {
  pinMode(RELAY_PIN, OUTPUT);
  motor(false);                       // motor off until the Jetson is talking
  Serial.begin(921600);
  Serial.println(COLUMNS);            // header line
  nextTick = micros();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'H') { lastBeat = millis(); if (!tripped && !motorOn) motor(true); }
    if (c == 'S') { tripped = true; motor(false); }
    if (c == 'R') Serial.println(COLUMNS);   // recorder / Jetson asks for the header
  }
  if (motorOn && millis() - lastBeat > HEARTBEAT_TIMEOUT_MS) { tripped = true; motor(false); }

  if ((int32_t)(micros() - nextTick) >= 0) {
    nextTick += 1000000UL / SAMPLE_HZ;
    float v[16] = {0};
    readSensors(v);
    if (AMPS_HARD_LIMIT > 0 && v[0] > AMPS_HARD_LIMIT) { tripped = true; motor(false); }   // Layer 1: no AI involved
    Serial.print(micros());
    for (int i = 0; i < NCOLS; i++) { Serial.print(','); Serial.print(v[i], 4); }
    Serial.println();
  }
}
"""


def shutdown_rules(m: dict, rc: dict) -> str:
    t = m["thresholds"]
    n = t.get("consecutive_windows", 3)
    fc = m.get("sampling_hz")
    lines = ["WHEN THE RELAY CUTS THE MOTOR (generated from this model's numbers)", "-" * 66]
    lines.append(f"1. AI rule: the health score must stay at or above 0.90 for {n} windows in a row.")
    lines.append(f"   (0.50 = warning only. Raw score: warning {t['warning_raw']:.4f}, stop {t['shutdown_raw']:.4f}.)")
    h = rc.get("hard_limits") or {}
    hl = []
    if h.get("amps_max") is not None:
        hl.append(f"current above {h['amps_max']:.2f} A (checked on every sample)")
    if h.get("temperature_max") is not None:
        hl.append(f"temperature above {h['temperature_max']:.1f}")
    if h.get("stall_amps") is not None:
        hl.append(f"stall: rpm at or below {h.get('stall_rpm', 0):.0f} while current is above {h['stall_amps']:.2f} A")
    lines.append("2. Hard limits (plain if-rules, no AI, no waiting): " + ("; ".join(hl) if hl else "none were set for this motor. Add them in relay_config.json."))
    lines.append("3. Sensor timeout: no data for 5 seconds (cable or sensor failure).")
    lines.append("4. Stop command from the Jetson to the ESP32 ('S'); the ESP32 also cuts the motor if the Jetson heartbeat stops.")
    lines.append("5. After any cut the relay stays off. A person inspects the motor, then runs: python inference.py --reset-latch")
    lines.append("")
    lines.append("Warnings (score 0.50 to 0.90) are logged but never cut the motor.")
    return "\n".join(lines)


def readme(m: dict, relay_enabled: bool, rc: dict, rules: str) -> str:
    v = m["versions"]
    q = m.get("quality_gate") or {}
    gate = q.get("verdict", "n/a")
    prof = q.get("profile", "prototype")
    mid = m["motor_id"]
    n = m["thresholds"]["consecutive_windows"]
    fs = m.get("sampling_hz")
    raw_ok = m.get("raw_supported", True) is not False and m.get("kind") != "reference"
    live = (f"""
5. LIVE FROM THE ESP32 (needs a model trained from raw recordings; sampling rate {fs} Hz):
     pip install pyserial
     python inference.py --shadow --live /dev/ttyUSB0          # find the port with: ls /dev/ttyUSB* /dev/ttyACM*
   The ESP32 must send a header line with the training column names, then one line of numbers per sample at {fs} Hz.
   A ready-to-edit sketch is in esp32/esp32_sensor_relay.ino (untested on hardware: check pins and sensors on the bench).
   The program measures the real rate. If it differs from {fs} Hz by more than 15% it warns you, and scores are not trustworthy.
""" if raw_ok else """
5. LIVE FROM SENSORS: this is the MaFaulDa reference model built from cached features, so it can only play demo_windows.csv.
   Train your own motor in the app to get a model that reads live sensors.
""")
    relay_txt = (f"""6. RELAY MODE (ARMED at export; quality gate {gate}, profile {prof}):
     python inference.py --relay --live /dev/ttyUSB0
   Run shadow mode first. The relay path is: Jetson decides -> sends 'S' to the ESP32 -> ESP32 opens the relay.
   The cut rules are in shutdown_rules.txt. After a cut the relay stays off until: python inference.py --reset-latch""" if relay_enabled
                 else """6. RELAY MODE: NOT armed in this bundle. Export again from the app with "Arm the relay" ticked if you want it
   (not possible for the MaFaulDa reference model or a RED gate).""")
    return f"""JETSON BUNDLE: {m['motor_name']}  (quality gate: {gate}, profile: {prof}, relay armed: {str(relay_enabled).lower()})
====================================================================

This bundle was trained with Python {v['python']}, scikit-learn {v['scikit-learn']}, numpy {v['numpy']}, pandas {v['pandas']}.
Model files (.joblib) only load with a compatible scikit-learn. Test on the Jetson Orin Nano itself BEFORE demo day.
requirements-jetson.txt allows a range of versions (works with Python 3.10). If the model files still will not load,
retrain on the Jetson with the same recordings (python src/train_uploaded.py your_data.zip).

1. COPY to the Jetson (USB stick, SD card or scp):
     scp -r jetson_bundle_{mid} <user>@<jetson-ip>:~/

2. INSTALL inside a virtual environment, never globally:
     cd ~/jetson_bundle_{mid}
     python3 -m venv .venv
     source .venv/bin/activate
     python -m pip install -r requirements-jetson.txt
   (requirements.txt pins the exact versions used for training, use it only if the Jetson has the same Python.)

3. RUN IN SHADOW MODE FIRST (relay is never touched):
     python inference.py --shadow
   It plays demo_windows.csv: normal windows continue, fault-like windows print WOULD WARN,
   and {n} abnormal windows in a row print WOULD STOP.
   Your own raw recording:   python inference.py --shadow --raw recording.csv
   Everything is logged to logs/alerts.csv.

4. SHADOW EXIT CRITERIA (judge by criteria, not by the calendar):
     - enough hours of normal running across the usual conditions
     - false alarms low (about 5-10% of windows or less)
     - made faults are caught
     - no sensor dropouts
     - a human approves, and the manual override has been tested
   Repeat shadow mode for a new motor, a remounted sensor, a changed rate/voltage/threshold or a retrained model.
{live}
{relay_txt}

{rules}

WIRING RULES: motor power on its own supply, common ground between ESP32, relay board and Jetson, a manual override,
a manual reset, and an emergency stop that works without the model, the ESP32 or the Jetson.
Check the hard limits in relay_config.json against the motor nameplate.
"""


def build(model_dir: str, motor_id: str, arm_relay: bool = False, gpio_pin: int | None = None,
          active_low: bool = False, relay_via: str = "esp32") -> bytes:
    m = json.load(open(os.path.join(model_dir, "metrics.json"), encoding="utf-8"))
    m.setdefault("motor_id", motor_id)
    gate = m.get("quality_gate")
    if gate and gate["verdict"] == "RED":
        raise PermissionError("Quality gate is RED: no Jetson bundle is exported. Fix the failed checks and upload again.")
    rc = json.load(open(os.path.join(model_dir, "relay_config.json")))
    allowed = bool(gate and gate.get("relay_allowed")) and m.get("kind") != "reference"
    if arm_relay and not allowed:
        raise PermissionError("The relay cannot be armed for this model (reference model, or the quality gate does not allow it).")
    rc["relay_allowed"] = allowed
    rc["relay_enabled"] = bool(arm_relay and allowed)
    rc["relay_via"] = relay_via if relay_via in ("esp32", "gpio") else "esp32"
    rc["gpio_pin"] = gpio_pin
    rc["active_low"] = bool(active_low)
    rules = shutdown_rules(m, rc)
    root = f"jetson_bundle_{motor_id}"
    cols = ",".join((json.load(open(os.path.join(model_dir, "feature_config.json"))).get("channels") or {}).values())
    h = rc.get("hard_limits") or {}
    sketch = (ESP32_SKETCH.replace("__SAMPLE_HZ__", str(int(m.get("sampling_hz") or 1000)))
              .replace("__COLUMNS__", cols or "col1,col2")
              .replace("__NCOLS__", str(max(1, len((cols or "c").split(",")))))
              .replace("__AMPS_LIMIT__", f"{float(h.get('amps_max') or 0):.2f}f"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            p = os.path.join(model_dir, f)
            if not os.path.exists(p):
                continue
            if f == "relay_config.json":
                z.writestr(f"{root}/{f}", json.dumps(rc, indent=1))
            else:
                z.write(p, f"{root}/{f}")
        z.write(os.path.join(HERE, "inference.py"), f"{root}/inference.py")
        z.write(os.path.join(HERE, "features.py"), f"{root}/src/features.py")
        v = m["versions"]
        z.writestr(f"{root}/requirements.txt", f"numpy=={v['numpy']}\npandas=={v['pandas']}\nscikit-learn=={v['scikit-learn']}\njoblib\n# for --live from the ESP32: pyserial\n")
        z.writestr(f"{root}/requirements-jetson.txt", "numpy>=1.23,<3\npandas>=1.5\nscikit-learn>=1.2\njoblib>=1.2\npyserial>=3.5\n")
        z.writestr(f"{root}/shutdown_rules.txt", rules + "\n")
        z.writestr(f"{root}/esp32/esp32_sensor_relay.ino", sketch)
        z.writestr(f"{root}/README.txt", readme(m, rc["relay_enabled"], rc, rules))
    return buf.getvalue()
