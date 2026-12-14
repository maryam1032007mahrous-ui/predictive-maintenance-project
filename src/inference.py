"""Motor health inference: hard limits -> features -> anomaly score -> warning / shutdown decision -> log.

This one file is used by the Streamlit app and is copied unchanged into every Jetson bundle.

Run (shadow mode, relay disabled, always the default):
    python inference.py --shadow                      # inside a bundle folder: plays demo_windows.csv
    python inference.py --shadow --raw recording.csv  # raw sensor file, features computed by src/features.py
    python src\\inference.py --shadow                  # inside the project: MaFaulDa reference playback
Relay mode (only if the bundle says relay_enabled=true and a human approved it):
    python inference.py --relay
Live from sensors (ESP32 over USB serial, or a growing CSV file):
    python inference.py --shadow --live /dev/ttyUSB0
    python inference.py --relay  --live /dev/ttyUSB0      # only if the bundle was exported with the relay armed
    python inference.py --shadow --live readings.csv      # follow a CSV file that another program keeps writing
Clear a latched shutdown after inspecting the motor:
    python inference.py --reset-latch
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time
from datetime import datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "src"))

WARN_NORM = 0.5      # normalised score at the calibrated warning threshold
STOP_NORM = 0.9      # normalised score at the validated shutdown threshold


def normalize(raw, baseline, warn, shut):
    """Map raw anomaly score to 0..1+: baseline -> 0, warning -> 0.5, shutdown -> 0.9."""
    raw = np.asarray(raw, float)
    lo = 0.5 * (raw - baseline) / max(warn - baseline, 1e-9)
    hi = 0.5 + 0.4 * (raw - warn) / max(shut - warn, 1e-9)
    return np.clip(np.where(raw <= warn, lo, hi), 0.0, 1.5)


class Detector:
    def __init__(self, folder: str):
        import joblib
        self.folder = folder
        rd = lambda n: json.load(open(os.path.join(folder, n), encoding="utf-8"))
        self.metrics = rd("metrics.json")
        self.cfg = rd("feature_config.json")
        sc = rd("scaler.json")
        self.mean, self.scale = np.array(sc["mean"]), np.array(sc["scale"])
        self.features = self.cfg["feature_names"]
        self.stage1 = joblib.load(os.path.join(folder, "stage1.joblib"))
        p2 = os.path.join(folder, "stage2.joblib")
        self.stage2 = joblib.load(p2) if os.path.exists(p2) else None
        self.relay = rd("relay_config.json") if os.path.exists(os.path.join(folder, "relay_config.json")) else {"relay_enabled": False}
        t = self.metrics["thresholds"]
        self.baseline, self.warn_raw, self.stop_raw = t["baseline_raw"], t["warning_raw"], t["shutdown_raw"]
        self.consecutive = int(t.get("consecutive_windows", 3))
        self.hard = self.relay.get("hard_limits", {})

    def raw_scores(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, float) - self.mean) / self.scale
        return -self.stage1.decision_function(Z)

    def run_sequence(self, df, group_col: str | None = None):
        """Score a table of windows (columns = feature names, plus optional amps_max etc.).
        Returns a DataFrame with raw, norm, status, hard_limit, would_stop, fault_guess."""
        import pandas as pd
        X = df[self.features].to_numpy(float)
        raw = self.raw_scores(X)
        norm = normalize(raw, self.baseline, self.warn_raw, self.stop_raw)
        out = pd.DataFrame({"raw": raw, "norm": norm}, index=df.index)
        out["status"] = np.where(norm >= STOP_NORM, "abnormal", np.where(norm >= WARN_NORM, "warning", "normal"))
        out["hard_limit"] = [self.hard_limit(r) for _, r in df.iterrows()]
        guess = [""] * len(df)
        if self.stage2 is not None:
            idx = np.where(out["status"].to_numpy() != "normal")[0]
            if len(idx):
                pred = self.stage2.predict(pd.DataFrame(X[idx], columns=self.features))
                for i, p in zip(idx, pred):
                    guess[i] = str(p)
        out["fault_guess"] = guess
        stops, run, last_g = [], 0, None
        groups = df[group_col].to_numpy() if group_col and group_col in df else [None] * len(df)
        for i in range(len(df)):
            if groups[i] != last_g:
                run, last_g = 0, groups[i]
            run = run + 1 if out["status"].iat[i] == "abnormal" else 0
            stops.append(run >= self.consecutive or bool(out["hard_limit"].iat[i]))
        out["would_stop"] = stops
        return out

    def score_row(self, row: dict) -> dict:
        """One window of features (+ optional amps_max etc.) -> score, status, hard limit, fault guess. No state."""
        X = np.array([[float(row[f]) for f in self.features]])
        raw = float(self.raw_scores(X)[0])
        norm = float(normalize(raw, self.baseline, self.warn_raw, self.stop_raw))
        status = "abnormal" if norm >= STOP_NORM else "warning" if norm >= WARN_NORM else "normal"
        guess = ""
        if self.stage2 is not None and status != "normal":
            import pandas as pd
            guess = str(self.stage2.predict(pd.DataFrame(X, columns=self.features))[0])
        return {"raw": raw, "norm": norm, "status": status, "hard_limit": self.hard_limit(row), "fault_guess": guess}

    def hard_limit(self, row) -> str:
        """Layer 1. Plain if-rules on raw sensor values. No model, no confirmation windows."""
        h = self.hard
        g = lambda k: row[k] if k in row and row[k] == row[k] else None
        a, t, rpm, am = g("amps_max"), g("temperature_max"), g("rpm_mean"), g("amps_mean")
        if h.get("amps_max") is not None and a is not None and a > h["amps_max"]:
            return f"amps {a:.2f} above hard limit {h['amps_max']:.2f}"
        if h.get("temperature_max") is not None and t is not None and t > h["temperature_max"]:
            return f"temperature {t:.1f} above hard limit {h['temperature_max']:.1f}"
        if h.get("stall_amps") is not None and rpm is not None and am is not None and rpm <= h.get("stall_rpm", 0) and am > h["stall_amps"]:
            return "stalled: no rotation while current is high"
        return ""


def default_folder() -> str:
    if os.path.exists(os.path.join(HERE, "metrics.json")):
        return HERE
    return os.path.join(HERE, "..", "models", "mafaulda")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--shadow", action="store_true", help="predict and log only; relay disabled (default)")
    mode.add_argument("--relay", action="store_true", help="allow relay cutoff (needs relay_enabled=true)")
    ap.add_argument("--bundle", default=default_folder(), help="folder with model files")
    ap.add_argument("--windows", help="CSV of precomputed feature windows (default: demo_windows.csv)")
    ap.add_argument("--raw", help="raw sensor CSV recorded like the training data")
    ap.add_argument("--serial", help="old batch serial read (use --live instead)")
    ap.add_argument("--live", metavar="SOURCE", help="serial port (e.g. /dev/ttyUSB0 or COM5), a CSV file to follow, or 'fake' for a bench test")
    ap.add_argument("--baud", type=int, default=921600, help="serial speed for --live (default 921600)")
    ap.add_argument("--speed", type=float, default=1.0, help="file/fake sources: 1 = real time, 0 = as fast as possible")
    ap.add_argument("--max-seconds", type=float, default=0, help="--live: stop after this many seconds (0 = run until Ctrl+C)")
    ap.add_argument("--timeout", type=float, default=5.0, help="--live: seconds without data before the sensor-timeout rule fires")
    ap.add_argument("--fake-fault-after", type=float, default=0, help="fake source: seconds until vibration grows (bench test)")
    ap.add_argument("--realtime", action="store_true", help="wait one stride between windows")
    ap.add_argument("--reset-latch", action="store_true", help="clear a latched shutdown")
    ap.add_argument("--limit", type=int, default=0, help="stop after N windows")
    a = ap.parse_args()
    import pandas as pd

    folder = os.path.abspath(a.bundle)
    latch = os.path.join(folder, "logs", "latch.json")
    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    if a.reset_latch:
        if os.path.exists(latch):
            os.remove(latch)
        print("Shutdown latch cleared. Inspect the motor before restarting it.")
        return
    det = Detector(folder)
    relay_mode = a.relay
    if relay_mode and not det.relay.get("relay_enabled", False):
        print("Relay mode refused: the relay was not armed when this bundle was exported (or the quality gate was RED).")
        print("Running in shadow mode instead.")
        relay_mode = False
    if relay_mode and os.path.exists(latch):
        print("Relay is latched off from an earlier shutdown. Run with --reset-latch after inspecting the motor.")
        return
    label = "RELAY" if relay_mode else "SHADOW"
    print(f"[{label}] model: {det.metrics.get('motor_name', os.path.basename(folder))} | warning at {WARN_NORM}, "
          f"stop at {STOP_NORM} for {det.consecutive} windows in a row")

    if a.live:
        return run_live(a, det, folder, latch, relay_mode, label)
    group = None
    if a.raw:
        from features import window_plan, extract, operating_extras
        if det.cfg.get("raw_supported") is False:
            sys.exit("This model was built from cached feature windows, not raw signals. Use --windows (default demo_windows.csv).")
        df = pd.read_csv(a.raw, header=0 if det.cfg.get("has_header", True) else None)
        df.columns = [str(c) for c in df.columns]
        ch = {role: df[col].to_numpy(float) for role, col in det.cfg["channels"].items() if col in df}
        win, stride = det.cfg["window_samples"], det.cfg["stride_samples"]
        X = extract(ch, det.cfg.get("sampling_hz"), win, stride, det.features)
        tab = pd.DataFrame(X, columns=det.features)
        for k, v in operating_extras(ch, win, stride).items():
            tab[k] = v
    elif a.serial:
        tab = read_serial(det, a.serial)
    else:
        path = a.windows or os.path.join(folder, "demo_windows.csv")
        tab = pd.read_csv(path)
        group = "file" if "file" in tab else None
    if a.limit:
        tab = tab.head(a.limit)
    res = det.run_sequence(tab, group_col=group)
    stride_s = det.cfg.get("stride_seconds", 0.2)
    logf = os.path.join(folder, "logs", "alerts.csv")
    new = not os.path.exists(logf)
    tripped = False
    with open(logf, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "mode", "window", "score", "status", "action", "hard_limit", "fault_guess", "true_label"])
        prev_file = None
        for i, (idx, r) in enumerate(res.iterrows()):
            if group and tab[group].iat[i] != prev_file:
                prev_file = tab[group].iat[i]
                print(f"--- recording: {prev_file}")
            action = "continue"
            if r["status"] == "warning":
                action = "WOULD WARN" if not relay_mode else "WARN"
            if r["status"] == "abnormal":
                action = "WOULD WARN" if not relay_mode else "WARN"
            if r["would_stop"]:
                action = "STOP RELAY" if relay_mode else "WOULD STOP"
            line = f"w{i:04d} score {r['norm']:.2f} {r['status']:<8} {action}"
            if r["hard_limit"]:
                line += f"  [hard limit: {r['hard_limit']}]"
            elif r["fault_guess"] and r["status"] != "normal":
                line += f"  [possible: {r['fault_guess']}]"
            print(line)
            w.writerow([datetime.now().isoformat(timespec="seconds"), label, i, round(float(r["norm"]), 4), r["status"], action,
                        r["hard_limit"], r["fault_guess"], tab["label"].iat[i] if "label" in tab else ""])
            if relay_mode and r["would_stop"]:
                cut_relay(det)
                json.dump({"time": datetime.now().isoformat(), "window": i}, open(latch, "w"))
                tripped = True
                print("Relay cut. Manual reset required: python inference.py --reset-latch")
                break
            if a.realtime:
                time.sleep(stride_s)
    n_warn = int((res["status"] != "normal").sum())
    print(f"\nDone: {len(res)} windows, {n_warn} above warning, {int(res['would_stop'].sum())} flagged to stop. Log: {logf}")
    if not relay_mode:
        print("Shadow mode: relay was not touched.")


# ---------------------------------------------------------------------------------------------
# Live mode. Sensors -> ESP32 -> USB serial -> this program -> features -> score -> decision -> relay.
# Line format the ESP32 sends (also accepted from a CSV file):
#   an optional header line with the column names, then one line of numbers per sample at a FIXED rate.
#   Lines starting with '#' are comments. Column names must match the ones the model was trained on
#   (feature_config.json -> "channels").
# Jetson -> ESP32:  'H\n' heartbeat once a second,  'S\n' stop the motor now.
# ---------------------------------------------------------------------------------------------
class SerialSource:
    def __init__(self, port, baud):
        import serial  # pip install pyserial
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.can_write = True

    def lines(self):
        while True:
            raw = self.ser.readline()
            yield raw.decode(errors="ignore").strip() if raw else None   # None = nothing arrived in 0.5 s

    def write(self, b: bytes):
        self.ser.write(b); self.ser.flush()


class FileSource:
    """Follows a CSV file. speed=1 plays it at the model's sample rate, 0 plays it instantly."""
    def __init__(self, path, fs, speed):
        self.path, self.fs, self.speed, self.can_write = path, fs, speed, False

    def lines(self):
        gap = (1.0 / self.fs / self.speed) if (self.fs and self.speed > 0) else 0
        with open(self.path, encoding="utf-8", errors="ignore") as fh:
            while True:
                ln = fh.readline()
                if ln.endswith("\n") or (ln and not self.speed):
                    ln = ln.strip()
                    if ln and not ln.startswith("#") and gap and ln[0] in "-0123456789.+":
                        time.sleep(gap)
                    yield ln
                else:
                    if not ln and not self.speed:
                        return                      # instant replay: stop at the end of the file
                    if ln:
                        fh.seek(fh.tell() - len(ln))
                    time.sleep(0.05)
                    yield None

    def write(self, b: bytes):
        pass


class FakeSource:
    """Bench source: noise on every channel at the model's rate. After --fake-fault-after seconds the vibration grows.
    It only tests the plumbing (buffers, timing, relay path). The scores are not meaningful."""
    def __init__(self, det, speed, fault_after):
        cfg = det.cfg
        self.cols = list(cfg["channels"].values())
        self.vib = [r.startswith(("x", "y", "z", "shock", "under", "over", "accel", "vib", "mic")) for r in cfg["channels"]]
        self.fs, self.speed, self.fault_after, self.can_write = cfg.get("sampling_hz") or 100, speed, fault_after, False
        self.rng = np.random.default_rng(0)

    def lines(self):
        yield ",".join(self.cols)
        t = 0.0
        gap = 1.0 / self.fs / self.speed if self.speed > 0 else 0
        while True:
            amp = 1.0 if not self.fault_after or t < self.fault_after else 1.0 + 4.0 * (t - self.fault_after)
            vals = [self.rng.normal(0, amp if v else 0.05) + (0 if v else 1.0) for v in self.vib]
            yield ",".join(f"{v:.5f}" for v in vals)
            t += 1.0 / self.fs
            if gap:
                time.sleep(gap)

    def write(self, b: bytes):
        pass


class LiveEngine:
    """Rolling buffer -> one decision per stride. Keeps the 'abnormal N windows in a row' counter."""
    def __init__(self, det):
        self.det, self.cfg = det, det.cfg
        self.win, self.stride = int(self.cfg["window_samples"]), int(self.cfg["stride_samples"])
        self.fs = self.cfg.get("sampling_hz")
        self.roles = list(self.cfg["channels"].keys())
        self.cols = [self.cfg["channels"][r] for r in self.roles]
        self.idx = None
        self.buf, self.since, self.run, self.n_windows = [], 0, 0, 0
        self.header_seen = False

    def set_header(self, names):
        missing = [c for c in self.cols if c not in names]
        if missing:
            raise SystemExit(f"The sensor stream has columns {names}, but this model needs {self.cols}. Missing: {missing}")
        self.idx = [names.index(c) for c in self.cols]

    def push(self, values):
        """Add one sample. Returns a result dict when a new window is complete, else None."""
        if self.idx is None:
            n = len(values)
            if n < len(self.cols):
                return None
            # headerless stream: columns are the positions the model was trained with
            self.idx = [int(c) if str(c).isdigit() else i for i, c in enumerate(self.cols)]
        self.buf.append([values[i] for i in self.idx])
        if len(self.buf) > self.win:
            del self.buf[: len(self.buf) - self.win]
        self.since += 1
        if len(self.buf) < self.win or self.since < self.stride:
            return None
        self.since = 0
        from features import extract, operating_extras
        arr = np.asarray(self.buf, float)
        ch = {r: arr[:, i] for i, r in enumerate(self.roles)}
        X = extract(ch, self.fs, self.win, self.win, self.det.features)   # exactly one window
        row = dict(zip(self.det.features, X[0]))
        row.update({k: float(v[0]) for k, v in operating_extras(ch, self.win, self.win).items()})
        res = self.det.score_row(row)
        self.run = self.run + 1 if res["status"] == "abnormal" else 0
        res["would_stop"] = self.run >= self.det.consecutive or bool(res["hard_limit"])
        res["run"] = self.n_windows = self.n_windows + 1
        return res

    def sample_limit(self, values):
        """Layer 1 on a single sample: instant, no window, no model."""
        h = self.det.hard
        if self.idx is None or h.get("amps_max") is None or "amps" not in self.roles:
            return ""
        v = values[self.idx[self.roles.index("amps")]]
        return f"amps {v:.2f} above hard limit {h['amps_max']:.2f}" if v > h["amps_max"] else ""


def stop_motor(det, source, say):
    via = det.relay.get("relay_via", "esp32")
    if via == "esp32" and getattr(source, "can_write", False):
        for _ in range(3):
            source.write(b"S\n")
        say("Stop command sent to the ESP32 (S).")
    elif via == "gpio" or not getattr(source, "can_write", False):
        if det.relay.get("gpio_pin") is None:
            say("No stop path available: the source cannot be written to and no GPIO pin is set. CUT MOTOR POWER BY HAND.")
        else:
            cut_relay(det)


def run_live(a, det, folder, latch, relay_mode, label):
    from features import MIN_WINDOW_SAMPLES  # noqa: F401  (import check only)
    import pandas as pd  # noqa: F401
    if det.cfg.get("raw_supported") is False:
        sys.exit("This model was built from cached feature windows, so it cannot read raw sensor streams. Use a motor model trained from raw recordings.")
    eng = LiveEngine(det)
    if a.live == "fake":
        src = FakeSource(det, a.speed, a.fake_fault_after)
    elif os.path.isfile(a.live):
        src = FileSource(a.live, eng.fs, a.speed)
    else:
        src = SerialSource(a.live, a.baud)
    logf = os.path.join(folder, "logs", "alerts.csv")
    new = not os.path.exists(logf)
    fh = open(logf, "a", newline="", encoding="utf-8")
    w = csv.writer(fh)
    if new:
        w.writerow(["time", "mode", "window", "score", "status", "action", "hard_limit", "fault_guess", "true_label"])
    say = lambda m: print(m, flush=True)
    say(f"[{label} LIVE] source {a.live} | window {eng.win} samples at {eng.fs} Hz | stop after {det.consecutive} abnormal windows in a row")
    if relay_mode:
        say(f"Stop path: {det.relay.get('relay_via', 'esp32')}. A heartbeat is sent to the ESP32 every second.")

    if getattr(src, "can_write", False):
        src.write(b"R\n")                    # ask the ESP32 to print its header line
    t0 = last_hb = last_data = last_rate_msg = time.monotonic()
    n_samples, rate_t, rate_n, tripped, bad_rate = 0, t0, 0, False, False
    check_rate = a.speed in (1, 1.0) and a.live != "fake" and not os.path.isfile(a.live) and eng.fs

    def trip(i, why):
        nonlocal tripped
        tripped = True
        w.writerow([datetime.now().isoformat(timespec="seconds"), label, i, "", "abnormal", "STOP RELAY" if relay_mode else "WOULD STOP", why, "", ""])
        fh.flush()
        if relay_mode:
            say(f"STOP: {why}")
            stop_motor(det, src, say)
            json.dump({"time": datetime.now().isoformat(), "window": i, "reason": why}, open(latch, "w"))
            say("Relay cut. Manual reset required: python inference.py --reset-latch")
        else:
            say(f"WOULD STOP: {why}  (shadow mode: relay not touched)")

    try:
        for ln in src.lines():
            now = time.monotonic()
            if relay_mode and src.can_write and now - last_hb >= 1.0:
                src.write(b"H\n"); last_hb = now
            if a.max_seconds and now - t0 >= a.max_seconds:
                break
            if ln is None or ln == "":
                if now - last_data > a.timeout and n_samples:
                    trip(eng.n_windows, f"no sensor data for {a.timeout:.0f} s (sensor or cable failure)")
                    if relay_mode:
                        break
                    last_data = now
                continue
            if ln.startswith("#"):
                continue
            parts = [p.strip() for p in ln.split(",")]
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                if not eng.header_seen:
                    eng.set_header(parts); eng.header_seen = True
                    say(f"Header read: {parts}")
                continue
            last_data = now
            n_samples += 1; rate_n += 1
            lim = eng.sample_limit(vals)
            if lim:
                trip(eng.n_windows, "hard limit: " + lim)
                if relay_mode:
                    break
            r = eng.push(vals)
            if check_rate and now - rate_t >= 5:
                rate = rate_n / (now - rate_t)
                bad_rate = abs(rate - eng.fs) / eng.fs > 0.15
                if bad_rate and now - last_rate_msg > 30:
                    say(f"WARNING: measured sample rate is {rate:.0f} Hz but the model was trained at {eng.fs:g} Hz. Scores are not trustworthy until the ESP32 rate is fixed.")
                    last_rate_msg = now
                rate_t, rate_n = now, 0
            if r is None:
                continue
            action = "continue"
            if r["status"] != "normal":
                action = "WARN" if relay_mode else "WOULD WARN"
            if r["would_stop"]:
                action = "STOP RELAY" if relay_mode else "WOULD STOP"
            line = f"w{r['run']:05d} score {r['norm']:.2f} {r['status']:<8} {action}"
            if r["hard_limit"]:
                line += f"  [hard limit: {r['hard_limit']}]"
            elif r["fault_guess"]:
                line += f"  [possible: {r['fault_guess']}]"
            say(line)
            w.writerow([datetime.now().isoformat(timespec="seconds"), label, r["run"], round(r["norm"], 4), r["status"], action, r["hard_limit"], r["fault_guess"], ""])
            fh.flush()
            if r["would_stop"] and not tripped:
                trip(r["run"], r["hard_limit"] or f"score above stop level for {det.consecutive} windows")
                if relay_mode:
                    break
            if a.limit and r["run"] >= a.limit:
                break
    except KeyboardInterrupt:
        say("Stopped by user.")
    finally:
        fh.close()
    say(f"\nLive run ended: {eng.n_windows} windows scored. Log: {logf}")
    if not relay_mode:
        say("Shadow mode: relay was not touched.")


def cut_relay(det):
    pin = det.relay.get("gpio_pin")
    try:
        import Jetson.GPIO as GPIO  # only exists on the Jetson
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(pin, GPIO.OUT)
        GPIO.output(pin, GPIO.LOW if det.relay.get("active_low", False) else GPIO.HIGH)
    except Exception as e:
        print(f"Could not switch GPIO pin {pin}: {e}. Cut motor power by hand.")


def read_serial(det, port):
    """Reads lines of comma-separated values in the order of feature_config['serial_columns'].
    UNTESTED on hardware: verify on the bench in shadow mode first."""
    import pandas as pd
    import serial  # pip install pyserial
    from features import extract, operating_extras
    cols = det.cfg.get("serial_columns") or list(det.cfg["channels"].values())
    roles = list(det.cfg["channels"].keys())
    win, stride = det.cfg["window_samples"], det.cfg["stride_samples"]
    ser = serial.Serial(port, det.cfg.get("baud", 115200), timeout=2)
    buf, rows = [], []
    for _ in range(win * 60):
        line = ser.readline().decode(errors="ignore").strip().split(",")
        try:
            buf.append([float(v) for v in line])
        except ValueError:
            continue
        if len(buf) >= win:
            arr = np.array(buf[-win:])
            ch = {r: arr[:, i] for i, r in enumerate(roles)}
            X = extract(ch, det.cfg.get("sampling_hz"), win, stride, det.features)
            row = dict(zip(det.features, X[-1]))
            row.update({k: v[-1] for k, v in operating_extras(ch, win, stride).items()})
            rows.append(row)
            buf = buf[stride:]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
