"""Quality gate: judges a model's data and test results and decides what can be exported.

Two profiles use the same checks with different limits:
  prototype   (default) relaxed limits for a working demonstration
  production  strict limits for a motor that will protect real equipment
Verdicts:  GREEN = all checks pass | YELLOW = something to review | RED = a check failed
Export:    allowed unless RED.   Relay: allowed unless RED (prototype) / only GREEN (production).
Every check reports a measured value, the rule, the reason and the fix. Data source is never judged.
"""
from __future__ import annotations

PASS, INFO, WARN, FAIL = "pass", "info", "warn", "fail"

PROFILES = {
    "prototype": {
        "label": "Prototype",
        "normal_seconds": (20, 60), "normal_recordings": (3, 3),     # (fail below, pass from)
        "auc": (0.55, 0.70), "false_alarm": (0.40, 0.20),            # auc: fail below / pass from; FA: fail above / pass below
        "rate_gap": INFO, "dead": INFO, "operating": INFO, "consistency_fail": 0.8, "consistency_warn": None,
        "nan_warn": 0.05, "nan_fail": 0.3, "min_rate": 0.0, "fixed_rate_floor": 0.0,
    },
    "production": {
        "label": "Production",
        "normal_seconds": (60, 300), "normal_recordings": (3, 5),
        "auc": (0.70, 0.85), "false_alarm": (0.20, 0.10),
        "rate_gap": WARN, "dead": WARN, "operating": WARN, "consistency_fail": 0.5, "consistency_warn": 0.35,
        "nan_warn": 0.02, "nan_fail": 0.2, "min_rate": 1.0, "fixed_rate_floor": 500.0,
    },
}


def _c(cid, name, status, value, rule, detail, fix=""):
    return {"id": cid, "name": name, "status": status, "value": value, "rule": rule,
            "detail": detail, "fix": fix if status in (WARN, FAIL) else ""}


def required_rate(shaft_hz, floor):
    """Sampling rate needed to see vibration up to ~5x the shaft frequency (Nyquist: more than twice that)."""
    return max(floor, 10.0 * shaft_hz) if shaft_hz else floor


def evaluate(m: dict, profile: str = "prototype", _with_gaps: bool = True) -> dict:
    P = PROFILES[profile]
    checks = []

    # 1 channels
    nv = m.get("n_vibration_alive", 0)
    if nv == 0:
        checks.append(_c("schema", "Usable sensor channels", FAIL, "0 vibration channels", "at least 1 live vibration channel",
                         "No vibration channel with real signal was found.",
                         "Check the accelerometer wiring and that each axis moves when the motor is touched, then record again."))
    else:
        checks.append(_c("schema", "Usable sensor channels", PASS, f"{nv} vibration channel(s) alive", "at least 1 live vibration channel",
                         "Columns were mapped to vibration, current, speed, temperature, sound or other."))

    # 2 sampling rate
    fs, shaft = m.get("fs") or 0.0, m.get("shaft_hz")
    need = required_rate(shaft, P["fixed_rate_floor"])
    if not m.get("fs_known"):
        checks.append(_c("sampling", "Sampling rate", WARN, "unknown", "detected from metadata, a time column or a known layout",
                         "No sampling rate was found, so sample-count windows were used and frequency features were skipped.",
                         "Add a time column (ms or s) or the rate to the files, or enter the rate in the advanced settings."))
    elif not m.get("fs_consistent", True):
        checks.append(_c("sampling", "Sampling rate", FAIL, f"inconsistent: {m.get('fs_values')}", "same rate in every recording",
                         "Recordings were made at different rates, so one feature definition cannot fit all of them.",
                         "Record everything at one rate, or upload each rate as a separate motor."))
    elif fs >= need and fs >= 100:
        checks.append(_c("sampling", "Sampling rate", PASS, f"{fs:.6g} Hz ({m.get('fs_method')})",
                         f">= {need:.0f} Hz" + (f" (10 x shaft {shaft:.0f} Hz)" if shaft else ""),
                         "Fast enough to see vibration up to about 5 times the shaft frequency."))
    else:
        why = (f"Needs about {need:.0f} Hz to see vibration up to 5x the shaft frequency" + (f" ({shaft:.0f} Hz)" if shaft else "")) if fs >= 100 else \
              "Below 100 Hz only slow signals (current, speed, vibration level) are visible; frequency features are skipped."
        checks.append(_c("sampling", "Sampling rate", P["rate_gap"], f"{fs:.6g} Hz ({m.get('fs_method')})", f">= {need:.0f} Hz for frequency analysis",
                         why + " The model still works on the slow features.",
                         f"For frequency-based faults record vibration at {max(500, need):.0f} Hz or more (1,000 Hz preferred)."))

    # 3 normal amount
    sec, rec = m.get("normal_seconds"), m.get("normal_recordings", 0)
    fs_lo, fs_ok = P["normal_seconds"]
    rc_lo, rc_ok = P["normal_recordings"]
    if rec < rc_lo or (sec is not None and sec < fs_lo):
        st = FAIL
    elif rec < rc_ok or (sec is not None and sec < fs_ok) or sec is None:
        st = WARN
    else:
        st = PASS
    val = f"{sec:.0f} s in {rec} recording(s)" if sec is not None else f"{rec} recording(s), duration unknown"
    checks.append(_c("normal_amount", "Normal running data", st, val, f">= {fs_ok} s in >= {rc_ok} recordings (fail below {fs_lo} s or {rc_lo} recordings)",
                     "Normal data defines what healthy means for this motor; thresholds are only as good as this baseline.",
                     f"Record at least {rc_ok} separate normal runs of 60 s each at the normal voltage and load."))

    # 4 faults
    fc = m.get("fault_classes", {})
    if not fc:
        checks.append(_c("faults", "Fault recordings", WARN, "none", ">= 3 recordings per fault",
                         "No labelled fault recordings, so detection ability could not be measured.",
                         "Record faults you can make safely (added weight, loose mount, friction), 3 or more runs each, labelled by file or folder name."))
    else:
        weak = {k: v for k, v in fc.items() if v < 3}
        txt = ", ".join(f"{k}: {v}" for k, v in fc.items())
        if weak:
            checks.append(_c("faults", "Fault recordings", WARN, txt, ">= 3 recordings per fault",
                             f"Classes with fewer than 3 recordings are used for detection tests but not for naming faults: {', '.join(weak)}.",
                             "Record at least 3 runs of each fault."))
        else:
            checks.append(_c("faults", "Fault recordings", PASS, txt, ">= 3 recordings per fault", "Enough recordings per fault to test each one separately."))

    # 5 dead sensors
    dead = m.get("dead_channels", [])
    checks.append(_c("dead", "Dead or constant sensors", (P["dead"] if dead else PASS), ", ".join(dead) if dead else "none", "no dead channel used",
                     ("Dropped automatically and not used by the model: " + ", ".join(dead)) if dead else "Every channel used carries signal.",
                     "Check wiring and power of the dropped sensors before the next recording."))

    # 6 NaN / outliers
    nanf, outf = m.get("nan_fraction", 0.0), m.get("outlier_fraction", 0.0)
    st = FAIL if nanf > P["nan_fail"] else WARN if (nanf > P["nan_warn"] or outf > P["nan_warn"]) else PASS
    checks.append(_c("nan", "Missing values and outliers", st, f"{nanf:.2%} missing, {outf:.2%} extreme", f"< {P['nan_warn']:.0%} each",
                     "Missing values are interpolated inside each recording; extreme spikes are counted, not removed.",
                     "Check for sensor dropouts and loose cables; re-record the affected runs."))

    # 7 consistency
    cv, bim = m.get("rms_cv"), m.get("bimodal", False)
    if cv is None:
        checks.append(_c("consistency", "Normal runs agree with each other", INFO, "not measurable", "spread of vibration strength between recordings",
                         "Too few normal recordings to compare."))
    else:
        warn_cv = P["consistency_warn"]
        if bim and cv > P["consistency_fail"]:
            st = FAIL
        elif warn_cv is not None and (bim or cv > warn_cv):
            st = WARN
        else:
            st = PASS if not (bim or (warn_cv is None and cv > 0.35)) else INFO
        checks.append(_c("consistency", "Normal runs agree with each other", st, f"strength spread {cv:.0%}" + (", two clusters" if bim else ""),
                         "spread < 35%, one cluster",
                         "Vibration strength differs between normal recordings" + (" in two separate groups (for example two mountings)." if bim else "."),
                         "Fix the sensor and motor mounting, keep voltage and load fixed, and record normal again."))

    # 8 operating spread
    ops = {k: v for k, v in m.get("operating_spread", {}).items() if v is not None}
    wide = {k: v for k, v in ops.items() if v > 0.15}
    checks.append(_c("operating", "Operating condition spread", (P["operating"] if wide else PASS),
                     ", ".join(f"{k} {v:.0%}" for k, v in ops.items()) or "no speed/current channel", "speed and current within 15% between recordings",
                     "Speed or current changes between recordings; the model can mistake a speed change for a fault." if wide else "Operating condition is steady between recordings.",
                     "Keep voltage and load fixed, or record normal at each operating point."))

    # 9 AUC
    lo, ok = P["auc"]
    auc = m.get("auc")
    if auc is None:
        checks.append(_c("auc", "Fault detection test (held-out)", WARN, "not measured", f"AUC >= {ok}", "Needs held-out normal and fault recordings.",
                         "Add fault recordings and at least 3 normal recordings."))
    else:
        st = PASS if auc >= ok else WARN if auc >= lo else FAIL
        checks.append(_c("auc", "Fault detection test (held-out)", st, f"AUC {auc:.3f}", f">= {ok} pass, {lo}-{ok} review, < {lo} fail",
                         "AUC is the chance that a fault window scores higher than a normal window (0.5 = coin flip, 1.0 = perfect).",
                         "Add clearer fault recordings or more normal recordings; check sensor mounting."))

    # 10 false alarms
    fa_fail, fa_ok = P["false_alarm"]
    fa = m.get("false_alarm")
    if fa is None:
        checks.append(_c("false_alarm", "False alarms on held-out normal", WARN, "not measured", f"< {fa_ok:.0%}", "Needs held-out normal recordings.",
                         "Record at least 3 normal runs so one can be kept aside."))
    else:
        st = PASS if fa < fa_ok else WARN if fa <= fa_fail else FAIL
        checks.append(_c("false_alarm", "False alarms on held-out normal", st, f"{fa:.1%} of windows", f"< {fa_ok:.0%} pass, {fa_ok:.0%}-{fa_fail:.0%} review, > {fa_fail:.0%} fail",
                         "Share of healthy windows from unseen recordings that still raised a warning.",
                         "Record normal at more speeds and loads so the baseline covers real running."))

    # 11 independence
    leak = m.get("leakage_overlap")
    if not m.get("split_independent", True):
        checks.append(_c("leakage", "Independent test data", FAIL, "one normal recording cut into time blocks", "split by recording",
                         "With fewer than 3 normal recordings the test windows come from the same run as the training windows, so scores are inflated.",
                         "Record at least 3 separate normal runs."))
    elif leak is not None and leak > 0.2:
        checks.append(_c("leakage", "Independent test data", FAIL, f"{leak:.0%} of validation rows also appear in training", "< 20% duplicated rows",
                         "Copies of the same rows are in both train and test, which inflates every score.",
                         "Remove duplicated recordings from the test set."))
    else:
        checks.append(_c("leakage", "Independent test data", PASS, "split by recording" + (f", {leak:.1%} duplicate rows" if leak is not None else ""),
                         "split by recording, no duplicates", "Training, calibration and validation use different recordings."))

    status = [c["status"] for c in checks]
    verdict = "RED" if FAIL in status else "YELLOW" if WARN in status else "GREEN"
    relay_ok = (verdict != "RED") if profile == "prototype" else (verdict == "GREEN")
    reasons = []
    if m.get("reference_model"):
        relay_ok = False
        reasons.append("This is the MaFaulDa reference model: it is never connected to a relay or copied to another motor.")
    if verdict == "RED":
        reasons.append("No Jetson bundle is exported until the failed checks are fixed.")
    elif verdict == "YELLOW":
        reasons.append("Some checks need review. The bundle can be exported and runs in shadow mode first.")
    else:
        reasons.append("All checks pass.")
    if relay_ok:
        reasons.append("Relay mode can be armed at export after you confirm. Shadow mode comes first.")
    elif verdict != "RED" and not m.get("reference_model"):
        reasons.append("Relay stays disabled under the production profile until every check passes.")
    gaps = []
    if _with_gaps and profile == "prototype":
        prod = evaluate(m, "production", _with_gaps=False)
        gaps = [{"name": c["name"], "status": c["status"], "value": c["value"], "rule": c["rule"], "fix": c["fix"]} for c in prod["checks"] if c["status"] in (WARN, FAIL)]
    return {"profile": profile, "verdict": verdict, "checks": checks, "relay_allowed": relay_ok, "export_allowed": verdict != "RED",
            "reasons": reasons, "fixes": [f"{c['name']}: {c['fix']}" for c in checks if c["status"] in (WARN, FAIL) and c["fix"]],
            "production_gaps": gaps}


def rms_consistency(values) -> tuple[float | None, bool, float]:
    """Spread of vibration strength between normal recordings: (coefficient of variation, two-cluster flag, Ashman D)."""
    import numpy as np
    v = np.sort(np.asarray([x for x in values if x == x], float))
    if len(v) < 3 or v.mean() <= 0:
        return None, False, 0.0
    cv = float(v.std() / v.mean())
    if len(v) < 6:
        return cv, False, 0.0
    lv = np.log(np.maximum(v, 1e-12))
    best, split = -1, None
    for k in range(2, len(lv) - 1):
        a, b = lv[:k], lv[k:]
        gap = (b.mean() - a.mean()) ** 2 * len(a) * len(b)
        if gap > best:
            best, split = gap, k
    a, b = lv[:split], lv[split:]
    d = float(np.sqrt(2) * abs(b.mean() - a.mean()) / np.sqrt(a.var() + b.var() + 1e-12))
    return cv, bool(d > 2.0 and abs(b.mean() - a.mean()) > 0.25 and len(a) >= 0.2 * len(lv) and len(b) >= 0.2 * len(lv)), d
