"""Per-motor ("child") model from an uploaded dataset, using the same method as the MaFaulDa reference.

    python src\\train_uploaded.py my_motor_data.zip --name "Pump 3"

Nothing from the MaFaulDa model is copied: this motor gets its own scaler, thresholds and models.
Writes models/motors/<motor_id>/ (model files, metrics.json, report.json, report.md, demo_windows.csv)
and records the motor in models/registry.json.
"""
from __future__ import annotations
import argparse, json, os, re, sys, warnings
from datetime import datetime
import numpy as np, pandas as pd
import joblib, sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features as F, ingest as I, quality_gate as QG
from inference import normalize, WARN_NORM, STOP_NORM
from train_mafaulda import stop_files

ROOT = os.path.abspath(os.path.join(HERE, ".."))
MOTORS = os.path.join(ROOT, "models", "motors")
warnings.filterwarnings("ignore")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "motor"


def dead_reason(v: np.ndarray) -> str | None:
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "all values missing"
    sd, mu = float(v.std()), float(abs(v.mean()))
    if sd == 0:
        return "value never changes"
    if len(np.unique(np.round(v, 6))) <= 3:
        return "only 1-3 distinct values"
    if sd < 0.002 * max(mu, 1e-9):
        return f"near-constant (std {sd:.3g} on a level of {mu:.3g})"
    return None


def _tbl(rows, cols):
    return {"columns": cols, "rows": rows}


def preview(source, filename: str, fs_override: float | None = None) -> dict:
    """Quick look before training: what labels, channels and sampling rate were detected."""
    ing = I.load(source, filename, fs_override)
    by = {}
    for r in ing.recordings:
        by.setdefault(r.label, []).append(r)
    known = [r.fs for r in ing.recordings if r.fs]
    fs = float(np.median(known)) if known else None
    labels = []
    for lab, rs in sorted(by.items()):
        secs = [r.rows_raw / r.fs for r in rs if r.fs]
        labels.append({"label": lab, "recordings": len(rs), "samples": int(sum(r.rows_raw for r in rs)),
                       "seconds": float(sum(secs)) if len(secs) == len(rs) else None, "example": rs[0].name})
    roles = sorted({ro for r in ing.recordings for ro in r.df.columns})
    methods = sorted({r.fs_method for r in ing.recordings})
    return {"labels": labels, "roles": roles, "role_map": ing.role_map, "fs": fs, "fs_method": "; ".join(methods),
            "rejected": ing.rejected, "files_by_type": ing.files_by_type, "n_recordings": len(ing.recordings),
            "has_normal": "normal" in by, "label_notes": sorted({h for _, _, h in ing.label_notes})}


def run(source, filename: str, motor_name: str, fs_override: float | None = None, hard_limits: dict | None = None,
        progress=lambda f, m: None, out_root: str = MOTORS, profile: str = "prototype", label_map: dict | None = None) -> dict:
    steps, warnings_list = [], []
    motor_id = slug(motor_name)
    folder = os.path.join(out_root, motor_id)
    progress(0.03, "Reading files")

    # ---------- 1 ingestion ----------
    ing = I.load(source, filename, fs_override)
    if label_map:
        kept = []
        for r in ing.recordings:
            new = label_map.get(r.label, r.label)
            if new in (None, "", "(ignore)"):
                continue
            r.label = new
            kept.append(r)
        ing.recordings = kept
    recs = ing.recordings
    by_label = {}
    for r in recs:
        by_label.setdefault(r.label, []).append(r)
    s1 = {"n": 1, "title": "Ingestion", "lines": [
        "Files found by type: " + (", ".join(f"{k} x{v}" for k, v in ing.files_by_type.items()) or "none"),
        f"Readable recordings: {len(recs)}; rejected: {len(ing.rejected)}",
    ], "tables": []}
    if recs:
        s1["tables"].append(_tbl([[lab, len(rs), int(sum(x.rows_raw for x in rs)), I_dur(rs)] for lab, rs in sorted(by_label.items())],
                                 ["Label", "Recordings", "Samples", "Duration"]))
        s1["lines"].append("Labels: " + "; ".join(sorted({f"{h}" for _, _, h in ing.label_notes})))
    for f, why in ing.rejected:
        s1["lines"].append(f"Rejected {f}: {why}")
    steps.append(s1)
    if not recs:
        return _empty_result(steps, motor_id, motor_name, "No readable CSV or JSON recordings were found in the upload.")

    # sampling rate
    known = [r.fs for r in recs if r.fs]
    fs = float(np.median(known)) if known else None
    fs_consistent = (max(known) / min(known) <= 1.05) if known else True
    methods = sorted({r.fs_method for r in recs})
    if fs_override:
        fs_consistent, fs = True, float(fs_override)
    s1["lines"].append(f"Sampling rate: {'%.6g Hz' % fs if fs else 'UNKNOWN'} detected by: {'; '.join(methods)}")
    if fs and len(known) < len(recs) and not fs_override:
        s1["lines"].append(f"{len(recs)-len(known)} recording(s) had no rate information; the rate of the others was assumed.")
    if not fs:
        s1["lines"].append("Unknown rate: sample-count windows are used, FFT features are skipped and the gate asks for the rate. "
                           "Frequency-based claims need the recording device settings.")
    progress(0.12, "Mapping sensor channels")

    # ---------- 2 schema ----------
    role_sets = [set(r.df.columns) for r in recs]
    common = set.intersection(*role_sets)
    allroles = set.union(*role_sets)
    dropped = []
    for ro in sorted(allroles - common):
        dropped.append((ro, f"missing in {sum(ro not in s for s in role_sets)} of {len(recs)} recordings"))
    big = {ro: np.concatenate([r.df[ro].to_numpy(float) for r in recs]) for ro in sorted(common)}
    alive = []
    for ro, v in big.items():
        why = dead_reason(v)
        if why:
            dropped.append((ro, why))
        else:
            alive.append(ro)
    # duplicates
    for i, a in enumerate(list(alive)):
        for b in alive[:i]:
            if b in alive and a in alive:
                va, vb = np.nan_to_num(big[a]), np.nan_to_num(big[b])
                n = min(len(va), 50000)
                if n > 10 and np.allclose(va[:n], vb[:n]):
                    alive.remove(a)
                    dropped.append((a, f"duplicate of {b}"))
    mapped = {}
    for c, ro in ing.role_map.items():
        if ro not in ("time", "label"):
            mapped[ro] = c
    s2 = {"n": 2, "title": "Schema mapping", "lines": list(sorted(set(ing.schema_notes))), "tables": []}
    s2["tables"].append(_tbl([[mapped.get(ro, ro), ro, "used" if ro in alive else "dropped: " + dict(dropped).get(ro, "")] for ro in sorted(allroles)],
                             ["Column", "Role", "Decision"]))
    steps.append(s2)
    dead_names = [ro for ro, _ in dropped]
    n_vib_alive = sum(r.startswith(("vib_", "shock")) for r in alive)
    if dead_names:
        warnings_list.append("Channels dropped: " + ", ".join(f"{r} ({w})" for r, w in dropped))
    progress(0.2, "Cleaning data")

    # ---------- 3 cleaning ----------
    cleaned, nan_tot, out_tot, cell_tot = [], 0, 0, 0
    s3 = {"n": 3, "title": "Cleaning", "lines": [], "tables": []}
    for r in recs:
        d = r.df[alive].copy() if alive else r.df.iloc[:, :0]
        n_nan = int(d.isna().sum().sum())
        frac = n_nan / max(1, d.size)
        if frac > 0.5:
            ing.rejected.append((r.name, f"{frac:.0%} of values missing"))
            s3["lines"].append(f"Rejected {r.name}: {frac:.0%} missing values")
            continue
        d = d.interpolate(limit_direction="both")
        med = d.median()
        mad = (d - med).abs().median().replace(0, np.nan)
        out_tot += int((((d - med).abs() / (1.4826 * mad)) > 8).sum().sum())
        nan_tot += n_nan
        cell_tot += d.size
        cleaned.append((r, d))
    nanf, outf = nan_tot / max(1, cell_tot), out_tot / max(1, cell_tot)
    s3["lines"] += [f"Missing values: {nan_tot} ({nanf:.2%}), filled by interpolation inside each recording.",
                    f"Extreme values (> 8 robust standard deviations): {out_tot} ({outf:.2%}), counted but not removed."]
    steps.append(s3)

    # ---------- 4 windowing ----------
    nmed = int(np.median([len(d) for _, d in cleaned])) if cleaned else 0
    win, stride = F.window_plan(nmed, fs)
    tables, short = {}, []
    for r, d in cleaned:
        ch = {ro: d[ro].to_numpy(float) for ro in alive}
        feats, fft_used = F.all_window_features(ch, fs, win, stride) if len(d) >= win else ({}, False)
        if not feats:
            short.append(r.name)
            continue
        extras = F.operating_extras(ch, win, stride)
        t = pd.DataFrame({**feats, **extras})
        t["file"], t["label"] = r.name, r.label
        t["start"] = np.arange(len(t)) * stride
        tables[r.name] = (r, t, fft_used)
    for nm in short:
        ing.rejected.append((nm, f"shorter than one window of {win} samples"))
    s4 = {"n": 4, "title": "Windowing", "lines": [
        f"Window: {win} samples ({win/fs:.3g} s) | stride: {stride} samples ({stride/fs:.3g} s)" if fs else
        f"Window: {win} samples | stride: {stride} samples (sample-count windows, rate unknown)",
        *(f"Skipped {n}: shorter than one window" for n in short)], "tables": []}
    wcount = {}
    for r, t, _ in tables.values():
        wcount[r.label] = wcount.get(r.label, 0) + len(t)
    s4["tables"].append(_tbl([[k, v] for k, v in sorted(wcount.items())], ["Label", "Windows"]))
    steps.append(s4)
    if not tables or "normal" not in wcount:
        found = ", ".join(f"'{k}' ({len(v)} recordings)" for k, v in sorted(by_label.items()))
        if not tables:
            why = f"Every recording is shorter than one window ({win} samples). Record longer runs."
        else:
            why = (f"None of the labels found is called 'normal'. Labels found: {found}. Put normal runs in a folder called normal/ "
                   "or name the files normal.1.csv, normal.2.csv, and upload again.")
        steps.append({"n": 10, "title": "Labels found", "lines": [why], "tables": []})
        return _empty_result(steps, motor_id, motor_name, why)
    progress(0.35, "Extracting features")

    # ---------- 5 features ----------
    fft_any = any(f for _, _, f in tables.values())
    cand_all, _ = F.all_window_features({ro: np.random.randn(max(win * 3, 64)) for ro in alive}, fs, win, stride)
    names = sorted(n for n in set.intersection(*[set(t.columns) for _, t, _ in tables.values()]) if n in cand_all)
    s5 = {"n": 5, "title": "Features", "lines": [
        f"{len(names)} features in this exact order: " + ", ".join(names),
        ("FFT features used (sampling rate %.6g Hz >= %g Hz)." % (fs, F.FFT_MIN_FS)) if fft_any else
        ("FFT skipped: " + ("sampling rate unknown." if not fs else f"sampling rate {fs:.4g} Hz is below {F.FFT_MIN_FS:g} Hz, frequency analysis would be meaningless.")),
        "Scaler is fitted on normal training windows only and saved with the model."], "tables": []}
    steps.append(s5)

    # ---------- 6 split by recording ----------
    normals = sorted([n for n, (r, _, _) in tables.items() if r.label == "normal"])
    rs = np.random.RandomState(0)
    independent = len(normals) >= 3
    if independent:
        perm = list(rs.permutation(len(normals)))
        nv = max(1, int(round(0.2 * len(normals))))
        nc = max(1, int(round(0.2 * len(normals))))
        val_n = [normals[i] for i in perm[:nv]]
        cal_n = [normals[i] for i in perm[nv:nv + nc]]
        tr_n = [normals[i] for i in perm[nv + nc:]]
        trn = pd.concat([tables[n][1] for n in tr_n]); cal = pd.concat([tables[n][1] for n in cal_n]); val = pd.concat([tables[n][1] for n in val_n])
        split_line = f"Normal recordings: {len(tr_n)} train / {len(cal_n)} calibration / {len(val_n)} validation, split by recording."
    else:
        parts = [tables[n][1] for n in normals]
        trn, cal, val = [], [], []
        for t in parts:
            k = len(t)
            a, b = int(k * 0.6), int(k * 0.8)
            trn.append(t.iloc[:a]); cal.append(t.iloc[a + 1:b]); val.append(t.iloc[b + 1:])
        trn, cal, val = pd.concat(trn), pd.concat(cal), pd.concat(val)
        tr_n, cal_n, val_n = normals, normals, normals
        split_line = (f"Only {len(normals)} normal recording(s): cut into consecutive blocks inside the same recording. "
                      "These tests are NOT independent, so the gate fails this check.")
        warnings_list.append("Fewer than 3 normal recordings: validation is not independent.")
    faults = {l: [n for n, (r, _, _) in tables.items() if r.label == l] for l in sorted(set(r.label for r, _, _ in tables.values()) - {"normal"})}
    fault_df = pd.concat([tables[n][1] for l in faults for n in faults[l]]) if faults else pd.DataFrame(columns=cal.columns)
    s6 = {"n": 6, "title": "Split by recording", "lines": [split_line, "Windows from one recording are never in both train and test."], "tables": []}
    s6["tables"].append(_tbl([["normal", len(tr_n), len(cal_n), len(val_n), "-"]] +
                             [[l, "-", "-", "-", f"{len(f)} (all used for validation)"] for l, f in faults.items()],
                             ["Label", "Train", "Calibration", "Validation", "Fault recordings"]))
    steps.append(s6)
    progress(0.5, "Training anomaly model")

    # ---------- 7 train stage 1 ----------
    A = trn[names].to_numpy(float)
    mean, scale = A.mean(0), A.std(0)
    scale[scale < 1e-12] = 1.0
    m1 = IsolationForest(n_estimators=200, random_state=0).fit((A - mean) / scale)
    score = lambda d: -m1.decision_function((d[names].to_numpy(float) - mean) / scale)
    s7 = {"n": 7, "title": "Training", "lines": [f"Stage 1 (anomaly detection): Isolation Forest, 200 trees, trained on {len(trn)} normal windows from {len(tr_n)} recording(s)."], "tables": []}

    # ---------- 8 calibration ----------
    c = score(cal)
    base, warn, shut = float(np.median(c)), float(np.percentile(c, 95)), float(np.percentile(c, 99))
    shut = max(shut, warn + 1e-6)
    s8 = {"n": 8, "title": "Calibration", "lines": [
        f"Warning threshold = 95th percentile of {len(c)} held-out normal calibration scores = {warn:.4f} (about 5% false alarms accepted).",
        f"Shutdown threshold = 99th percentile of the same scores = {shut:.4f}, confirmed on 3 windows in a row.",
        "Fault data was never used to set either threshold. Both numbers belong to this motor only."], "tables": []}
    if len(c) < 40:
        warnings_list.append(f"Only {len(c)} calibration windows: thresholds are rough.")
    progress(0.62, "Testing on held-out recordings")

    # ---------- 9 tests ----------
    nn = lambda s: normalize(s, base, warn, shut)
    sv = score(val)
    val = val.assign(norm=nn(sv))
    fa = float((sv > warn).mean()) if len(sv) else None
    false_stop = stop_files(val, val.norm.to_numpy(), STOP_NORM) if len(val) else None
    auc, recall, stop_rate, fl = None, {}, {}, None
    if len(fault_df):
        sf = score(fault_df)
        fl = fault_df.assign(norm=nn(sf))
        if len(sv):
            auc = float(roc_auc_score(np.r_[np.zeros(len(sv)), np.ones(len(sf))], np.r_[sv, sf]))
        recall = {k: float((g.norm >= WARN_NORM).mean()) for k, g in fl.groupby("label")}
        stop_rate = {k: stop_files(g, g.norm.to_numpy(), STOP_NORM) for k, g in fl.groupby("label")}
    # stage 2
    stage2, s2m = None, None
    eligible = {l: sorted(f) for l, f in faults.items() if len(f) >= 3}
    if eligible:
        te_f, tr_f = [], []
        for l, f in eligible.items():
            for i, n in enumerate(f):
                (te_f if i % 3 == 1 else tr_f).append(n)
        a = pd.concat([tables[n][1] for n in tr_f] + [trn])
        b = pd.concat([tables[n][1] for n in te_f] + [val])
        stage2 = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, max_depth=14, class_weight="balanced", random_state=0, n_jobs=-1).fit(a[names], a.label)
        pred = stage2.predict(b[names])
        classes = sorted(a.label.unique())
        p, r_, f1, sup = precision_recall_fscore_support(b.label, pred, labels=classes, zero_division=0)
        s2m = {"accuracy": float(accuracy_score(b.label, pred)), "macro_f1": float(np.mean(f1)), "classes": classes,
               "per_class": {cl: {"precision": float(p[i]), "recall": float(r_[i]), "f1": float(f1[i]), "windows": int(sup[i])} for i, cl in enumerate(classes)},
               "confusion_matrix": confusion_matrix(b.label, pred, labels=classes).tolist(),
               "train_files": len(tr_f), "test_files": len(te_f)}
    s7["lines"].append(f"Stage 2 (fault naming): Random Forest on classes with >= 3 recordings: {', '.join(eligible) or 'none'}. "
                       + ("" if eligible else "No class qualifies, so Stage 2 is not built."))
    steps += [s7, s8]
    s9 = {"n": 9, "title": "Test results (held-out recordings only)", "lines": [], "tables": []}
    s9["lines"].append(f"AUC (held-out normal vs all faults): {auc:.3f}" if auc is not None else "AUC: not measurable (needs held-out normal and fault recordings).")
    s9["lines"].append(f"False alarm rate on held-out normal windows: {fa:.1%}" if fa is not None else "False alarm rate: not measurable.")
    if false_stop is not None:
        s9["lines"].append(f"Normal recordings that would trigger a shutdown (3 windows in a row): {false_stop:.0%}")
    if recall:
        s9["tables"].append(_tbl([[k, f"{recall[k]:.0%}", f"{stop_rate[k]:.0%}"] for k in recall], ["Fault", "Windows flagged (recall)", "Recordings reaching stop"]))
    if s2m:
        s9["lines"].append(f"Fault naming accuracy on held-out recordings: {s2m['accuracy']:.0%}; macro F1 {s2m['macro_f1']:.2f}")
        s9["tables"].append(_tbl([[k, f"{v['precision']:.2f}", f"{v['recall']:.2f}", f"{v['f1']:.2f}"] for k, v in s2m["per_class"].items()], ["Class", "Precision", "Recall", "F1"]))
    if not independent:
        s9["lines"].append("These numbers come from blocks of the same recordings and are not independent.")
    steps.append(s9)

    # ---------- 10 gate ----------
    nrec_secs = (sum(len(tables[n][0].df) for n in normals) / fs) if fs else None
    mag = next((n for n in ("mag_rms",) if n in names), None) or next((n for n in names if n.endswith("_rms") and n.startswith("vib_")), None)
    cv, bim, _ = QG.rms_consistency([tables[n][1][mag].mean() for n in normals]) if mag else (None, False, 0)
    spread = {}
    for ro, nm in (("rpm", "rpm_mean"), ("amps", "amps_mean")):
        if ro in alive:
            v = np.array([tables[n][1][nm].mean() for n in normals if nm in tables[n][1]])
            spread[ro] = float(v.std() / abs(v.mean())) if len(v) > 1 and v.mean() else None
    leak = None
    if independent and alive:
        key = lambda df_: set(map(tuple, np.round(df_[names].to_numpy(float), 6)[:20000]))
        ktr = key(trn)
        vv = np.round(val[names].to_numpy(float), 6)[:20000]
        leak = float(np.mean([tuple(x) in ktr for x in vv])) if len(vv) else None
    shaft_hz = None
    if "rpm" in alive:
        rv = np.concatenate([tables[n][0].df["rpm"].to_numpy(float) for n in normals])
        rv = rv[~np.isnan(rv)]
        if len(rv) and np.median(rv) > 100:
            shaft_hz = float(np.median(rv) / 60.0)
    meas = dict(shaft_hz=shaft_hz, n_vibration_alive=n_vib_alive, fs_known=bool(fs), fs=fs or 0.0, fs_consistent=fs_consistent, fs_method="; ".join(methods),
                fs_values=sorted({round(x, 4) for x in known}), normal_seconds=nrec_secs, normal_recordings=len(normals),
                fault_classes={l: len(f) for l, f in faults.items()}, dead_channels=[r for r, _ in dropped], nan_fraction=nanf,
                outlier_fraction=outf, rms_cv=cv, bimodal=bim, operating_spread=spread, auc=auc, false_alarm=fa,
                split_independent=independent, leakage_overlap=leak)
    gate = QG.evaluate(meas, profile)
    s10 = {"n": 10, "title": "Quality gate", "verdict": gate["verdict"], "lines": list(gate["reasons"]), "tables": [
        _tbl([[c["name"], c["status"], c["value"], c["rule"]] for c in gate["checks"]], ["Check", "Result", "Measured", "Rule"])], "fixes": gate["fixes"]}
    steps.append(s10)
    progress(0.8, "Saving model and report")

    # ---------- hard limits / relay ----------
    hl = dict(hard_limits or {})
    derived = []
    allv = pd.concat([t for _, t, _ in tables.values() if t.label.iloc[0] == "normal"])
    if hl.get("amps_max") is None and "amps_max" in allv:
        hl["amps_max"] = float(1.5 * allv.amps_max.max())
        derived.append("amps_max = 1.5 x highest normal reading (placeholder: set from the motor nameplate)")
    if hl.get("stall_amps") is None and "rpm_mean" in allv and "amps_mean" in allv:
        hl["stall_amps"] = float(1.2 * allv.amps_mean.median())
        hl["stall_rpm"] = float(0.05 * allv.rpm_mean.median())
        derived.append("stall rule derived from normal speed and current")
    if "temperature_max" not in allv and hl.get("temperature_max") is None:
        warnings_list.append("No temperature sensor in this data: overtemperature protection (Layer 1) is not proven for this motor.")
    relay_allowed = bool(gate["relay_allowed"])

    # ---------- save ----------
    os.makedirs(folder, exist_ok=True)
    joblib.dump(m1, os.path.join(folder, "stage1.joblib"), compress=3)
    if stage2 is not None:
        joblib.dump(stage2, os.path.join(folder, "stage2.joblib"), compress=3)
    elif os.path.exists(os.path.join(folder, "stage2.joblib")):
        os.remove(os.path.join(folder, "stage2.joblib"))
    wj = lambda n, o: json.dump(o, open(os.path.join(folder, n), "w", encoding="utf-8"), indent=1, default=float)
    wj("scaler.json", {"mean": mean.tolist(), "scale": scale.tolist(), "feature_names": names, "fitted_on": "normal training windows only"})
    inv = {ro: c for c, ro in ing.role_map.items()}
    wj("feature_config.json", {"feature_names": names, "window_seconds": win / fs if fs else None, "stride_seconds": stride / fs if fs else None,
                               "sampling_hz": fs, "sampling_method": "; ".join(methods), "window_samples": win, "stride_samples": stride,
                               "channels": {ro: inv.get(ro, ro) for ro in alive}, "has_header": not all(str(c).isdigit() for c in ing.role_map),
                               "fft_used": fft_any, "raw_supported": True})
    wj("relay_config.json", {"relay_allowed": relay_allowed, "relay_enabled": False, "relay_via": "esp32", "gpio_pin": None, "active_low": False, "manual_reset_required": True,
                             "hard_limits": hl, "hard_limits_note": "; ".join(derived) or "entered by user",
                             "reason": ("Relay can be armed at export; run shadow mode first." if relay_allowed else "Quality gate is " + gate["verdict"] + ": relay stays disabled.")})
    demo_files = val_n[:2] + [n for l in list(faults)[:4] for n in faults[l][:1]]
    dd = pd.concat([tables[n][1] for n in dict.fromkeys(demo_files)])
    dd.to_csv(os.path.join(folder, "demo_windows.csv"), index=False)
    metrics = {
        "motor_id": motor_id, "motor_name": motor_name, "kind": "uploaded", "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": f"uploaded: {filename}", "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "sampling_hz": fs, "sampling_method": "; ".join(methods), "files_by_class": {k: len(v) for k, v in by_label.items()}, "windows_by_class": wcount,
        "thresholds": {"baseline_raw": base, "warning_raw": warn, "shutdown_raw": shut, "warning_percentile": 95, "shutdown_percentile": 99,
                       "warning_norm": WARN_NORM, "shutdown_norm": STOP_NORM, "consecutive_windows": 3, "derived_from": "held-out normal calibration recordings only"},
        "stage1_validation": {"auc_normal_val_vs_all_faults": auc, "false_alarm_rate_validation_normal_windows": fa, "false_stop_rate_validation_normal_files": false_stop,
                              "recall_by_fault_class_at_warning": recall, "files_reaching_stop_by_fault_class": stop_rate,
                              "validation_normal_windows": int(len(val)), "fault_windows": int(len(fault_df))},
        "stage2_classifier": ({"accuracy_held_out_files": s2m["accuracy"], **s2m} if s2m else None),
        "quality_gate": gate, "quality_measures": meas, "warnings": warnings_list, "relay_allowed": relay_allowed, "profile": profile,
        "baseline_stats": {n: {"mean": float(trn[n].mean()), "std": float(trn[n].std())} for n in names},
        "baseline_extras": {k: {"mean": float(allv[k].mean()), "std": float(allv[k].std()), "max": float(allv[k].max())} for k in ("amps_max", "amps_mean", "rpm_mean", "temperature_max") if k in allv},
    }
    s11 = {"n": 11, "title": "Export", "lines": [
        f"Profile: {gate['profile']}. " + ("; ".join(gate["reasons"]) if gate["reasons"] else ""),
        ("Jetson bundle can be exported (shadow mode first)." if gate["export_allowed"] else "No Jetson bundle: the gate is RED. Fix the failed checks and upload again."),
        "Shadow mode on the Jetson: python inference.py --shadow", *(f"Hard limit: {d}" for d in derived)], "tables": []}
    steps.append(s11)
    steps.sort(key=lambda s: s["n"])
    report = {"motor_id": motor_id, "motor_name": motor_name, "created": metrics["created"], "verdict": gate["verdict"], "steps": steps, "warnings": warnings_list}
    metrics["report_summary"] = {"verdict": gate["verdict"]}
    wj("metrics.json", metrics)
    wj("report.json", report)
    open(os.path.join(folder, "report.md"), "w", encoding="utf-8").write(report_markdown(report))
    update_registry(motor_id, motor_name, gate["verdict"], relay_allowed, os.path.join(out_root, ".."))
    progress(1.0, "Done")
    return {"ok": True, "motor_id": motor_id, "folder": folder, "report": report, "metrics": metrics, "gate": gate}


def I_dur(rs):
    secs = [(r.rows_raw / r.fs) for r in rs if r.fs]
    return f"{sum(secs):.1f} s" if secs and len(secs) == len(rs) else "unknown (no rate)"


def _empty_result(steps, motor_id, name, why):
    gate = {"verdict": "RED", "checks": [], "relay_allowed": False, "export_allowed": False, "reasons": [why], "fixes": [why], "profile": "prototype", "production_gaps": []}
    steps.append({"n": 10, "title": "Quality gate", "verdict": "RED", "lines": [why], "tables": [], "fixes": [why]})
    return {"ok": False, "motor_id": motor_id, "folder": None, "gate": gate, "metrics": None,
            "report": {"motor_id": motor_id, "motor_name": name, "verdict": "RED", "steps": steps, "warnings": [why]}}


def report_markdown(rep: dict) -> str:
    out = [f"# Training report: {rep['motor_name']}", f"Quality gate: **{rep['verdict']}**", ""]
    for s in rep["steps"]:
        out.append(f"## {s['n']}. {s['title']}")
        out += [f"- {l}" for l in s["lines"]]
        for t in s.get("tables", []):
            out.append("")
            out.append("| " + " | ".join(t["columns"]) + " |")
            out.append("|" + "---|" * len(t["columns"]))
            out += ["| " + " | ".join(str(x) for x in r) + " |" for r in t["rows"]]
        for f in s.get("fixes", []):
            out.append(f"- Fix: {f}")
        out.append("")
    return "\n".join(out)


def update_registry(motor_id, name, verdict, relay, models_dir):
    p = os.path.join(models_dir, "registry.json")
    reg = json.load(open(p)) if os.path.exists(p) else {"motors": []}
    reg["motors"] = [m for m in reg["motors"] if m["id"] != motor_id]
    reg["motors"].append({"id": motor_id, "name": name, "verdict": verdict, "mode": "shadow", "relay_enabled": False, "relay_allowed": relay,
                          "created": datetime.now().isoformat(timespec="seconds"), "dir": f"motors/{motor_id}"})
    json.dump(reg, open(p, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--name", default=None)
    ap.add_argument("--fs", type=float, default=None, help="advanced: override sampling rate (never required)")
    ap.add_argument("--profile", choices=["prototype", "production"], default="prototype")
    a = ap.parse_args()
    name = a.name or os.path.splitext(os.path.basename(a.file))[0]
    res = run(a.file, os.path.basename(a.file), name, fs_override=a.fs, profile=a.profile, progress=lambda f, m: print(f"[{f:4.0%}] {m}"))
    print(report_markdown(res["report"]))


if __name__ == "__main__":
    main()
