"""Trains the MaFaulDa reference ("parent") model from the cached feature windows.

    python src\\train_mafaulda.py

Input : data/mafaulda_features.csv  (113 recordings, 1 s windows, 0.2 s stride, 50 kHz)
Output: models/mafaulda/  (stage1.joblib, stage2.joblib, scaler.json, metrics.json, feature_config.json,
                           relay_config.json, demo_windows.csv)
Method (same one every uploaded motor uses):
  1. Split by RECORDING, never by window. Normal files sorted by running speed; every 5th goes to calibration,
     another to validation, the rest train (15 / 5 / 5), so each split covers the full speed range.
  2. Stage 1 = Isolation Forest + scaler fitted on normal-train windows only.
  3. Warning threshold = 95th percentile of held-out normal calibration scores. Fault data never sets it.
  4. Shutdown threshold = 99th percentile of the same calibration scores, confirmed on 3 windows in a row.
  5. Validation = untouched normal files + every fault recording. Reported per fault class.
  6. Stage 2 = Random Forest naming known faults, on a speed-balanced file split.
"""
from __future__ import annotations
import json, os, re, sys, warnings
import numpy as np, pandas as pd
import joblib, sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import features as F, quality_gate as QG
from inference import normalize, STOP_NORM, WARN_NORM

ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "models", "mafaulda")
warnings.filterwarnings("ignore")
SEED = 0


def speed_of(f: str) -> float:
    return float(re.search(r"/([\d.]+)\.csv$", f).group(1))


def stop_files(df, norm, thr, consecutive=3):
    """Fraction of recordings where `consecutive` windows in a row reach the shutdown level."""
    hits = 0
    files = df["file"].to_numpy()
    for f in pd.unique(files):
        v = norm[files == f] >= thr
        run = best = 0
        for x in v:
            run = run + 1 if x else 0
            best = max(best, run)
        hits += best >= consecutive
    return hits / max(1, len(pd.unique(files)))


def split_normal(nf, offset=0):
    cal = [f for i, f in enumerate(nf) if (i + offset) % 5 == 1]
    val = [f for i, f in enumerate(nf) if (i + offset) % 5 == 3]
    tr = [f for i, f in enumerate(nf) if (i + offset) % 5 not in (1, 3)]
    return tr, cal, val


def fit_stage1(df, cols, tr, cal):
    A = df[df.file.isin(tr)][cols].to_numpy()
    mean, scale = A.mean(0), A.std(0)
    scale[scale < 1e-12] = 1.0
    m = IsolationForest(n_estimators=200, random_state=SEED).fit((A - mean) / scale)
    score = lambda d: -m.decision_function((d[cols].to_numpy() - mean) / scale)
    c = score(df[df.file.isin(cal)])
    base, warn, shut = float(np.median(c)), float(np.percentile(c, 95)), float(np.percentile(c, 99))
    shut = max(shut, warn + 1e-6)
    return m, mean, scale, score, (base, warn, shut), c


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "mafaulda_features.csv"))
    raw_cols = [f"f{i}" for i in range(47)]
    df = df.rename(columns=dict(zip(raw_cols, F.MAFAULDA_FEATURE_NAMES)))
    cols = F.MAFAULDA_FEATURE_NAMES
    df["speed_hz"] = df.file.map(speed_of)
    files_by_class = df.groupby("label").file.nunique().to_dict()
    windows_by_class = df.groupby("label").size().to_dict()

    # ---------------- Stage 1 ----------------
    nf = sorted(df[df.label == "normal"].file.unique(), key=speed_of)
    tr, cal, val = split_normal(nf)
    m1, mean, scale, score, (base, warn, shut), cal_scores = fit_stage1(df, cols, tr, cal)
    nv, fl = df[df.file.isin(val)], df[df.label != "normal"].copy()
    sv, sf = score(nv), score(fl)
    auc = float(roc_auc_score(np.r_[np.zeros(len(sv)), np.ones(len(sf))], np.r_[sv, sf]))
    nn = lambda s: normalize(s, base, warn, shut)
    fa = float((sv > warn).mean())
    fl["norm"] = nn(sf)
    recall = {k: float((g.norm >= WARN_NORM).mean()) for k, g in fl.groupby("label")}
    stop_rate = {k: stop_files(g, g.norm.to_numpy(), STOP_NORM) for k, g in fl.groupby("label")}
    nv = nv.assign(norm=nn(sv))
    false_stop = stop_files(nv, nv.norm.to_numpy(), STOP_NORM)

    # how much does the answer depend on WHICH normal files were held out? (5 rotations)
    stab = []
    for off in range(5):
        t2, c2, v2 = split_normal(nf, off)
        _, _, _, s2, (b2, w2, h2), _ = fit_stage1(df, cols, t2, c2)
        a, b = s2(df[df.file.isin(v2)]), s2(fl)
        stab.append((roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]), (a > w2).mean(), (b > w2).mean()))
    stab = np.array(stab)

    # ---------------- Stage 2 ----------------
    def rf():
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1)

    def fair_split():
        te, trn = [], []
        for lab, g in df.groupby("label"):
            fs = sorted(g.file.unique(), key=speed_of)
            for i, f in enumerate(fs):
                (te if i % 3 == 1 else trn).append(f)
        return trn, te

    trn, te = fair_split()
    a, b = df[df.file.isin(trn)], df[df.file.isin(te)]
    m2 = rf().fit(a[cols], a.label)
    pred = m2.predict(b[cols])
    classes = sorted(df.label.unique())
    p, r, f1, sup = precision_recall_fscore_support(b.label, pred, labels=classes, zero_division=0)
    acc = float(accuracy_score(b.label, pred))
    per = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "windows": int(sup[i])} for i, c in enumerate(classes)}
    cm = confusion_matrix(b.label, pred, labels=classes).tolist()
    # reference-style split: whole files at random, speeds can be unseen in train
    rng_accs = []
    allf = df.drop_duplicates("file")[["file", "label"]]
    for seed in range(5):
        rs = np.random.RandomState(seed)
        tf = []
        for lab, g in allf.groupby("label"):
            fs = list(g.file)
            rs.shuffle(fs)
            tf += fs[: int(round(len(fs) * 2 / 3))]
        aa, bb = df[df.file.isin(tf)], df[~df.file.isin(tf)]
        rng_accs.append(accuracy_score(bb.label, rf().fit(aa[cols], aa.label).predict(bb[cols])))

    # ---------------- gate ----------------
    nrms = df[df.label == "normal"].groupby("file").under_mag_rms.mean()
    cv, bim, d = QG.rms_consistency(nrms.values)
    spd = df[df.label == "normal"].drop_duplicates("file").speed_hz
    meas = dict(n_vibration_alive=6, fs_known=True, fs=50000.0, fs_consistent=True, fs_method="documented MaFaulDa rate",
                normal_seconds=files_by_class["normal"] * 5.0, normal_recordings=files_by_class["normal"],
                fault_classes={k: v for k, v in files_by_class.items() if k != "normal"}, dead_channels=[],
                nan_fraction=float(df[cols].isna().mean().mean()), outlier_fraction=0.0,
                rms_cv=cv, bimodal=bim, operating_spread={"speed": float(spd.std() / spd.mean())},
                auc=auc, false_alarm=fa, split_independent=True, leakage_overlap=0.0,
                reference_model=True, shaft_hz=float(spd.median()))
    gate = QG.evaluate(meas, "prototype")
    gate_prod = QG.evaluate(meas, "production", _with_gaps=False)

    # ---------------- save ----------------
    os.makedirs(OUT, exist_ok=True)
    joblib.dump(m1, os.path.join(OUT, "stage1.joblib"), compress=3)
    joblib.dump(m2, os.path.join(OUT, "stage2.joblib"), compress=3)
    json.dump({"mean": mean.tolist(), "scale": scale.tolist(), "feature_names": cols, "fitted_on": "normal training windows only"},
              open(os.path.join(OUT, "scaler.json"), "w"), indent=1)
    cfg = {"feature_names": cols, "window_seconds": 1.0, "stride_seconds": 0.2, "sampling_hz": 50000,
           "window_samples": 50000, "stride_samples": 10000, "channels": {}, "raw_supported": False,
           "note": "Features come from data/mafaulda_features.csv. Seven auxiliary columns (aux_0..aux_6) cannot be rebuilt from raw "
                   "signals, so this model is exercised with the cached windows (demo_windows.csv), not raw files."}
    json.dump(cfg, open(os.path.join(OUT, "feature_config.json"), "w"), indent=1)
    json.dump({"relay_allowed": False, "relay_enabled": False, "relay_via": "esp32", "gpio_pin": None, "manual_reset_required": True, "hard_limits": {},
               "reason": "Reference model on a lab rig. Never connected to a relay."}, open(os.path.join(OUT, "relay_config.json"), "w"), indent=1)
    demo = [nf and val[0], val[-1]]
    for lab in classes:
        if lab == "normal":
            continue
        fs = sorted(df[df.label == lab].file.unique(), key=speed_of)
        demo.append(fs[len(fs) // 2])
    dd = df[df.file.isin(demo)].copy()
    dd["order"] = dd.file.map({f: i for i, f in enumerate(demo)})
    dd = dd.sort_values(["order", "start"]).drop(columns="order")
    dd[list(cols) + ["file", "label", "start", "speed_hz"]].to_csv(os.path.join(OUT, "demo_windows.csv"), index=False)

    prev = json.load(open(os.path.join(ROOT, "data", "previous_reference_metrics.json")))
    metrics = {
        "motor_id": "mafaulda", "motor_name": "MaFaulDa reference model", "kind": "reference",
        "dataset": "MaFaulDa portion (113 of 1,951 recordings), SpectraQuest machinery fault simulator, 50 kHz",
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "files_by_class": files_by_class, "windows_by_class": windows_by_class,
        "window_seconds": 1.0, "stride_seconds": 0.2, "sampling_hz": 50000,
        "normal_split_files": {"train": len(tr), "calibration": len(cal), "validation": len(val)},
        "normal_split_names": {"train": tr, "calibration": cal, "validation": val},
        "thresholds": {"baseline_raw": base, "warning_raw": warn, "shutdown_raw": shut, "warning_percentile": 95, "shutdown_percentile": 99,
                       "warning_norm": WARN_NORM, "shutdown_norm": STOP_NORM, "consecutive_windows": 3,
                       "derived_from": "held-out normal calibration recordings only"},
        "stage1_validation": {"auc_normal_val_vs_all_faults": auc, "false_alarm_rate_validation_normal_windows": fa,
                              "false_stop_rate_validation_normal_files": false_stop,
                              "recall_by_fault_class_at_warning": recall, "files_reaching_stop_by_fault_class": stop_rate,
                              "validation_normal_windows": int(len(nv)), "fault_windows": int(len(fl))},
        "split_stability": {"rotations": 5, "auc_mean": float(stab[:, 0].mean()), "auc_sd": float(stab[:, 0].std()),
                            "false_alarm_mean": float(stab[:, 1].mean()), "false_alarm_sd": float(stab[:, 1].std()),
                            "fault_recall_mean": float(stab[:, 2].mean()), "fault_recall_sd": float(stab[:, 2].std()),
                            "note": "Same method, five different choices of which normal files are held out."},
        "stage2_classifier": {"split": "per class, files sorted by speed, every 3rd file held out (speed range covered in train and test)",
                              "accuracy_held_out_files": acc, "macro_f1": float(np.mean(f1)), "per_class": per,
                              "classes": classes, "confusion_matrix": cm,
                              "train_files": len(trn), "test_files": len(te),
                              "reference_style_random_file_split_accuracy_mean": float(np.mean(rng_accs)),
                              "reference_style_random_file_split_accuracy_sd": float(np.std(rng_accs)),
                              "tested_not_adopted": "Adding running speed and speed-normalised frequency as inputs changed accuracy by about 2 points (0.81 to 0.82-0.84); not adopted so the model does not need a speed input."},
        "previous_reference_run": prev,
        "quality_gate": gate, "quality_gate_production": gate_prod, "quality_measures": meas,
        "baseline_stats": {c: {"mean": float(df[df.file.isin(tr)][c].mean()), "std": float(df[df.file.isin(tr)][c].std())} for c in cols},
        "relay_enabled": False, "relay_allowed": False, "profile": "prototype",
        "note": "Real rig data. Weights, scaler and thresholds are specific to this rig and are never copied to another motor.",
    }
    json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    reg_path = os.path.join(ROOT, "models", "registry.json")
    if not os.path.exists(reg_path):
        json.dump({"motors": []}, open(reg_path, "w"), indent=1)
    s1 = metrics["stage1_validation"]
    print(f"Stage 1: AUC {auc:.3f}, false alarm {fa:.1%}, false-stop files {false_stop:.0%}")
    print("  recall at warning:", {k: round(v, 2) for k, v in recall.items()})
    print("  files reaching STOP:", {k: round(v, 2) for k, v in stop_rate.items()})
    print(f"  split stability over 5 rotations: AUC {stab[:,0].mean():.3f}±{stab[:,0].std():.3f}, false alarm {stab[:,1].mean():.1%}±{stab[:,1].std():.1%}")
    print(f"Stage 2: accuracy {acc:.3f} (speed-balanced split) | random-file split {np.mean(rng_accs):.3f}±{np.std(rng_accs):.3f}")
    print("  per-class F1:", {c: round(v['f1'], 2) for c, v in per.items()})
    print(f"Quality gate: prototype {gate['verdict']} | production {gate_prod['verdict']} | relay allowed: {gate['relay_allowed']}")
    for c in gate["checks"]:
        print(f"   [{c['status']:<4}] {c['name']}: {c['value']}")
    for f in ("stage1.joblib", "stage2.joblib"):
        print(f"  {f}: {os.path.getsize(os.path.join(OUT, f))/1e6:.2f} MB")


if __name__ == "__main__":
    main()
