"""Builds TEST FIXTURES (synthetic, generated here) to check that the upload pipeline runs end to end.
They measure the plumbing, not any real motor. Never use them as evidence of performance.

    python tests\\make_test_upload.py out_folder
Creates:
  csv_1khz_with_labels.zip   header CSVs at 1,000 Hz (time column), one sub-folder per label
  edge_impulse_5hz.zip       Edge Impulse style JSON at 5 Hz with a dead hall and mic channel
  single_normal.csv          one headerless-free CSV, no time column (rate unknown)
"""
import json, os, sys, zipfile
import numpy as np, pandas as pd

def sig(n, fs, rng, kind="normal", rpm=1500, load=1.0):
    t = np.arange(n) / fs
    f = rpm / 60
    amp = {"normal": 0.3, "imbalance": 1.2, "friction": 0.6}[kind]
    x = amp * np.sin(2*np.pi*f*t) + 0.15*rng.standard_normal(n)
    y = amp * 0.7 * np.cos(2*np.pi*f*t) + 0.15*rng.standard_normal(n)
    z = 0.1*rng.standard_normal(n) + (0.4*np.sin(2*np.pi*2*f*t) if kind == "friction" else 0)
    amps = 1.0*load + 0.03*rng.standard_normal(n) + (0.25 if kind == "friction" else 0)
    r = rpm + 8*rng.standard_normal(n)
    return pd.DataFrame({"time": t, "x": x, "y": y, "z": z, "amps": amps, "rpm": r})

def main(out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1)
    with zipfile.ZipFile(os.path.join(out, "csv_1khz_with_labels.zip"), "w") as z:
        for i in range(8):
            z.writestr(f"normal/run{i}.csv", sig(20000, 1000, rng, "normal", 1500 + rng.normal(0, 20)).to_csv(index=False))
        for k in ("imbalance", "friction"):
            for i in range(4):
                z.writestr(f"{k}/run{i}.csv", sig(15000, 1000, rng, k).to_csv(index=False))
    with zipfile.ZipFile(os.path.join(out, "edge_impulse_5hz.zip"), "w") as z:
        for k, n in (("normal", 12), ("imbalance", 3)):
            for i in range(n):
                d = sig(60, 5, rng, k if k != "normal" else "normal")
                vals = [[float(r.x), float(r.y), float(r.z), float(r.amps), float(r.rpm), 0.51, 0.0] for r in d.itertuples()]
                obj = {"protected": {"ver": "v1"}, "payload": {"device_type": "test", "interval_ms": 200,
                       "sensors": [{"name": n_, "units": "u"} for n_ in ("accX", "accY", "accZ", "amps", "rpm", "hall", "mic")], "values": vals}}
                z.writestr(f"training/{k}.{i}.json", json.dumps(obj))
    sig(2000, 1000, rng).drop(columns="time").to_csv(os.path.join(out, "single_normal.csv"), index=False)
    print("written to", out)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures")
