"""Record one labelled run from the ESP32 into a CSV file (run this on your laptop or on the Jetson).

    python tools/record_serial.py --port COM5 --seconds 90 --label normal --out recordings
    python tools/record_serial.py --port /dev/ttyUSB0 --seconds 90 --label normal --out recordings

Each call writes one file: recordings/normal_001.csv, normal_002.csv, ... (next free number).
The ESP32 must print a header line first, then one line of numbers per sample at a fixed rate.
If the header has a column called t_us (microseconds since start), it is converted to a 'time' column in seconds,
which lets the app measure the true sampling rate. At the end the script prints the measured rate and any gaps.
Zip the folder (or sub-folders normal/, imbalance/, ...) and upload it in the app.
"""
import argparse, os, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--label", default="normal", help="written into the file name, e.g. normal, imbalance, rub")
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--columns", help="column names if the ESP32 never prints a header, e.g. t_us,x,y,z,amps,rpm")
    ap.add_argument("--skip", type=float, default=3.0, help="seconds to drop at the start (motor start-up)")
    a = ap.parse_args()
    import serial  # pip install pyserial
    os.makedirs(a.out, exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(a.out, f"{a.label}_{n:03d}.csv")):
        n += 1
    path = os.path.join(a.out, f"{a.label}_{n:03d}.csv")
    ser = serial.Serial(a.port, a.baud, timeout=1)
    ser.reset_input_buffer()
    ser.write(b"R\n")                      # asks the ESP32 sketch to print its header again
    header, rows, t_us_idx, start = None, [], None, time.monotonic()
    if a.columns:
        header = [c.strip() for c in a.columns.split(",")]
        t_us_idx = header.index("t_us") if "t_us" in header else None
    print(f"Recording {a.seconds:.0f} s (first {a.skip:.0f} s dropped) from {a.port} ...")
    while time.monotonic() - start < a.seconds + a.skip:
        ln = ser.readline().decode(errors="ignore").strip()
        if not ln or ln.startswith("#"):
            continue
        parts = [p.strip() for p in ln.split(",")]
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            header = parts
            t_us_idx = header.index("t_us") if "t_us" in header else None
            continue
        if header is None:
            if time.monotonic() - start > 5:
                sys.exit("No header line received. Press the ESP32 reset button and retry, or pass --columns t_us,x,y,z,...")
            continue
        if len(vals) != len(header):
            continue                       # half-received line
        if time.monotonic() - start >= a.skip:
            rows.append(vals)
    ser.close()
    if len(rows) < 10:
        sys.exit("Almost no data received. Check the port, baud rate and ESP32 power.")
    cols = list(header)
    if t_us_idx is not None:
        t0 = rows[0][t_us_idx]
        cols[t_us_idx] = "time"
        for r in rows:
            r[t_us_idx] = round((r[t_us_idx] - t0) / 1e6, 6)
        dt = [rows[i + 1][t_us_idx] - rows[i][t_us_idx] for i in range(len(rows) - 1)]
        dur = rows[-1][t_us_idx]
        rate = (len(rows) - 1) / dur if dur > 0 else float("nan")
        med = sorted(dt)[len(dt) // 2]
        gaps = sum(1 for d in dt if d > 1.5 * med)
        print(f"Measured rate {rate:.1f} Hz, {gaps} gap(s) longer than 1.5 samples.")
        if gaps > 0.01 * len(rows):
            print("WARNING: many gaps. Lower the sample rate, raise the baud rate or send fewer columns. Do not use this file.")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(f"{v:.6g}" for v in r) + "\n")
    print(f"Saved {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
