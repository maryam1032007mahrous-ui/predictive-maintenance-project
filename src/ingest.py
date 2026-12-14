"""Reads any uploaded motor data (ZIP of CSV/JSON, or a single CSV/JSON) without prior knowledge of it.

Finds files, infers labels, maps columns to roles, and detects the sampling rate automatically.
Roles: vib_x vib_y vib_z (vib_1.. for extra axes), shock, amps, rpm, temperature, mic, hall, tach, other.
"""
from __future__ import annotations
import io, json, os, re, zipfile
from dataclasses import dataclass, field
import numpy as np, pandas as pd

GENERIC_FOLDERS = {"", ".", "data", "dataset", "upload", "uploads", "train", "training", "test", "testing", "val",
                   "validation", "raw", "samples", "csv", "json", "files"}
TIME_NAMES = re.compile(r"^(time|timestamp|t|ms|millis|sec|secs|seconds|datetime|date|elapsed|time_?s|time_?ms)$", re.I)
LABEL_NAMES = re.compile(r"^(label|class|fault|state|condition|target|status)$", re.I)
SYNTH = re.compile(r"synth|augment|bootstrap|generated|simulated|fake", re.I)


def role_from_name(name: str) -> str | None:
    n = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if TIME_NAMES.match(n):
        return "time"
    if LABEL_NAMES.match(n):
        return "label"
    if re.search(r"amp|current|acs712", n):
        return "amps"
    if re.search(r"rpm|speed|revol", n):
        return "rpm"
    if "temp" in n:
        return "temperature"
    if re.search(r"mic|sound|audio|noise", n):
        return "mic"
    if "hall" in n:
        return "hall"
    if "tach" in n:
        return "tach"
    if "shock" in n or "impact" in n:
        return "shock"
    m = re.search(r"(?:^|_)(?:acc|accel|accelerometer|vib|vibration|gyro)?_?([xyz])(?:_|$|[0-9])", n) or re.fullmatch(r"([xyz])", n) or re.fullmatch(r"(?:a|acc|ax)([xyz])", n)
    if m:
        return f"vib_{m.group(1)}"
    if re.search(r"acc|vib", n):
        return "vib_1"
    return None


@dataclass
class Recording:
    name: str
    label: str
    df: pd.DataFrame                      # columns = canonical roles
    fs: float | None
    fs_method: str
    notes: list = field(default_factory=list)
    rows_raw: int = 0
    synthetic: bool = False


@dataclass
class Ingest:
    recordings: list
    rejected: list                         # (filename, reason)
    files_by_type: dict
    schema_notes: list                     # how column roles were inferred
    label_notes: list
    role_map: dict                         # original column name -> role (first recording seen)


KNOWN_LABELS = {"normal", "healthy", "good", "baseline", "ok", "imbalance", "unbalance", "misalignment", "friction", "bearing", "fault", "faulty",
                "failed", "failure", "stall", "stalling", "stalled", "sudden", "loose", "overload", "speed", "fluctuation", "underhang", "overhang"}


def _infer_label(path: str, zip_stem: str, single: bool = False, common: frozenset = frozenset()) -> tuple[str, str]:
    """Order: a known label word in the file name (keeps multi-word labels such as sudden_stalling),
    then the top-level sub-folder, then the first word of the file name."""
    parts = [p for p in re.split(r"[\\/]", path) if p]
    stem = os.path.splitext(parts[-1])[0]
    base = re.sub(r"[._\-\s]*\d+$", "", stem)                     # drop trailing sample number
    toks = [t for t in re.split(r"[_\-\s.]+", base) if t]
    low = [re.sub(r"\d+$", "", t.lower()) for t in toks]
    for i, t in enumerate(low):
        if t in KNOWN_LABELS:
            return _clean("_".join(toks[i:])), "from a known label word in the file name"
    if not single and len(toks) >= 2:
        rest = [t for t in toks if t.lower() not in common and not t.isdigit()]
        if rest and len(rest) < len(toks) and any(c.isalpha() for c in "".join(rest)):
            return _clean("_".join(rest)), "from the file name after removing the dataset prefix shared by all files"
    folders = [p for p in parts[:-1] if p.lower() not in GENERIC_FOLDERS and p.lower() != zip_stem.lower()]
    if folders and not single:
        return _clean(folders[0]), "from top-level sub-folder name"
    if single:
        return "normal", "single file with no recognisable label in its name; treated as normal"
    first = re.sub(r"\d+$", "", toks[0]) if toks else ""
    if len(toks) >= 2 and len(first) > 1 and first.isalpha():
        return _clean(first), "from file name"
    return "normal", "no folder or file-name label found; defaulted to normal"


def _clean(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return {"healthy": "normal", "ok": "normal", "good": "normal"}.get(s, s) or "normal"


def _find_rate(obj, depth=0):
    """Look for sampling metadata in a JSON object (interval_ms, frequency, sample_rate ...)."""
    if depth > 3 or not isinstance(obj, dict):
        return None
    for k, v in obj.items():
        lk = k.lower()
        if isinstance(v, (int, float)) and v > 0:
            if lk in ("interval_ms", "interval"):
                return 1000.0 / v, f"JSON metadata ({k} = {v} ms)"
            if lk in ("frequency", "sample_rate", "sampling_rate", "sampling_frequency", "sample_rate_hz", "fs", "hz", "samplerate"):
                return float(v), f"JSON metadata ({k} = {v})"
    for v in obj.values():
        if isinstance(v, dict):
            r = _find_rate(v, depth + 1)
            if r:
                return r
    return None


def rate_from_time(t: pd.Series, hint: str = "") -> tuple[float | None, str]:
    t = pd.to_numeric(t, errors="coerce").dropna().to_numpy(float)
    if len(t) < 3:
        return None, ""
    d = np.diff(t)
    d = d[d > 0]
    if len(d) == 0:
        return None, ""
    med = float(np.median(d))
    h = hint.lower()
    if "us" in h.split("_") or "micro" in h:
        unit, mult = "microseconds", 1e-6
    elif "ms" in h or "milli" in h:
        unit, mult = "milliseconds", 1e-3
    elif med >= 0.5 and np.allclose(t, np.round(t)):
        unit, mult = "milliseconds (assumed: whole numbers with steps >= 0.5)", 1e-3
    else:
        unit, mult = "seconds", 1.0
    fs = 1.0 / (med * mult)
    return fs, f"time column '{hint}' ({unit}): 1 / median step {med:g}"


def _numeric_header_test(first_row: list[str]) -> bool:
    def isnum(x):
        try:
            float(x)
            return True
        except ValueError:
            return False
    return all(isnum(x) for x in first_row if x.strip() != "")


def _read_csv_bytes(b: bytes, fname: str):
    txt = b.decode("utf-8", errors="replace")
    first = txt.splitlines()[0] if txt else ""
    sep = max([",", ";", "\t", " "], key=lambda s: first.count(s)) if first else ","
    cells = [c.strip().strip('"') for c in first.split(sep)]
    has_header = not _numeric_header_test(cells)
    df = pd.read_csv(io.StringIO(txt), sep=sep, header=0 if has_header else None, engine="python", skipinitialspace=True)
    return df, has_header


def _from_json(b: bytes):
    """Returns (df, rate_info, label_from_json, notes)."""
    obj = json.loads(b.decode("utf-8", errors="replace"))
    notes, label, rate = [], None, None
    if isinstance(obj, dict):
        rate = _find_rate(obj)
        info = obj.get("info") or {}
        labs = info.get("labels") if isinstance(info, dict) else None
        if isinstance(labs, list) and labs and isinstance(labs[0], dict) and "label" in labs[0]:
            label = labs[0]["label"]
        if "label" in obj and isinstance(obj["label"], str):
            label = obj["label"]
        pl = obj.get("payload", obj)
        if isinstance(pl, dict) and "sensors" in pl and "values" in pl:
            names = [s["name"] if isinstance(s, dict) else str(s) for s in pl["sensors"]]
            df = pd.DataFrame(pl["values"], columns=names)
            if "interval_ms" in pl and not rate:
                rate = (1000.0 / float(pl["interval_ms"]), f"JSON metadata (interval_ms = {pl['interval_ms']})")
            return df, rate, label, notes
        for key in ("values", "data", "samples", "readings", "rows", "records"):
            if key in obj and isinstance(obj[key], (list, dict)):
                obj = obj[key]
                break
    if isinstance(obj, list):
        if obj and isinstance(obj[0], dict):
            return pd.DataFrame(obj), rate, label, notes
        if obj and isinstance(obj[0], list):
            return pd.DataFrame(obj), rate, label, notes
        return pd.DataFrame({"value": obj}), rate, label, notes
    if isinstance(obj, dict) and obj and all(isinstance(v, list) for v in obj.values()):
        return pd.DataFrame({k: pd.Series(v) for k, v in obj.items()}), rate, label, notes
    raise ValueError("JSON shape not recognised (expected sensors/values, a list of readings, or a dict of arrays)")


def _map_columns(df: pd.DataFrame, headered: bool, notes: list):
    """Return (frame with canonical role columns, time series or None, label column or None, original->role map)."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    roles = {}
    if headered:
        for c in df.columns:
            roles[c] = role_from_name(c)
    else:
        n = df.shape[1]
        if n == 8 and df.iloc[:, 0].abs().max() < 12 and df.shape[0] >= 100000:
            names = ["tach", "vib_1", "vib_2", "vib_3", "vib_4", "vib_5", "vib_6", "mic"]
            roles = dict(zip(df.columns, names))
            notes.append("8 unnamed columns with >=100,000 rows matched the MaFaulDa layout (tachometer, 2 triaxial accelerometers, microphone).")
        else:
            order = ["vib_x", "vib_y", "vib_z"]
            for i, c in enumerate(df.columns):
                roles[c] = order[i] if i < 3 else None
            notes.append(f"No header: first {min(n,3)} column(s) assumed to be vibration axes x/y/z, other columns kept as 'other'. This is an assumption.")
    # unrecognised numeric columns
    for c in df.columns:
        if roles.get(c) is None:
            roles[c] = "other"
    # de-duplicate roles
    seen, final = {}, {}
    for c, r in roles.items():
        if r in ("time", "label"):
            final[c] = r
            continue
        if r in seen:
            k = 2
            while f"{r}_{k}" in seen:
                k += 1
            r2 = f"{r}_{k}" if r.startswith("vib_") else f"other_{c}"
            notes.append(f"Duplicate role '{r}' for column '{c}': kept as '{r2}'.")
            r = r2
        seen[r] = c
        final[c] = r
    tcol = next((c for c, r in final.items() if r == "time"), None)
    lcol = next((c for c, r in final.items() if r == "label"), None)
    out = pd.DataFrame({r: pd.to_numeric(df[c], errors="coerce") for c, r in final.items() if r not in ("time", "label")})
    return out, (df[tcol] if tcol else None), tcol, (df[lcol] if lcol else None), final


def load(source: bytes | str, filename: str = "upload", fs_override: float | None = None) -> Ingest:
    """source: raw bytes or a path. Handles .zip, .csv, .txt, .json."""
    if isinstance(source, str):
        filename = os.path.basename(source)
        source = open(source, "rb").read()
    stem = os.path.splitext(filename)[0]
    files = []
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(source)) as z:
            for info in z.infolist():
                n = info.filename
                if info.is_dir() or "__MACOSX" in n or os.path.basename(n).startswith("."):
                    continue
                files.append((n, z.read(info)))
    else:
        files.append((filename, source))
    from collections import Counter
    firsts = Counter()
    for path, _ in files:
        st_ = re.sub(r"[._\-\s]*\d+$", "", os.path.splitext(os.path.basename(path))[0])
        tk = [t for t in re.split(r"[_\-\s.]+", st_) if t]
        if len(tk) >= 2:
            firsts[tk[0].lower()] += 1
    common = frozenset(t for t, c in firsts.items() if c >= 0.8 * max(1, len(files)))
    rec, rej, notes_schema, notes_label, role_map = [], [], [], [], {}
    types: dict = {}
    for path, b in files:
        ext = os.path.splitext(path)[1].lower() or ".(none)"
        types[ext] = types.get(ext, 0) + 1
        if os.path.basename(path).lower().startswith(("readme", "license", "notes")):
            continue
        if ext not in (".csv", ".txt", ".tsv", ".json"):
            rej.append((path, f"file type {ext} is not CSV or JSON"))
            continue
        try:
            notes, rate, jlabel = [], None, None
            if ext == ".json":
                df, rate, jlabel, _ = _from_json(b)
                headered = not all(isinstance(c, int) for c in df.columns)
            else:
                df, headered = _read_csv_bytes(b, path)
            if df.shape[0] < 4:
                rej.append((path, f"only {df.shape[0]} rows"))
                continue
            frame, tser, tname, lser, cmap = _map_columns(df, headered, notes)
            if frame.shape[1] == 0:
                rej.append((path, "no numeric sensor columns"))
                continue
            if not role_map:
                role_map = {c: r for c, r in cmap.items()}
            label, how = None, ""
            if lser is not None and lser.nunique() == 1:
                label, how = _clean(str(lser.iloc[0])), "from label column"
            elif jlabel:
                label, how = _clean(jlabel), "from JSON label field"
            elif lser is not None and lser.nunique() > 1:
                notes.append("Label column has several values in one file; the file's first value is used.")
                label, how = _clean(str(lser.iloc[0])), "from label column (first value)"
            else:
                label, how = _infer_label(path, stem, single=len(files) == 1, common=common)
            notes_label.append((path, label, how))
            fs, method = None, ""
            if fs_override:
                fs, method = float(fs_override), "advanced override entered by an engineer"
            elif rate:
                fs, method = rate
            elif tser is not None:
                fs, method = rate_from_time(tser, tname or "")
                method = method or ""
            if not fs and df.shape == (250000, 8):
                fs, method = 50000.0, "known dataset signature (8 columns x 250,000 rows = MaFaulDa, documented 50 kHz)"
            if not fs:
                method = "UNKNOWN"
            rec.append(Recording(path, label, frame.reset_index(drop=True), fs, method, notes, rows_raw=len(frame),
                                 synthetic=False))
        except Exception as e:
            rej.append((path, f"could not read: {e}"))
    if not notes_schema and rec:
        notes_schema = sorted({n for r in rec for n in r.notes})
    return Ingest(rec, rej, types, notes_schema, notes_label, role_map)
