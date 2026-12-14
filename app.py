"""Motor Health Platform: Streamlit app for the factory manager.

    python -m streamlit run app.py
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import bundle as B
import train_uploaded as TU
from inference import Detector, WARN_NORM, STOP_NORM

MODELS = os.path.join(ROOT, "models")

# ------------------------------------------------------------------ palette
NAVY, INK, TEAL, PAPER = "#0F2A43", "#0A1D30", "#0E8A96", "#F2F5F7"
GREEN, AMBER, RED, GREY, LINE = "#2F9E6E", "#D9962B", "#C0392B", "#6B7C8C", "#D5DDE3"
CLASS_COLORS = {"normal": "#2F9E6E", "imbalance": "#C0392B", "horizontal-misalignment": "#D9962B", "vertical-misalignment": "#8E5BB0",
                "underhang": "#2E6FB0", "overhang": "#0E8A96"}
EXTRA = ["#C0392B", "#D9962B", "#8E5BB0", "#2E6FB0", "#0E8A96", "#7A6A4F"]

st.set_page_config(page_title="Motor Health Platform", page_icon=None, layout="wide", initial_sidebar_state="expanded")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {{ font-family: 'Barlow', 'Segoe UI', system-ui, -apple-system, Arial, sans-serif; }}
.stApp {{ background: {PAPER}; color: {NAVY}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; max-width: 1280px; }}
h1,h2,h3,h4 {{ font-family: 'Barlow Condensed','Barlow','Arial Narrow',Arial,sans-serif; color: {NAVY}; letter-spacing: .005em; font-weight: 600; }}
h2 {{ font-size: 1.55rem; margin-top: 1.6rem; }} h3 {{ font-size: 1.2rem; }}
p, li {{ line-height: 1.55; }}
/* sidebar */
[data-testid="stSidebar"] {{ background: {INK}; border-right: 0; }}
[data-testid="stSidebar"] * {{ color: #C9D6E2; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 9px 12px; border-radius: 4px; width: 100%; cursor: pointer; border-left: 3px solid transparent; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: #12304A; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{ background: #12304A; border-left-color: {TEAL}; }}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{ color: #fff; font-weight: 600; }}
.brand {{ font-family:'Barlow Condensed','Arial Narrow',Arial,sans-serif; font-size: 1.5rem; font-weight: 700; color:#fff; line-height:1.1; padding: 4px 4px 2px; }}
.brand small {{ display:block; font-family:'Barlow',Arial,sans-serif; font-weight:400; font-size:.8rem; color:#8FA6BA; margin-top:3px; }}
/* header */
.hero {{ background: linear-gradient(100deg, {NAVY} 0%, #0F4C63 58%, {TEAL} 100%); color: #fff; padding: 22px 28px; border-radius: 6px; margin-bottom: 18px; }}
.hero h1 {{ color:#fff; margin:0; font-size: 2.1rem; line-height:1.1; }}
.hero p {{ margin: 6px 0 0; color: #D3E6EC; max-width: 70ch; }}
/* cards */
.kpi {{ background:#fff; border:1px solid {LINE}; border-radius:6px; padding: 14px 16px; height: 100%; }}
.kpi .v {{ font-family:'Barlow Condensed','Arial Narrow',Arial,sans-serif; font-size: 2.3rem; font-weight: 600; line-height:1; color:{NAVY}; }}
.kpi .l {{ font-size:.9rem; color:{GREY}; margin-top:6px; }}
.kpi .s {{ font-size:.82rem; color:{GREY}; margin-top:2px; }}
.kpi.warn .v {{ color:{AMBER}; }} .kpi.bad .v {{ color:{RED}; }} .kpi.good .v {{ color:{GREEN}; }}
.motor {{ background:#fff; border:1px solid {LINE}; border-top: 4px solid {TEAL}; border-radius: 3px 3px 10px 10px; padding: 16px 18px; height:100%; }}
.motor h3 {{ margin: 0 0 6px; font-size: 1.35rem; }}
.motor .row {{ display:flex; justify-content:space-between; font-size:.92rem; padding: 3px 0; border-top: 1px dashed {LINE}; }}
.motor .row:first-of-type {{ border-top: 0; }}
.badge {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-size:.8rem; font-weight:600; margin-right:6px; color:#fff; }}
.b-green {{ background:{GREEN}; }} .b-yellow {{ background:{AMBER}; }} .b-red {{ background:{RED}; }}
.b-navy {{ background:{NAVY}; }} .b-teal {{ background:{TEAL}; }} .b-grey {{ background:{GREY}; }}
.light {{ border-radius: 6px; padding: 18px 22px; color:#fff; margin: 6px 0 14px; }}
.light h2 {{ color:#fff; margin:0; font-size:1.9rem; }} .light p {{ margin:4px 0 0; }}
.l-green {{ background:{GREEN}; }} .l-yellow {{ background:{AMBER}; }} .l-red {{ background:{RED}; }}
.note {{ background:#E6F1F3; border-left: 4px solid {TEAL}; padding: 10px 14px; border-radius: 3px; margin: 8px 0; }}
.caution {{ background:#FBF1E0; border-left: 4px solid {AMBER}; padding: 10px 14px; border-radius: 3px; margin: 8px 0; }}
.stButton > button, .stDownloadButton > button {{ background:{NAVY}; color:#fff; border:0; border-radius:4px; padding: .5rem 1.1rem; font-weight:600; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background:{TEAL}; color:#fff; }}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible, [data-testid="stSidebar"] label:focus-within {{ outline: 3px solid {AMBER}; outline-offset: 2px; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
[data-testid="stSidebar"] .stButton > button {{ background:transparent; color:#C9D6E2; width:100%; justify-content:flex-start; text-align:left; padding:7px 12px; border-radius:4px; border-left:3px solid transparent; font-weight:500; }}
[data-testid="stSidebar"] .stButton > button:hover {{ background:#12304A; color:#fff; }}
[data-testid="stSidebar"] .stButton > button[kind="primary"], [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{ background:#12304A; color:#fff; border-left-color:{TEAL}; font-weight:600; }}
.navgroup {{ font-size:.8rem; color:#7C95AB; margin:14px 0 3px 4px; font-weight:600; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"], [data-testid="stSidebar"] [data-testid="stSelectbox"] input {{ background-color:#12304A !important; color:#fff !important; -webkit-text-fill-color:#fff !important; border-color:#1D4766 !important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{ fill:#C9D6E2; }}
[data-testid="stSidebar"] .stButton > button > div, [data-testid="stSidebar"] .stButton > button p {{ justify-content:flex-start !important; text-align:left !important; width:100%; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def kpi(col, value, label, sub="", tone=""):
    col.markdown(f'<div class="kpi {tone}"><div class="v">{value}</div><div class="l">{label}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def badge(text, kind):
    return f'<span class="badge b-{kind}">{text}</span>'


def gate_badge(v):
    return badge({"GREEN": "Gate green", "YELLOW": "Gate yellow", "RED": "Gate red"}[v], v.lower())


def mode_badge(m):
    return badge({"shadow": "Shadow mode", "warning": "Warning mode", "relay": "Relay mode"}.get(m, m), "navy")


def pct(x, d=0):
    return "n/a" if x is None else f"{x*100:.{d}f}%"


def style_fig(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff",
                      font=dict(family="Barlow, sans-serif", color=NAVY, size=13), legend=dict(orientation="h", y=-0.2), hoverlabel=dict(font_family="Barlow"))
    fig.update_xaxes(gridcolor="#EEF2F5", zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#EEF2F5", zeroline=False, linecolor=LINE)
    return fig


def color_for(label, labels):
    if label in CLASS_COLORS:
        return CLASS_COLORS[label]
    others = [l for l in labels if l not in CLASS_COLORS]
    return EXTRA[others.index(label) % len(EXTRA)] if label in others else GREY


def read_json(p):
    return json.load(open(p, encoding="utf-8"))


def registry():
    p = os.path.join(MODELS, "registry.json")
    reg = read_json(p)["motors"] if os.path.exists(p) else []
    ref = read_json(os.path.join(MODELS, "mafaulda", "metrics.json"))
    out = [{"id": "mafaulda", "name": "MaFaulDa reference model", "verdict": ref["quality_gate"]["verdict"], "mode": "shadow",
            "relay_enabled": False, "relay_allowed": False, "dir": "mafaulda", "kind": "reference"}]
    for m in reg:
        if os.path.exists(os.path.join(MODELS, m["dir"], "metrics.json")):
            out.append({**m, "kind": "uploaded"})
    return out


@st.cache_data(show_spinner=False)
def metrics_of(d, mtime):
    return read_json(os.path.join(MODELS, d, "metrics.json"))


def M(entry):
    p = os.path.join(MODELS, entry["dir"], "metrics.json")
    return metrics_of(entry["dir"], os.path.getmtime(p))


@st.cache_resource(show_spinner=False)
def detector(d, mtime):
    return Detector(os.path.join(MODELS, d))


@st.cache_data(show_spinner=False)
def playback(d, mtime):
    det = detector(d, mtime)
    df = pd.read_csv(os.path.join(MODELS, d, "demo_windows.csv"))
    res = det.run_sequence(df, group_col="file")
    out = pd.concat([df[["file", "label"]].reset_index(drop=True), res.reset_index(drop=True)], axis=1)
    out["window"] = np.arange(len(out))
    return out


def PB(entry):
    p = os.path.join(MODELS, entry["dir"], "metrics.json")
    return playback(entry["dir"], os.path.getmtime(p))


def health_at(pb, upto):
    seg = pb.iloc[max(0, upto - 25):upto]
    if len(seg) == 0:
        return 100, "Normal"
    last = seg.norm.tail(5).mean()
    score = int(round(100 * (1 - min(1.0, seg.norm.mean()))))
    status = "Abnormal" if (last >= STOP_NORM or seg.would_stop.tail(3).any()) else "Warning" if last >= WARN_NORM else "Normal"
    return score, status


def status_badge(s):
    return badge(s, {"Normal": "green", "Warning": "yellow", "Abnormal": "red"}[s])


def alert_log(pb, stride_s):
    rows, cur = [], None
    for i, r in pb.iterrows():
        bad = r.status != "normal" or r.would_stop
        if bad and (cur is None or cur["file"] != r.file):
            if cur:
                rows.append(cur)
            cur = {"file": r.file, "first": int(r.window), "last": int(r.window), "peak": r.norm, "stop": bool(r.would_stop), "guess": r.fault_guess, "hard": r.hard_limit}
        elif bad:
            cur["last"], cur["peak"] = int(r.window), max(cur["peak"], r.norm)
            cur["stop"] = cur["stop"] or bool(r.would_stop)
            cur["guess"] = cur["guess"] or r.fault_guess
        elif cur is not None:
            rows.append(cur)
            cur = None
    if cur:
        rows.append(cur)
    out = []
    for c in rows:
        t = f"{(c['first'] - pb[pb.file == c['file']].window.min()) * stride_s:.1f} s into recording" if stride_s else f"window {c['first']}"
        out.append({"Recording": c["file"], "Starts": t, "Windows": c["last"] - c["first"] + 1, "Peak score": round(float(c["peak"]), 2),
                    "Action": "Would stop" if c["stop"] else "Would warn", "Possible fault": c["guess"] or "-", "Hard limit": c["hard"] or "-"})
    return pd.DataFrame(out)


def health_strip(pb, title=None, upto=None):
    """Anomaly score per window, coloured bands for normal / warning / stop, ribbon with the true label underneath."""
    labels = list(dict.fromkeys(pb.label))
    fig = go.Figure()
    top = max(1.6, float(pb.norm.max()) + 0.05)
    fig.add_hrect(y0=0, y1=WARN_NORM, fillcolor=GREEN, opacity=.07, line_width=0)
    fig.add_hrect(y0=WARN_NORM, y1=STOP_NORM, fillcolor=AMBER, opacity=.12, line_width=0)
    fig.add_hrect(y0=STOP_NORM, y1=top, fillcolor=RED, opacity=.10, line_width=0)
    x = pb.window.to_numpy()
    shown = pb if upto is None else pb.iloc[:upto]
    fig.add_trace(go.Scatter(x=shown.window, y=shown.norm, mode="lines", line=dict(color=NAVY, width=1.6), name="Anomaly score",
                             customdata=np.c_[shown.file, shown.label, shown.status], hovertemplate="window %{x}<br>score %{y:.2f}<br>%{customdata[0]}<br>true: %{customdata[1]}<extra></extra>"))
    bad = shown[shown.would_stop]
    if len(bad):
        fig.add_trace(go.Scatter(x=bad.window, y=bad.norm, mode="markers", marker=dict(color=RED, size=5), name="Would stop"))
    for lab in labels:
        seg = pb[pb.label == lab]
        fig.add_shape(type="rect", x0=seg.window.min() - .5, x1=seg.window.max() + .5, y0=-0.13, y1=-0.04, fillcolor=color_for(lab, labels), line_width=0)
        fig.add_annotation(x=(seg.window.min() + seg.window.max()) / 2, y=-0.085, text=lab.replace("-misalignment", " misal.") if len(labels) > 4 else lab,
                           showarrow=False, font=dict(color="#fff", size=11))
    # recording boundaries
    for f, g in pb.groupby("file", sort=False):
        fig.add_vline(x=g.window.min() - .5, line=dict(color=LINE, width=1, dash="dot"))
    fig.add_hline(y=WARN_NORM, line=dict(color=AMBER, width=1.4), annotation_text="Warning level", annotation_position="top left")
    fig.add_hline(y=STOP_NORM, line=dict(color=RED, width=1.4), annotation_text="Stop level (3 windows in a row)", annotation_position="top left")
    if upto is not None and upto < len(pb):
        fig.add_vline(x=upto - .5, line=dict(color=TEAL, width=2))
    fig.update_yaxes(range=[-0.17, top], title="Anomaly score (0 = normal baseline)")
    fig.update_xaxes(title="Window in playback (1 s windows, one every 0.2 s)" if title is None else title, range=[-1, len(pb)])
    return style_fig(fig, 400)


def nav_to(page):
    st.session_state["page"] = page


# ------------------------------------------------------------------ pages
def page_dashboard():
    hero("Motor fleet", "Health, status and alerts for every motor in one place. Warnings come early for slow faults; sudden electrical dangers are cut by hard limits, not by the model.")
    motors = registry()
    ref = motors[0]
    m = M(ref)
    s1 = m["stage1_validation"]
    st.subheader("Reference model: proof that the method works on real data")
    c = st.columns(4)
    stab = m["split_stability"]
    kpi(c[0], f"{s1['auc_normal_val_vs_all_faults']:.2f}", "Fault detection score (AUC)", f"{stab['auc_mean']:.2f} on average over 5 different splits", "good" if s1['auc_normal_val_vs_all_faults'] > .85 else "warn")
    kpi(c[1], pct(s1["false_alarm_rate_validation_normal_windows"]), "False alarms on unseen normal runs", f"{pct(stab['false_alarm_mean'])} on average over 5 splits", "warn" if s1["false_alarm_rate_validation_normal_windows"] > .1 else "good")
    kpi(c[2], sum(m["files_by_class"].values()), "Recordings used", f"{m['files_by_class']['normal']} normal, {sum(v for k,v in m['files_by_class'].items() if k!='normal')} with faults")
    kpi(c[3], f"{sum(m['windows_by_class'].values()):,}", "Windows analysed", "1 s windows, one every 0.2 s")
    left, right = st.columns([3, 2])
    with left:
        rec = s1["recall_by_fault_class_at_warning"]
        stop = s1["files_reaching_stop_by_fault_class"]
        labs = sorted(rec, key=lambda k: rec[k])
        fig = go.Figure()
        fig.add_bar(y=[l.replace("-", " ") for l in labs], x=[rec[l] * 100 for l in labs], orientation="h", name="Windows that raise a warning", marker_color=TEAL,
                    text=[f"{rec[l]*100:.0f}%" for l in labs], textposition="outside")
        fig.add_bar(y=[l.replace("-", " ") for l in labs], x=[stop[l] * 100 for l in labs], orientation="h", name="Recordings that reach stop", marker_color=NAVY,
                    text=[f"{stop[l]*100:.0f}%" for l in labs], textposition="outside")
        fig.update_layout(barmode="group", title="How much of each fault the system catches")
        fig.update_xaxes(range=[0, 115], title="Percent")
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    with right:
        st.markdown(f"""<div class="note"><b>Read this honestly.</b> Imbalance and both bearing faults are caught most of the time.
        Misalignment is the weak spot: {rec['horizontal-misalignment']*100:.0f}% (horizontal) and {rec['vertical-misalignment']*100:.0f}% (vertical) of windows.
        The system is a first-line warning for slow faults, not a detector of every fault.</div>""", unsafe_allow_html=True)
        st.caption("Measured on recordings the model never trained on. Weak classes are shown, not averaged away.")
    st.subheader("Your motors")
    uploaded = [x for x in motors if x["kind"] == "uploaded"]
    cols = st.columns(3)
    for i, e in enumerate(motors):
        with cols[i % 3]:
            mm = M(e)
            pb = PB(e)
            score, status = health_at(pb, len(pb))
            if e["kind"] == "reference":
                row = f'<div class="row"><span>Role</span><span>Reference, lab rig</span></div>'
            else:
                row = f'<div class="row"><span>Added</span><span>{mm.get("created","")[:10]}</span></div>'
            ev = alert_log(pb, mm.get("stride_seconds") or 0.2)
            last = ev.iloc[-1]["Recording"] if len(ev) else "none in playback"
            st.markdown(f"""<div class="motor"><h3>{e['name']}</h3>{gate_badge(e['verdict'])}{mode_badge(e.get('mode','shadow'))}
            <div style="height:8px"></div>{row}
            <div class="row"><span>Health score</span><b>{score} / 100</b></div>
            <div class="row"><span>Playback status</span><span>{status}</span></div>
            <div class="row"><span>Last alert</span><span>{last if len(str(last)) < 30 else str(last)[:28]+'...'}</span></div>
            <div class="row"><span>Relay</span><span>{relay_text(e)}</span></div></div>""", unsafe_allow_html=True)
            st.button("Open health page", key=f"open_{e['id']}", on_click=lambda i=e["id"]: (st.session_state.update(motor_pick=i), nav_to("Motor health")))
    if not uploaded:
        with cols[len(motors) % 3]:
            st.markdown('<div class="motor" style="border-top-color:#D5DDE3"><h3>Add your first motor</h3><p>Upload a ZIP of CSV or JSON recordings. The platform checks the data, trains a model for that motor and builds its health page.</p></div>', unsafe_allow_html=True)
            st.button("Upload motor data", key="goto_upload", on_click=nav_to, args=("Upload and train",))


def page_main_model():
    m = M(registry()[0])
    s1, s2 = m["stage1_validation"], m["stage2_classifier"]
    hero("Reference model: MaFaulDa", "A real motor fault simulator recorded at 50,000 readings per second. This model proves the method. Its weights, scaler and thresholds are never copied to another motor.")
    qp = m.get("quality_gate_production") or {}
    gl = "; ".join(f"{c['name'].lower()} ({c['value']})" for c in gaps_of(m)) or "none"
    st.markdown(f"""<div class="caution"><b>Two profiles, two verdicts.</b> The prototype profile gives this model <b>{m['quality_gate']['verdict'].lower()}</b>.
    The production profile gives <b>{qp.get('verdict', 'n/a').lower()}</b>. What production would still need: {gl}.
    The reference model is a demonstration of the method on a lab rig, so it is never armed to a relay.</div>""", unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["Fault detection (Stage 1)", "Fault naming (Stage 2)", "Thresholds", "Training data"])
    with t1:
        c = st.columns(4)
        kpi(c[0], f"{s1['auc_normal_val_vs_all_faults']:.3f}", "AUC", "1.0 = perfect, 0.5 = coin flip")
        kpi(c[1], pct(s1["false_alarm_rate_validation_normal_windows"], 1), "False alarms", f"{s1['validation_normal_windows']} unseen normal windows", "warn")
        kpi(c[2], pct(s1["false_stop_rate_validation_normal_files"]), "Normal runs wrongly stopped", "3 windows in a row above stop level")
        kpi(c[3], f"{s1['fault_windows']}", "Fault windows tested", "no fault data used for training or thresholds")
        stab = m["split_stability"]
        st.markdown(f"""<div class="note">The held-out normal set is only {m['normal_split_files']['validation']} recordings, so the numbers move when different files are held out.
        Over five different splits with the same method: AUC <b>{stab['auc_mean']:.2f} ± {stab['auc_sd']:.2f}</b>, false alarms <b>{pct(stab['false_alarm_mean'])} ± {pct(stab['false_alarm_sd'])}</b>, faults flagged <b>{pct(stab['fault_recall_mean'])} ± {pct(stab['fault_recall_sd'])}</b>.
        Quote the range, not the best split.</div>""", unsafe_allow_html=True)
        rows = []
        for k in s1["recall_by_fault_class_at_warning"]:
            rows.append({"Fault": k.replace("-", " "), "Windows flagged": pct(s1["recall_by_fault_class_at_warning"][k]),
                         "Recordings reaching stop": pct(s1["files_reaching_stop_by_fault_class"][k]), "Recordings": m["files_by_class"][k]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        prev = m["previous_reference_run"]["stage1_validation"]
        st.caption(f"An earlier run of this method reported AUC {prev['auc_normal_val_vs_all_faults']:.3f} and 0% false alarms on a different file split; this page shows the current retrain.")
        det_pb = score_distribution(m)
        st.plotly_chart(det_pb, use_container_width=True)
    with t2:
        c = st.columns(3)
        kpi(c[0], pct(s2["accuracy_held_out_files"]), "Accuracy on held-out recordings", f"{s2['test_files']} recordings", "warn")
        kpi(c[1], f"{s2['macro_f1']:.2f}", "Average F1", "balanced across classes")
        kpi(c[2], pct(s2["reference_style_random_file_split_accuracy_mean"]), "With a random file split", f"± {pct(s2['reference_style_random_file_split_accuracy_sd'])}; the earlier run reported {pct(m['previous_reference_run']['stage2_classifier']['accuracy_held_out_files'])}", "warn")
        per = s2["per_class"]
        classes = s2["classes"]
        a, b = st.columns(2)
        fig = go.Figure(go.Bar(y=[k.replace("-", " ") for k in classes], x=[per[k]["f1"] for k in classes], orientation="h", marker_color=[TEAL if per[k]["f1"] >= .75 else AMBER if per[k]["f1"] >= .5 else RED for k in classes],
                               text=[f"{per[k]['f1']:.2f}" for k in classes], textposition="outside"))
        fig.update_layout(title="F1 score per class (1.0 is perfect)")
        fig.update_xaxes(range=[0, 1.1])
        a.plotly_chart(style_fig(fig, 340), use_container_width=True)
        cm = np.array(s2["confusion_matrix"])
        cmn = cm / cm.sum(1, keepdims=True)
        lab = [k.replace("-misalignment", "").replace("-", " ") for k in classes]
        fig = go.Figure(go.Heatmap(z=cmn, x=lab, y=lab, colorscale=[[0, "#fff"], [1, NAVY]], text=np.round(cmn * 100).astype(int), texttemplate="%{text}%", showscale=False))
        fig.update_layout(title="What each fault was called (rows = truth)")
        fig.update_yaxes(autorange="reversed")
        b.plotly_chart(style_fig(fig, 340), use_container_width=True)
        weak = [k for k in classes if per[k]["f1"] < .65]
        st.markdown(f"""<div class="caution"><b>Weaknesses.</b> Fault naming is weakest for {', '.join(w.replace('-',' ') for w in weak)} (F1 below 0.65). It can only name faults it was trained on.
        The earlier 35% accuracy came from a split where speeds seen in testing were missing from training. With speeds covered in both, accuracy is {pct(s2['accuracy_held_out_files'])};
        {m['stage2_classifier']['tested_not_adopted']}</div>""", unsafe_allow_html=True)
    with t3:
        t = m["thresholds"]
        d = pd.DataFrame([["Normal baseline (median)", f"{t['baseline_raw']:.4f}", "0.00", "-"],
                          ["Warning", f"{t['warning_raw']:.4f}", f"{WARN_NORM:.2f}", "95th percentile of held-out normal calibration scores"],
                          ["Stop", f"{t['shutdown_raw']:.4f}", f"{STOP_NORM:.2f}", "99th percentile, must hold for 3 windows in a row (0.4 s)"]],
                         columns=["Level", "Raw score", "Normalised score", "How it was set"])
        st.dataframe(d, hide_index=True, use_container_width=True)
        st.write("Raw scores are the Isolation Forest output. The normalised score rescales them so every motor uses the same 0.5 (warning) and 0.9 (stop) lines, but each motor has its own raw numbers. "
                 "Fault recordings were never used to set these levels.")
    with t4:
        wc = m["windows_by_class"]
        fig = go.Figure(go.Bar(x=[k.replace("-", " ") for k in wc], y=list(wc.values()), marker_color=[color_for(k, list(wc)) for k in wc], text=list(wc.values()), textposition="outside"))
        fig.update_layout(title="Windows per class (cached features)")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
        st.write(f"**Split of the {m['files_by_class']['normal']} normal recordings:** {m['normal_split_files']['train']} train, {m['normal_split_files']['calibration']} calibration, {m['normal_split_files']['validation']} validation. Whole recordings, never single windows.")
        st.write(f"Trained with Python {m['versions']['python']}, scikit-learn {m['versions']['scikit-learn']}. Raw files are not shipped; `data/mafaulda_features.csv` holds the extracted windows. "
                 "Seven of the 47 cached features (aux_0 to aux_6) have no recoverable definition without the raw files.")


@st.cache_data(show_spinner=False)
def score_distribution(m):
    det = detector("mafaulda", os.path.getmtime(os.path.join(MODELS, "mafaulda", "metrics.json")))
    df = pd.read_csv(os.path.join(ROOT, "data", "mafaulda_features.csv"))
    from features import MAFAULDA_FEATURE_NAMES as N
    df = df.rename(columns=dict(zip([f"f{i}" for i in range(47)], N)))
    keep = df[(df.label != "normal") | df.file.isin(m["normal_split_names"]["validation"])]
    raw = det.raw_scores(keep[N].to_numpy())
    from inference import normalize
    keep = keep.assign(norm=normalize(raw, det.baseline, det.warn_raw, det.stop_raw))
    fig = go.Figure()
    for lab in ["normal"] + sorted(set(keep.label) - {"normal"}):
        fig.add_trace(go.Box(y=keep[keep.label == lab].norm, name=lab.replace("-", " "), marker_color=color_for(lab, list(keep.label.unique())), boxpoints=False))
    fig.add_hline(y=WARN_NORM, line=dict(color=AMBER, width=1.4), annotation_text="Warning level")
    fig.add_hline(y=STOP_NORM, line=dict(color=RED, width=1.4), annotation_text="Stop level")
    fig.update_layout(title="Anomaly score by class (unseen normal windows and all fault windows)", showlegend=False)
    fig.update_yaxes(title="Normalised score")
    return style_fig(fig, 380)


def sel():
    motors = registry()
    ids = [e["id"] for e in motors]
    if st.session_state.get("motor_pick") not in ids:
        st.session_state["motor_pick"] = ids[0]
    return next(x for x in motors if x["id"] == st.session_state["motor_pick"])


def set_registry(motor_id, **fields):
    p = os.path.join(MODELS, "registry.json")
    if not os.path.exists(p):
        return
    reg = read_json(p)
    for x in reg["motors"]:
        if x["id"] == motor_id:
            x.update(fields)
    json.dump(reg, open(p, "w"), indent=1)
    st.cache_data.clear()


def do_rename(motor_id, key):
    new = st.session_state.get(key, "").strip()
    if not new:
        return
    set_registry(motor_id, name=new)
    mp = os.path.join(MODELS, "motors", motor_id, "metrics.json")
    if os.path.exists(mp):
        mm = read_json(mp)
        mm["motor_name"] = new
        json.dump(mm, open(mp, "w"), indent=1)
    st.cache_data.clear()


def do_delete(motor_id):
    import shutil
    folder = os.path.abspath(os.path.join(MODELS, "motors", motor_id))
    if os.path.dirname(folder) == os.path.abspath(os.path.join(MODELS, "motors")) and os.path.isdir(folder):
        shutil.rmtree(folder)
    p = os.path.join(MODELS, "registry.json")
    reg = read_json(p)
    reg["motors"] = [x for x in reg["motors"] if x["id"] != motor_id]
    json.dump(reg, open(p, "w"), indent=1)
    st.session_state["motor_pick"] = "mafaulda"
    st.cache_data.clear(); st.cache_resource.clear()


def gaps_of(m):
    """Checks that would block a production-grade verdict."""
    g = m["quality_gate"]
    if g.get("profile") == "production":
        return [c for c in g["checks"] if c["status"] in ("warn", "fail")]
    if g.get("production_gaps"):
        return g["production_gaps"]
    qp = m.get("quality_gate_production")
    return [c for c in (qp or {}).get("checks", []) if c["status"] in ("warn", "fail")]


def production_checklist(m):
    gaps = gaps_of(m)
    if not gaps:
        st.success("This motor already meets every production check.")
        return
    st.write("These are the things a production deployment would still need. They do not block the prototype.")
    st.dataframe(pd.DataFrame([{"Check": c["name"], "Now": c["value"], "Production wants": c["rule"], "How to close it": c.get("fix") or "-"} for c in gaps]),
                 hide_index=True, use_container_width=True)


def checks_table(gate):
    icon = {"pass": "Pass", "info": "Info", "warn": "Review", "fail": "Fail"}
    st.dataframe(pd.DataFrame([{"Check": c["name"], "Result": icon.get(c["status"], c["status"]), "Value": c["value"], "Rule": c["rule"], "Detail": c["detail"]} for c in gate["checks"]]),
                 hide_index=True, use_container_width=True)


def relay_text(e):
    if e.get("relay_enabled"):
        return "armed at last export"
    return "can be armed at export" if e.get("relay_allowed") else "not available"


def page_motor():
    e = sel()
    m = M(e)
    pb = PB(e)
    stride_s = m.get("stride_seconds") or 0.2
    hero(e["name"], "Playback of recorded windows the model has not trained on. Each point is one window of sensor data.")
    st.markdown(gate_badge(e["verdict"]) + mode_badge(e.get("mode", "shadow")) + (badge("Reference only", "grey") if e["kind"] == "reference" else "")
                + badge("Relay " + relay_text(e), "teal" if e.get("relay_allowed") else "grey"), unsafe_allow_html=True)
    if e["verdict"] == "RED":
        st.markdown('<div class="caution"><b>Draft page, not reliable.</b> The quality gate failed. Nothing here should be used to make decisions.</div>', unsafe_allow_html=True)
    t_over, t_play, t_perf, t_rep, t_exp = st.tabs(["Overview", "Playback", "Performance", "Report", "Export"])
    t = m["thresholds"]
    s1 = m["stage1_validation"]
    with t_over:
        score, status = health_at(pb, len(pb))
        c = st.columns(4)
        kpi(c[0], f"{score}", "Health score (out of 100)", "end of playback", "good" if score >= 65 else "warn" if score >= 40 else "bad")
        kpi(c[1], status, "Status at end of playback", "", {"Normal": "good", "Warning": "warn", "Abnormal": "bad"}[status])
        kpi(c[2], f"{t['warning_raw']:.3f}", "Warning level (raw)", "95th percentile of normal")
        kpi(c[3], f"{t['shutdown_raw']:.3f}", "Stop level (raw)", f"{t['consecutive_windows']} windows in a row")
        traffic_light(m["quality_gate"])
        a, b = st.columns([3, 2])
        with a:
            ws = m.get("warnings", [])
            issues = [x for x in m["quality_gate"]["checks"] if x["status"] in ("warn", "fail")]
            if ws or issues:
                st.subheader("Open points")
                for w in ws:
                    st.markdown(f'<div class="caution">{w}</div>', unsafe_allow_html=True)
                for x in issues:
                    st.markdown(f'<div class="caution"><b>{x["name"]}:</b> {x["detail"]} <i>{x["value"]}</i></div>', unsafe_allow_html=True)
            with st.expander("Production checklist"):
                production_checklist(m)
        with b:
            st.subheader("Mode")
            if e["kind"] == "uploaded":
                modes = ["shadow", "warning"] + (["relay"] if e.get("relay_allowed") else [])
                cur = e.get("mode", "shadow")
                new = st.selectbox("Operating mode", modes, index=modes.index(cur) if cur in modes else 0, key=f"mode_{e['id']}",
                                   format_func=lambda x: {"shadow": "Shadow: predict and log only", "warning": "Warning: alert a person, who decides", "relay": "Relay: cut power after confirmation"}[x])
                if new == "relay":
                    st.checkbox("Shadow exit criteria met and a person approved relay mode", key="exit_ok")
                if new != cur and st.button("Save mode"):
                    if new == "relay" and not st.session_state.get("exit_ok"):
                        st.error("Confirm the shadow exit criteria first.")
                    else:
                        set_registry(e["id"], mode=new)
                        st.rerun()
                if not e.get("relay_allowed"):
                    st.caption("Relay mode is unavailable: the quality gate is red.")
                with st.expander("Rename or delete this motor"):
                    st.text_input("New name", value=e["name"], key=f"rn_{e['id']}")
                    st.button("Rename", key=f"rnb_{e['id']}", on_click=do_rename, args=(e["id"], f"rn_{e['id']}"))
                    sure = st.checkbox("Yes, delete this motor and its model files", key=f"del_ok_{e['id']}")
                    st.button("Delete motor", key=f"delb_{e['id']}", disabled=not sure, on_click=do_delete, args=(e["id"],))
            else:
                st.write("Shadow mode only. The reference model is never connected to a relay.")
    with t_play:
        upto = st.slider("Play up to window", 1, len(pb), len(pb), help="Move left to see the motor as it looked earlier in the playback.")
        score, status = health_at(pb, upto)
        c = st.columns(2)
        kpi(c[0], f"{score}", "Health score", f"at window {upto}", "good" if score >= 65 else "warn" if score >= 40 else "bad")
        kpi(c[1], status, "Status", "", {"Normal": "good", "Warning": "warn", "Abnormal": "bad"}[status])
        st.plotly_chart(health_strip(pb, upto=upto), use_container_width=True)
        st.caption("Coloured ribbon: what the recording really was. The line is the model's score. Green, amber and red bands are the normal, warning and stop zones.")
        st.subheader("Alert log")
        log = alert_log(pb.iloc[:upto], stride_s)
        if len(log):
            st.dataframe(log, hide_index=True, use_container_width=True)
        else:
            st.info("No alerts so far in this playback. Move the slider right to play the fault recordings.")
    with t_perf:
        mc = st.columns(4)
        kpi(mc[0], "n/a" if s1["auc_normal_val_vs_all_faults"] is None else f"{s1['auc_normal_val_vs_all_faults']:.3f}", "AUC", "held-out recordings")
        kpi(mc[1], pct(s1["false_alarm_rate_validation_normal_windows"], 1), "False alarms", "held-out normal windows")
        kpi(mc[2], pct(s1["false_stop_rate_validation_normal_files"]), "Normal runs stopped", "3 windows in a row")
        s2 = m.get("stage2_classifier")
        kpi(mc[3], pct(s2["accuracy_held_out_files"]) if s2 else "n/a", "Fault naming accuracy", "needs 3+ recordings per fault")
        if s1["recall_by_fault_class_at_warning"]:
            st.dataframe(pd.DataFrame([{"Fault": k, "Windows flagged": pct(v), "Recordings reaching stop": pct(s1["files_reaching_stop_by_fault_class"][k])}
                                       for k, v in s1["recall_by_fault_class_at_warning"].items()]), hide_index=True, use_container_width=True)
        with st.expander("Baseline: what normal looks like for this motor"):
            d = pd.DataFrame([{"Feature": k, "Normal mean": round(v["mean"], 4), "Normal spread (std)": round(v["std"], 4)} for k, v in m["baseline_stats"].items()])
            st.dataframe(d, hide_index=True, use_container_width=True, height=300)
    with t_rep:
        rp = os.path.join(MODELS, e["dir"], "report.json")
        if os.path.exists(rp):
            render_report(read_json(rp))
        else:
            st.info("The reference model's method and numbers are on the Reference model page.")
        checks_table(m["quality_gate"])
    with t_exp:
        st.write("Build the Jetson bundle for this motor, choose whether the relay is armed, and see the exact shutdown rules.")
        st.button("Go to Jetson export", on_click=nav_to, args=("Jetson export",))


def _group_of(name):
    for s in ("mean", "std", "rms", "max", "kurt", "crest"):
        if name.endswith("_" + s):
            return name[: -len(s) - 1], s
    return None, None


def page_simulator():
    hero("Simulator", "Type in sensor readings and see what the trained model of the selected motor would say. Hard safety limits are checked first.")
    e = sel()
    m = M(e)
    mt = os.path.getmtime(os.path.join(MODELS, e["dir"], "metrics.json"))
    det = detector(e["dir"], mt)
    bs = m["baseline_stats"]
    feats = det.features
    groups = {}
    for f in feats:
        g, s = _group_of(f)
        if g:
            groups.setdefault(g, {})[s] = f
    operating = ("amps", "rpm", "temperature", "mic", "hall", "tach")
    key_pref = lambda g: ("mean", "rms", "max", "std") if g in operating else ("rms", "std", "max", "mean")
    keys = {}
    for g, d in groups.items():
        k = next((s for s in key_pref(g) if s in d), None)
        if k and bs.get(d[k], {}).get("std") is not None:
            keys[g] = (k, d[k])
    st.markdown(f'<div class="note">This runs the real model of <b>{e["name"]}</b> on one window. Sensors you do not change stay at their normal average. '
                'Changing a sensor scales its spread, peak and level together, the way a real change would. One window alone never stops the motor: the model needs '
                f'{det.consecutive} abnormal windows in a row. Hard limits act at once.</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    vals = {}
    for i, (g, (s, f)) in enumerate(keys.items()):
        mu = bs[f]["mean"]
        vals[g] = cols[i % 4].number_input(f"{g.replace('_', ' ')} ({s})", value=float(mu), format="%.4f", key=f"sim_{e['id']}_{g}",
                                          help=f"Normal average {mu:.4g}, spread {bs[f]['std']:.3g}")
    row = {f: float(bs[f]["mean"]) for f in feats}
    zs = {}
    for g, v in vals.items():
        s, f = keys[g]
        mu, sd = bs[f]["mean"], max(bs[f]["std"], 1e-9)
        zs[g] = (v - mu) / sd
        r = v / mu if abs(mu) > 1e-12 else 1.0
        for stat, name in groups[g].items():
            if stat in ("kurt", "crest"):
                continue
            if g in operating or stat in ("std", "rms", "max"):
                row[name] = row[name] * r
    for g, ex in (("amps", ("amps_max", "amps_mean")), ("rpm", ("rpm_mean",)), ("temperature", ("temperature_max",))):
        if g in vals:
            for n in ex:
                row[n] = row.get(n, vals[g]) if n in feats else vals[g]
    hl = det.hard
    with st.expander("Hard safety limits for this motor (Layer 1)", expanded=False):
        st.write({k: v for k, v in hl.items() if v is not None} or "None were set for this motor.")
    hard = det.hard_limit(row)
    res = det.score_row(row)
    level = 2 if (hard or res["status"] == "abnormal") else 1 if res["status"] == "warning" else 0
    name = ["Normal", "Warning", "Abnormal"][level]
    head = {0: "The model sees nothing unusual in these readings.", 1: "Readings are drifting away from normal. Plan an inspection.",
            2: ("Hard limit reached: the motor is stopped at once." if hard else "Far outside normal. It stops if this repeats for "
                f"{det.consecutive} windows in a row.")}[level]
    st.markdown(f'<div class="light l-{["green", "yellow", "red"][level]}"><h2>{name}{" (hard limit)" if hard else ""}</h2><p>{head}</p></div>', unsafe_allow_html=True)
    c = st.columns(3)
    kpi(c[0], f"{res['norm']:.2f}", "Model score", f"warning {WARN_NORM}, stop {STOP_NORM}", "good" if res["norm"] < WARN_NORM else "warn" if res["norm"] < STOP_NORM else "bad")
    kpi(c[1], res["fault_guess"] or "-", "Possible fault", "only when above warning")
    kpi(c[2], "reached" if hard else "none", "Hard limit", hard)
    if zs:
        worst = max(abs(z) for z in zs.values())
        fig = go.Figure(go.Bar(y=[g.replace("_", " ") for g in zs], x=[abs(z) for z in zs.values()], orientation="h",
                               marker_color=[RED if abs(z) > 5 else AMBER if abs(z) > 3 else TEAL for z in zs.values()]))
        fig.update_layout(title="Distance of each input from its normal average (in normal spreads)")
        fig.update_xaxes(range=[0, max(6, worst + 1)])
        st.plotly_chart(style_fig(fig, 60 + 36 * len(zs) + 120), use_container_width=True)


def render_report(rep):
    for s in rep["steps"]:
        tag = f" ({s['verdict'].lower()})" if s.get("verdict") else ""
        with st.expander(f"{s['n']}. {s['title']}{tag}", expanded=s["n"] == 10):
            for l in s["lines"]:
                st.write("- " + l)
            for t in s.get("tables", []):
                st.dataframe(pd.DataFrame(t["rows"], columns=t["columns"]), hide_index=True, use_container_width=True)
            for f in s.get("fixes", []):
                st.markdown(f'<div class="caution"><b>Fix:</b> {f}</div>', unsafe_allow_html=True)


def traffic_light(gate):
    v = gate["verdict"]
    prof = gate.get("profile", "prototype")
    head = {"GREEN": "Green: ready", "YELLOW": "Yellow: usable, with open points", "RED": "Red: not usable yet"}[v]
    relay = "The relay can be armed at export." if gate.get("relay_allowed") else "The relay cannot be armed."
    exp = "A Jetson bundle can be exported." if gate.get("export_allowed", v != "RED") else "No bundle is exported until the red checks are fixed."
    st.markdown(f'<div class="light l-{v.lower()}"><h2>{head} <span style="font-size:1rem;font-weight:500">({prof} profile)</span></h2>'
                f'<p>{" ".join(gate["reasons"])} {exp} {relay}</p></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _preview(data, name, fs):
    return TU.preview(data, name, fs_override=fs)


def page_upload():
    hero("Upload and train", "Upload a motor dataset as a ZIP of CSV or JSON files. The platform reads it, shows what it found, lets you fix labels, trains a model for this motor only, and builds its health page.")
    st.markdown('<div class="note">Put each fault in its own folder (for example <code>normal/</code>, <code>imbalance/</code>) or put the label in the file name '
                '(<code>imbalance.3.json</code>). Sensor columns are recognised by name: <code>acc_x acc_y acc_z</code>, <code>amps</code>, <code>rpm</code>, <code>temp</code>, <code>mic</code>, <code>hall</code>.</div>', unsafe_allow_html=True)
    up = st.file_uploader("Motor data (ZIP, CSV or JSON)", type=["zip", "csv", "json", "txt"])
    if up is None:
        st.info("Choose a file to begin.")
    else:
        data = up.getvalue()
        fs_over = st.session_state.get("fs_over", 0.0) or None
        with st.spinner("Reading the files"):
            try:
                pv = _preview(data, up.name, fs_over)
            except Exception as ex:
                st.error(f"Could not read this file: {ex}. Check that it holds CSV or JSON recordings with numeric sensor columns.")
                return
        st.subheader("1. What was found")
        c = st.columns(4)
        kpi(c[0], pv["n_recordings"], "Recordings", f"{len(pv['labels'])} label(s)")
        kpi(c[1], f"{pv['fs']:.6g} Hz" if pv["fs"] else "unknown", "Sampling rate", (pv["fs_method"] or "")[:70])
        kpi(c[2], len(pv["roles"]), "Sensor channels", ", ".join(pv["roles"])[:60])
        kpi(c[3], "yes" if pv["has_normal"] else "no", "Normal label found")
        if pv["rejected"]:
            with st.expander(f"{len(pv['rejected'])} file(s) skipped"):
                for r in pv["rejected"][:30]:
                    st.write("- " + str(r))
        with st.expander("How the columns were read"):
            st.dataframe(pd.DataFrame([{"Column in your file": k, "Used as": v} for k, v in pv["role_map"].items()]), hide_index=True, use_container_width=True)
            st.caption("Name your columns like the examples above so the live Jetson stream matches the training columns.")
        st.subheader("2. Check the labels")
        st.caption("Set what each label means. Choose (ignore) to leave a label out. Exactly one label should mean normal running.")
        found = [x["label"] for x in pv["labels"]]
        opts = ["(ignore)"] + sorted(set(found) | {"normal"})
        ed = st.data_editor(pd.DataFrame({"Found": found, "Recordings": [x["recordings"] for x in pv["labels"]],
                                          "Seconds": [round(x["seconds"], 1) if x["seconds"] is not None else None for x in pv["labels"]],
                                          "Use as": found}),
                            column_config={"Use as": st.column_config.SelectboxColumn("Use as", options=opts, required=True)},
                            disabled=["Found", "Recordings", "Seconds"], hide_index=True, use_container_width=True, key=f"labels_{up.name}_{up.size}")
        label_map = {f: (None if u == "(ignore)" else u) for f, u in zip(ed["Found"], ed["Use as"])}
        if "normal" not in label_map.values():
            st.markdown('<div class="caution">No label is set to <b>normal</b>. Change "Use as" to <b>normal</b> for the label that is healthy running.</div>', unsafe_allow_html=True)
        st.subheader("3. Sampling rate and profile")
        a, b = st.columns(2)
        a.number_input("Sampling rate in Hz (0 = use the detected rate)", min_value=0.0, key="fs_over", help="Only change this if the detected rate is wrong.")
        if pv["fs"] and pv["fs"] < 100:
            a.markdown(f'<div class="note">{pv["fs"]:.3g} Hz is slow. The model trains on slow features only (level, spread, peaks), with no spectrum. That is fine for a prototype.</div>', unsafe_allow_html=True)
        profile = b.radio("Quality profile", ["prototype", "production"], horizontal=True,
                          captions=["Lenient: for demos and shadow testing", "Strict: for a motor that will run unattended"], key="profile_pick")
        name = st.text_input("Motor name", placeholder="Pump 3, line B")
        with st.expander("Hard safety limits (optional)"):
            x, y = st.columns(2)
            amax = x.number_input("Amps hard limit (0 = derive from data)", min_value=0.0, value=0.0)
            tmax = y.number_input("Temperature hard limit (0 = not set)", min_value=0.0, value=0.0)
        go_ = st.button("Train this motor", disabled=not name.strip() or "normal" not in label_map.values())
        if go_:
            bar = st.progress(0.0, text="Starting")
            try:
                res = TU.run(data, up.name, name.strip(), fs_override=fs_over, hard_limits={"amps_max": amax or None, "temperature_max": tmax or None},
                             progress=lambda f, msg: bar.progress(min(1.0, f), text=msg), profile=profile, label_map=label_map)
                st.session_state["last_result"] = res
                st.cache_data.clear(); st.cache_resource.clear()
            except Exception as ex:
                bar.empty()
                st.error(f"Training stopped: {ex}.")
                return
            bar.empty()
    res = st.session_state.get("last_result")
    if not res:
        return
    st.divider()
    st.subheader("Result")
    traffic_light(res["gate"])
    if not res["ok"]:
        st.error(res["gate"]["reasons"][0])
        render_report(res["report"])
        return
    m = res["metrics"]
    s1 = m["stage1_validation"]
    c = st.columns(4)
    kpi(c[0], "n/a" if s1["auc_normal_val_vs_all_faults"] is None else f"{s1['auc_normal_val_vs_all_faults']:.2f}", "AUC on held-out recordings")
    kpi(c[1], pct(s1["false_alarm_rate_validation_normal_windows"], 1), "False alarms on held-out normal")
    kpi(c[2], f"{m['sampling_hz']:.6g} Hz" if m["sampling_hz"] else "unknown", "Sampling rate", (m["sampling_method"] or "")[:60])
    kpi(c[3], sum(m["windows_by_class"].values()), "Windows analysed")
    if res["gate"]["fixes"]:
        st.subheader("What to improve")
        for f in res["gate"]["fixes"]:
            st.markdown(f'<div class="caution">{f}</div>', unsafe_allow_html=True)
    with st.expander("Production checklist: what a production deployment would still need"):
        production_checklist(m)
    with st.expander("What happened in the background"):
        render_report(res["report"])
    a, b, _ = st.columns([1, 1, 2])
    a.button("Go to Jetson export", key="up_export", on_click=lambda: (st.session_state.update(motor_pick=res["motor_id"]), nav_to("Jetson export")))
    b.button("Open motor health page", key="up_health", on_click=lambda: (st.session_state.update(motor_pick=res["motor_id"]), nav_to("Motor health")))


def page_reports():
    hero("Training reports", "What the platform did with the data, every check it ran, and what is left before production.")
    e = sel()
    m = M(e)
    g = m["quality_gate"]
    traffic_light(g)
    st.subheader("Quality checks")
    checks_table(g)
    for f in g.get("fixes", []):
        st.markdown(f'<div class="caution">{f}</div>', unsafe_allow_html=True)
    st.subheader("Production checklist")
    production_checklist(m)
    rp = os.path.join(MODELS, e["dir"], "report.json")
    st.subheader("Training steps")
    if os.path.exists(rp):
        render_report(read_json(rp))
        mdp = os.path.join(MODELS, e["dir"], "report.md")
        if os.path.exists(mdp):
            st.download_button("Download report (Markdown)", open(mdp, "rb").read(), file_name=f"report_{e['id']}.md", mime="text/markdown")
    else:
        st.info("The reference model's training steps are described on the Reference model page.")


def _mark_export(motor_id, armed):
    set_registry(motor_id, relay_enabled=bool(armed))


def page_export():
    hero("Jetson export", "Build the bundle to copy to the Jetson Orin Nano. It starts in shadow mode and always shows the exact rules that cut the motor.")
    e = sel()
    m = M(e)
    g = m["quality_gate"]
    traffic_light(g)
    rc = read_json(os.path.join(MODELS, e["dir"], "relay_config.json"))
    a, b = st.columns(2)
    with a:
        st.subheader("Bundle contents")
        st.code(f"""jetson_bundle_{e['id']}/
  stage1.joblib        anomaly model
  {'stage2.joblib        fault-naming model' if m.get('stage2_classifier') else '(no Stage 2: too few recordings per fault)'}
  scaler.json, metrics.json, feature_config.json
  relay_config.json    armed or not, pin, hard limits
  inference.py         decision loop: --shadow, --relay, --live
  src/features.py      shared feature code
  shutdown_rules.txt   when the motor is cut
  esp32/               sensor + relay sketch (template)
  requirements-jetson.txt, README.txt""", language="text")
    with b:
        st.subheader("Shutdown rules")
        st.code(B.shutdown_rules(m, rc), language="text", wrap_lines=True)
    v = m["versions"]
    st.markdown(f'<div class="caution">Model files were trained with scikit-learn {v["scikit-learn"]} on Python {v["python"]}. Run the bundle in shadow mode on the Jetson itself before demo day. If the files will not load, retrain on the Jetson.</div>', unsafe_allow_html=True)
    if g["verdict"] == "RED":
        st.error("No bundle is exported while the gate is red.")
        for f in g["fixes"]:
            st.write("- " + f)
        return
    st.subheader("Relay")
    arm, ack, via, pin, low = False, False, "esp32", None, False
    if e["kind"] == "reference":
        st.info("The reference bundle plays cached MaFaulDa windows. It is never armed and is not for a real motor.")
    elif not g.get("relay_allowed"):
        st.info("The relay cannot be armed for this model. The bundle runs in shadow mode.")
    else:
        arm = st.checkbox("Arm the relay in this bundle", key="arm_relay")
        if arm:
            x, y, z = st.columns(3)
            via = x.selectbox("Stop path", ["esp32", "gpio"], format_func=lambda v_: {"esp32": "ESP32 opens the relay (Jetson sends a stop command)", "gpio": "Jetson GPIO pin"}[v_])
            if via == "gpio":
                pin = int(y.number_input("Jetson board pin number", min_value=1, max_value=40, value=7))
            low = z.checkbox("Relay switches when the pin is LOW (active low)")
            ack = st.checkbox("I understand the relay will cut motor power by the rules above, and I will run shadow mode first.", key="arm_ack")
    armed = bool(arm and ack)
    blocked = arm and not ack
    if blocked:
        st.caption("Tick the box above to enable the download.")
    data = B.build(os.path.join(MODELS, e["dir"]), e["id"], arm_relay=armed, gpio_pin=pin, active_low=low, relay_via=via) if not blocked else b""
    st.download_button("Download Jetson bundle" + (" (relay armed)" if armed else " (shadow only)"), data, file_name=f"jetson_bundle_{e['id']}.zip",
                       mime="application/zip", disabled=blocked, on_click=_mark_export, args=(e["id"], armed) if e["kind"] == "uploaded" else (None, False))


def page_guide():
    hero("System guide", "How the platform protects a motor, in plain words.")
    t = st.tabs(["Three layers", "Sampling and FFT", "Shadow to relay", "Quality gate", "One motor, one model", "Questions"])
    with t[0]:
        st.dataframe(pd.DataFrame([
            ["1. Hard limits", "Instant, no AI", "Amps or temperature over the limit; no rotation with high current; emergency stop", "Cuts the relay at once"],
            ["2. Anomaly detection", "Main early warning", "Learns normal only, scores every second of data; catches faults it was never shown", "Warns, then stops after 3 windows in a row"],
            ["3. Fault naming", "Extra", "Names known faults such as imbalance after layer 2 raises an alarm", "Tells maintenance where to look"]],
            columns=["Layer", "Role", "What it does", "Result"]), hide_index=True, use_container_width=True)
        st.write("The honest claim: slow faults (imbalance, misalignment, bearing wear, friction) are warned about early so repair can be planned. Sudden electrical dangers are cut instantly by layer 1. Faults with no sign in the sensors cannot be predicted.")
    with t[1]:
        st.write("**Sampling rate** is how many readings per second a sensor records. To see a vibration you need at least twice its frequency, and in practice 2.5 to 5 times. Slower recording invents false frequencies (aliasing) and the information is lost for good.")
        st.write("**FFT** turns one second of readings into how much vibration there is at each frequency. Imbalance appears once per shaft turn, misalignment often twice per turn, bearing faults at fixed multiples of the shaft speed. The platform uses FFT features only when the rate is at least 100 Hz; below that it uses slow features and says so. The rate you need depends on the motor: at least 10 times the shaft frequency (rpm / 60), and never below 500 Hz for production.")
        st.write("For a small DC motor, record vibration at 500 Hz at least, 1,000 Hz if possible. Every window is 1 second long and moves forward 0.2 seconds, so a fault is seen several times.")
    with t[2]:
        st.write("A new motor always starts in shadow mode. The system shows *would warn* and *would stop* for a period measured by criteria: tens of hours of normal running at the usual conditions, false alarms under 5 to 10%, made faults caught, no sensor dropouts, human approval and a tested manual override.")
        st.write("Relay mode needs a gate that allows it (not red for the prototype profile, green for production), you arming it at export, a high threshold, three windows in a row (0.4 s at a 0.2 s stride) and a manual reset. Three windows rejects knocks, glitches and start-up transients; slow faults develop over days, so 0.4 s of confirmation costs nothing. The numbers 0.9 and 3 are starting points that each motor validates.")
    with t[3]:
        st.write("Every upload is tested before anything is exported, and the platform never asks where the data came from. It judges the data.")
        st.dataframe(pd.DataFrame([
            ["Normal data", "20 s and 3 recordings to pass", "300 s and 5 recordings to pass"],
            ["Fault detection (AUC)", "0.70 to pass, below 0.55 fails", "0.85 to pass, below 0.70 fails"],
            ["False alarms", "under 20% passes, over 40% fails", "under 10% passes, over 20% fails"],
            ["Sampling rate, dead sensors, operating spread", "information only", "review items that make it yellow"],
            ["Relay can be armed", "unless red", "only when green"]],
            columns=["Check", "Prototype profile", "Production profile"]), hide_index=True, use_container_width=True)
        st.write("Green means every check passes, yellow means something needs review, red means a check failed. A red result exports no bundle. In both profiles the page shows what to fix, and the Training reports page lists what a production deployment would still need.")
        st.write("Training, calibration and test data are always separate recordings, never separate windows of one recording, because windows from the same recording look alike and would inflate every score.")
    with t[4]:
        st.write("The MaFaulDa model proves the method on a real rig. What carries over to your motor is the pipeline: feature definitions, training method, threshold method and quality gate. What does not carry over is any weight, scaler, absolute vibration level, threshold or sampling rate. Every motor gets its own.")
        st.write("Ten motors are ten deployments of one project: one codebase, one dashboard, ten models. Adding the eleventh motor is an upload, not a new project.")
    with t[5]:
        for q, a in [("Why detect anomalies first?", "Factories mostly run normal and labelled faults are rare. Anomaly detection learns from normal data and also catches faults nobody listed. Naming a fault is a bonus."),
                     ("Prototype or production profile?", "Prototype is lenient so you can train, test and export quickly. Production is strict and tells you what is missing before a motor runs unattended. Use prototype for demos and shadow tests."),
                     ("Does one model fit every motor?", "No. One pipeline, one model per motor."),
                     ("What if the upload is poor?", "The gate refuses a relay export, lists the failed checks and tells you what to record again.")]:
            st.markdown(f"**{q}** {a}")


# ------------------------------------------------------------------ navigation
PAGES = {"Fleet": page_dashboard, "Motor health": page_motor, "Simulator": page_simulator, "Upload and train": page_upload, "Training reports": page_reports,
         "Jetson export": page_export, "Reference model": page_main_model, "System guide": page_guide}
GROUPS = {"Monitor": ["Fleet", "Motor health", "Simulator"], "Build": ["Upload and train", "Training reports"], "Deploy": ["Jetson export"], "Learn": ["Reference model", "System guide"]}
st.session_state.setdefault("page", "Fleet")
if st.session_state["page"] not in PAGES:
    st.session_state["page"] = "Fleet"
_motors = registry()
_ids = [x["id"] for x in _motors]
if st.session_state.get("motor_pick") not in _ids:
    st.session_state["motor_pick"] = _ids[0]
with st.sidebar:
    st.markdown('<div class="brand">Motor Health Platform<small>Early warning for factory motors</small></div>', unsafe_allow_html=True)
    st.write("")
    st.selectbox("Selected motor", _ids, key="motor_pick", format_func=lambda i: next(x["name"] for x in _motors if x["id"] == i))
    for grp, items in GROUPS.items():
        st.markdown(f'<div class="navgroup">{grp}</div>', unsafe_allow_html=True)
        for it in items:
            st.button(it, key=f"nav_{it}", on_click=nav_to, args=(it,), type="primary" if st.session_state["page"] == it else "secondary", use_container_width=True)
    st.write("")
    st.caption("Shadow mode is the default for every motor. The relay is only armed when you choose it at export.")
PAGES[st.session_state["page"]]()
