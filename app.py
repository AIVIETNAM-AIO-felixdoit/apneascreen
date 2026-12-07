"""ApneaScreen - Streamlit demo.

Run: streamlit run app.py
"""
import io
import json
import sys
import tempfile
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import wfdb

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from features import record_features  # noqa: E402

st.set_page_config(page_title="ApneaScreen", page_icon="docs/logo.png", layout="wide")

SAMPLES = {
    "Night x02 - new patient, sleep-lab AHI 37.7 (severe)": "x02",
    "Night x27 - sleep-lab AHI 75.0 (severe)": "x27",
    "Night x35 - sleep-lab AHI 0 (normal)": "x35",
    "Night x14 - known failure case, sleep-lab AHI 79.5": "x14",
}
SEV = [(5, "Normal", "#2E7D32"), (15, "Mild", "#F9A825"), (30, "Moderate", "#EF6C00"), (1e9, "Severe", "#C62828")]


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models/apnea_model.joblib")


@st.cache_data(show_spinner=False)
def analyse(ecg: np.ndarray, fs: float, n_minutes: int):
    bundle = load_model()
    X, beat_t, _ = record_features(ecg, fs, n_minutes)
    df = pd.DataFrame(X, columns=bundle["features"])
    p = bundle["model"].predict_proba(df)[:, 1]
    p = pd.Series(p).rolling(3, center=True, min_periods=1).mean().values
    apnea = p >= bundle["threshold"]
    amh = 60 * apnea.mean()
    a, b = bundle["calib"]
    ahi = max(0.0, a * amh + b)
    rr = np.diff(beat_t)
    hr = pd.DataFrame({"t_min": beat_t[1:] / 60, "hr": 60 / rr})
    hr = hr[(hr.hr > 30) & (hr.hr < 200)]
    return p, apnea, amh, ahi, hr, df["artefact_frac"].values


def severity(ahi):
    for lim, name, col in SEV:
        if ahi < lim:
            return name, col


# ---------------------------------------------------------------- layout
c1, c2 = st.columns([1, 6])
with c1:
    if (ROOT / "docs/logo.png").exists():
        st.image(str(ROOT / "docs/logo.png"), width=96)
with c2:
    st.title("ApneaScreen")
    st.markdown("**Overnight sleep-apnea screening from a single-lead ECG.** "
                "Estimates the apnea-hypopnea index (AHI, events/hour) that normally needs a full sleep-lab study.")

tab_run, tab_eval, tab_about = st.tabs(["Analyse a night", "How accurate is it?", "Limitations & safety"])

with tab_run:
    src = st.radio("ECG source", ["Demo night from the held-out test set", "Upload my own WFDB record (.hea + .dat)"],
                   horizontal=True)
    ecg = fs = None; ref = None; n_minutes = None
    if src.startswith("Demo"):
        choice = st.selectbox("Choose a night", list(SAMPLES))
        rec = SAMPLES[choice]
        r = wfdb.rdrecord(str(ROOT / "samples" / rec))
        ecg, fs = r.p_signal[:, 0], r.fs
        ann = wfdb.rdann(str(ROOT / "samples" / rec), "apn")
        ref = np.array([s == "A" for s in ann.symbol])
        n_minutes = len(ref)
        meta = json.loads((ROOT / "samples/reference.json").read_text())[rec]
    else:
        files = st.file_uploader("Upload the .hea and .dat files of one record (single ECG lead, >= 100 Hz)",
                                 accept_multiple_files=True)
        if files and len(files) >= 2:
            tmp = Path(tempfile.mkdtemp())
            for f in files:
                (tmp / f.name).write_bytes(f.getbuffer())
            hea = [f for f in files if f.name.endswith(".hea")]
            if hea:
                r = wfdb.rdrecord(str(tmp / hea[0].name[:-4]))
                ecg, fs = r.p_signal[:, 0], r.fs
                n_minutes = int(len(ecg) // (60 * fs))
        meta = None

    if ecg is not None:
        with st.spinner("Detecting heartbeats and scoring every minute of the night..."):
            p, apnea, amh, ahi, hr, art = analyse(ecg, fs, n_minutes)
        name, col = severity(ahi)
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f"<div style='font-size:0.9rem;color:#666'>Estimated AHI</div>"
                    f"<div style='font-size:2.6rem;font-weight:700;color:{col}'>{ahi:.0f} <span style='font-size:1rem'>events/h</span></div>",
                    unsafe_allow_html=True)
        m2.markdown(f"<div style='font-size:0.9rem;color:#666'>Screening result</div>"
                    f"<div style='font-size:2.2rem;font-weight:700;color:{col}'>{name}</div>", unsafe_allow_html=True)
        m3.metric("Minutes flagged as apnea", f"{apnea.sum()} / {len(apnea)}", f"{amh:.0f} min per hour", delta_color="off")
        if meta:
            m4.metric("Sleep-lab reference AHI", f"{meta['AHI']:.1f}", f"error {ahi - meta['AHI']:+.1f} events/h", delta_color="off")
        else:
            m4.metric("Signal quality", f"{100 * (1 - np.nanmean(art)):.0f}% clean beats")

        st.subheader("Night timeline")
        tl = pd.DataFrame({"minute": np.arange(len(p)), "hour": np.arange(len(p)) / 60, "probability": p,
                           "flag": np.where(apnea, "apnea", "normal")})
        base = alt.Chart(tl).encode(x=alt.X("hour:Q", title="Hours since start of recording"))
        prob = base.mark_area(opacity=0.35, color="#C62828").encode(
            y=alt.Y("probability:Q", title="Apnea probability", scale=alt.Scale(domain=[0, 1])))
        layers = [prob]
        thr = load_model()["threshold"]
        layers.append(alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q"))
        st.altair_chart(alt.layer(*layers).properties(height=180), width='stretch')
        strips = [tl.assign(row="Model", val=tl.flag)]
        if ref is not None:
            strips.append(tl.assign(row="Sleep-lab reference", val=np.where(ref[:len(tl)], "apnea", "normal")))
        sdf = pd.concat(strips)
        st.altair_chart(alt.Chart(sdf).mark_rect().encode(
            x=alt.X("minute:Q", title="Minute", bin=alt.Bin(step=1)),
            y=alt.Y("row:N", title=None),
            color=alt.Color("val:N", scale=alt.Scale(domain=["apnea", "normal"], range=["#C62828", "#E0E0E0"]),
                            legend=alt.Legend(title=None, orient="top"))).properties(height=90),
            width='stretch')
        if ref is not None:
            agree = (ref[:len(apnea)] == apnea).mean()
            st.caption(f"Minute-by-minute agreement with the expert annotation for this night: {100 * agree:.1f}%")

        st.subheader("What the model sees")
        cA, cB = st.columns(2)
        with cA:
            peak = int(np.argmax(pd.Series(p).rolling(5, center=True, min_periods=1).mean().values))
            lo = max(0, peak - 5)
            w = hr[(hr.t_min >= lo) & (hr.t_min < lo + 10)]
            st.altair_chart(alt.Chart(w).mark_line(color="#1565C0").encode(
                x=alt.X("t_min:Q", title="Minute", scale=alt.Scale(zero=False)),
                y=alt.Y("hr:Q", title="Heart rate (bpm)", scale=alt.Scale(zero=False))).properties(
                title="Heart rate around the most apnea-like 10 minutes", height=220), width='stretch')
            st.caption("Apnea causes cyclic slowing and speeding of the heart (every 30-90 s) and changes in breathing "
                       "that modulate the ECG amplitude. The model measures both.")
        with cB:
            s0 = int(lo * 60 * fs)
            seg = ecg[s0:s0 + int(10 * fs)]
            st.altair_chart(alt.Chart(pd.DataFrame({"s": np.arange(len(seg)) / fs, "mV": seg})).mark_line(
                color="#424242", strokeWidth=1).encode(x=alt.X("s:Q", title="Seconds"), y=alt.Y("mV:Q", title="ECG (mV)"))
                .properties(title="Raw ECG (10 s from the same window)", height=220), width='stretch')

        st.warning("Screening aid for research and education only. It does not diagnose sleep apnea. "
                   "Anyone with symptoms (loud snoring, witnessed pauses, daytime sleepiness) should see a clinician.")

with tab_eval:
    mpath = ROOT / "results/metrics.json"
    if mpath.exists():
        M = json.loads(mpath.read_text())
        st.markdown("Trained on the 35 official learning nights; tested **once** on the 35 held-out nights of the "
                    "PhysioNet Apnea-ECG database. 95% CIs are bootstrap over nights.")
        rows = []
        for k, v in M["models"].items():
            for s in ("all_test", "unseen_subjects"):
                b = v[s]
                rows.append({"Model": k, "Test subset": f"{s.replace('_', ' ')} (n={b['n_records']})",
                             "Minute accuracy": f"{100 * b['minute']['accuracy']:.1f}%",
                             "Sensitivity": f"{100 * b['minute']['sensitivity']:.1f}%",
                             "Specificity": f"{100 * b['minute']['specificity']:.1f}%",
                             "AHI MAE (events/h)": f"{b['ahi']['mae']:.1f} [{b['ahi_mae_ci95'][0]:.1f}-{b['ahi_mae_ci95'][1]:.1f}]",
                             "Severity class correct": f"{100 * b['ahi']['severity_accuracy']:.0f}%"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.image(str(ROOT / "docs/figures/ahi_agreement.png"))
        st.markdown("**Worst nights** (largest AHI error):")
        st.dataframe(pd.read_csv(ROOT / "results/per_record_test.csv").head(5), hide_index=True)

with tab_about:
    st.markdown((ROOT / "docs/limitations.md").read_text() if (ROOT / "docs/limitations.md").exists() else "")
