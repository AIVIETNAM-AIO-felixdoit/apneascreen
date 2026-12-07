"""ECG -> per-minute features for sleep apnea detection.

Pipeline for one single-lead ECG recording (100 Hz in Apnea-ECG):
  1. Clean ECG and detect R peaks (NeuroKit2).
  2. Build RR-interval series and an ECG-derived respiration (EDR) series
     from R-peak amplitudes, reject physiologically implausible beats.
  3. For every 1-minute segment, compute HRV + EDR features on the minute
     itself and on a centred 5-minute context window (apnea shows up as
     cyclic variation of heart rate at ~0.01-0.05 Hz, which needs context).
"""
from __future__ import annotations

import numpy as np
import neurokit2 as nk
from scipy.interpolate import interp1d
from scipy.signal import welch

FS_INTERP = 4.0  # Hz, resampling rate for RR / EDR series
RR_MIN, RR_MAX = 0.3, 2.0  # seconds; beats outside are treated as artefacts


def detect_beats(ecg: np.ndarray, fs: float):
    """Return R-peak times (s) and R-peak amplitudes of the cleaned ECG."""
    clean = nk.ecg_clean(ecg, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit")
    peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
    # Some recordings are inverted; amplitude sign does not matter for EDR.
    amps = clean[peaks]
    return peaks / fs, amps


def _band_power(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(np.trapezoid(p[m], f[m])) if m.sum() > 1 else 0.0


def _interp_series(t, v, t0, t1):
    grid = np.arange(t0, t1, 1.0 / FS_INTERP)
    if len(t) < 4:
        return grid, None
    f = interp1d(t, v, kind="linear", bounds_error=False, fill_value=(v[0], v[-1]))
    return grid, f(grid)


def _spectral(x):
    x = x - np.mean(x)
    nper = min(len(x), 256)
    f, p = welch(x, fs=FS_INTERP, nperseg=nper, detrend="linear")
    return f, p


FEATURE_NAMES = [
    # minute-level RR
    "rr_mean", "rr_std", "rr_rmssd", "rr_pnn50", "rr_range", "hr_mean",
    "n_beats", "artefact_frac",
    # 5-minute context RR spectrum
    "ctx_rr_std", "ctx_cvhr", "ctx_vlf", "ctx_lf", "ctx_hf", "ctx_lfhf",
    "ctx_cvhr_rel",
    # EDR (R amplitude) minute + context
    "edr_std", "edr_resp_rate", "edr_resp_power", "ctx_edr_std",
    "ctx_edr_slow", "ctx_edr_slow_rel",
    # change relative to the neighbouring minutes
    "d_rr_mean", "d_rr_std",
]


def minute_features(beat_t, amps, n_minutes: int, ctx_min: int = 2) -> np.ndarray:
    """Compute FEATURE_NAMES for each 1-minute segment. Returns (n_minutes, F)."""
    rr = np.diff(beat_t)
    rr_t = beat_t[1:]
    ok = (rr > RR_MIN) & (rr < RR_MAX)
    # also drop beats that jump >30 % from the local median (missed/extra beats)
    if ok.sum() > 10:
        med = np.median(rr[ok])
        ok &= np.abs(rr - med) < 0.6 * med + 0.0
    amp_t = beat_t
    a = (amps - np.median(amps)) / (np.std(amps) + 1e-9)

    out = np.full((n_minutes, len(FEATURE_NAMES)), np.nan)
    for i in range(n_minutes):
        t0, t1 = i * 60.0, (i + 1) * 60.0
        c0, c1 = max(0.0, (i - ctx_min) * 60.0), (i + 1 + ctx_min) * 60.0
        mi = (rr_t >= t0) & (rr_t < t1)
        mok = mi & ok
        r = rr[mok]
        n_all = int(mi.sum())
        feats = {}
        if len(r) >= 10:
            d = np.diff(r)
            feats.update(
                rr_mean=r.mean(), rr_std=r.std(), rr_rmssd=np.sqrt(np.mean(d ** 2)),
                rr_pnn50=np.mean(np.abs(d) > 0.05), rr_range=r.max() - r.min(),
                hr_mean=60.0 / r.mean(),
            )
        feats["n_beats"] = n_all
        feats["artefact_frac"] = 1.0 - (mok.sum() / n_all) if n_all else 1.0

        ci = (rr_t >= c0) & (rr_t < c1) & ok
        if ci.sum() >= 30:
            g, s = _interp_series(rr_t[ci], rr[ci], rr_t[ci][0], rr_t[ci][-1])
            if s is not None and len(s) >= 64:
                f, p = _spectral(s)
                tot = _band_power(f, p, 0.005, 0.5) + 1e-12
                cv = _band_power(f, p, 0.01, 0.05)
                lf = _band_power(f, p, 0.04, 0.15)
                hf = _band_power(f, p, 0.15, 0.4)
                feats.update(
                    ctx_rr_std=rr[ci].std(), ctx_cvhr=cv,
                    ctx_vlf=_band_power(f, p, 0.005, 0.04), ctx_lf=lf, ctx_hf=hf,
                    ctx_lfhf=lf / (hf + 1e-12), ctx_cvhr_rel=cv / tot,
                )

        ma = (amp_t >= t0) & (amp_t < t1)
        if ma.sum() >= 10:
            g, s = _interp_series(amp_t[ma], a[ma], amp_t[ma][0], amp_t[ma][-1])
            if s is not None and len(s) >= 64:
                f, p = _spectral(s)
                band = (f >= 0.1) & (f <= 0.5)
                feats.update(
                    edr_std=a[ma].std(),
                    edr_resp_rate=60.0 * f[band][np.argmax(p[band])] if band.any() else np.nan,
                    edr_resp_power=_band_power(f, p, 0.1, 0.5),
                )
        ca = (amp_t >= c0) & (amp_t < c1)
        if ca.sum() >= 30:
            g, s = _interp_series(amp_t[ca], a[ca], amp_t[ca][0], amp_t[ca][-1])
            if s is not None and len(s) >= 64:
                f, p = _spectral(s)
                tot = _band_power(f, p, 0.005, 0.5) + 1e-12
                slow = _band_power(f, p, 0.01, 0.05)
                feats.update(ctx_edr_std=a[ca].std(), ctx_edr_slow=slow,
                             ctx_edr_slow_rel=slow / tot)
        for k, v in feats.items():
            out[i, FEATURE_NAMES.index(k)] = v

    # deltas vs. neighbouring minutes
    j_mean, j_std = FEATURE_NAMES.index("rr_mean"), FEATURE_NAMES.index("rr_std")
    for j, name in ((j_mean, "d_rr_mean"), (j_std, "d_rr_std")):
        col = out[:, j]
        nb = np.nanmean(np.vstack([np.roll(col, 1), np.roll(col, -1)]), axis=0)
        out[:, FEATURE_NAMES.index(name)] = col - nb
    return out


def record_features(ecg: np.ndarray, fs: float, n_minutes: int | None = None):
    beat_t, amps = detect_beats(ecg, fs)
    if n_minutes is None:
        n_minutes = int(len(ecg) // (60 * fs))
    return minute_features(beat_t, amps, n_minutes), beat_t, amps
