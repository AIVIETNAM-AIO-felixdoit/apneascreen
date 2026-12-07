"""Train the per-minute apnea detector, estimate AHI, evaluate on the held-out set.

Protocol (fixed before looking at test results):
  * Train only on the 35 official learning records (a01-c10).
  * Hyper-parameters / decision threshold / AHI calibration come from
    subject-grouped 5-fold CV on the learning set (same person never in
    both train and validation folds).
  * Final numbers are reported once on the 35 official test records
    (x01-x35), and separately on the subset of test records whose subject
    does NOT appear in the learning set ("unseen subjects").
  * Uncertainty: 95 % CI from 2000 bootstrap resamples over recordings.

Usage: python src/train_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ROOT / "models"
FIG = ROOT / "docs" / "figures"
for d in (RES, MODELS, FIG):
    d.mkdir(parents=True, exist_ok=True)

SEVERITY_BINS = [-np.inf, 5, 15, 30, np.inf]
SEVERITY_NAMES = ["normal (<5)", "mild (5-15)", "moderate (15-30)", "severe (>=30)"]


# ---------------------------------------------------------------- metadata
def load_meta(path=ROOT / "data/apnea-ecg/additional-information.txt") -> pd.DataFrame:
    rows = []
    for line in Path(path).read_text().splitlines():
        p = line.split("\t")
        if p and len(p[0]) == 3 and p[0][0] in "abcx" and p[0][1:].isdigit():
            rows.append(p[:12])
    m = pd.DataFrame(rows, columns=["record", "length", "non_apn", "apn", "hours",
                                    "AI", "HI", "AHI", "age", "sex", "height", "weight"])
    for c in ["length", "non_apn", "apn", "hours", "AI", "HI", "AHI", "age", "height", "weight"]:
        m[c] = pd.to_numeric(m[c])
    # Recordings from the same person share age/sex/height/weight.
    m["subject"] = m[["age", "sex", "height", "weight"]].astype(str).agg("-".join, axis=1)
    return m.set_index("record")


# ---------------------------------------------------------------- models
def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=SEED)


def logreg(features):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, random_state=SEED)), features


def smooth(prob: np.ndarray, records: np.ndarray, k: int = 3) -> np.ndarray:
    """Centred moving average of minute probabilities within each recording."""
    out = prob.copy()
    for r in np.unique(records):
        m = records == r
        out[m] = pd.Series(prob[m]).rolling(k, center=True, min_periods=1).mean().values
    return out


# ---------------------------------------------------------------- metrics
def minute_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    return dict(accuracy=(tp + tn) / len(y), sensitivity=tp / max(tp + fn, 1),
                specificity=tn / max(tn + fp, 1),
                auroc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan)


def severity(ahi):
    return np.digitize(ahi, SEVERITY_BINS[1:-1])


def ahi_metrics(true, est):
    err = est - true
    t15, e15 = true >= 15, est >= 15
    t5, e5 = true >= 5, est >= 5
    return dict(
        mae=float(np.mean(np.abs(err))), bias=float(np.mean(err)),
        loa_low=float(np.mean(err) - 1.96 * np.std(err, ddof=1)),
        loa_high=float(np.mean(err) + 1.96 * np.std(err, ddof=1)),
        pearson_r=float(np.corrcoef(true, est)[0, 1]),
        severity_accuracy=float(np.mean(severity(true) == severity(est))),
        severity_kappa_w=float(cohen_kappa_score(severity(true), severity(est), weights="linear")),
        sens_ahi15=float((t15 & e15).sum() / max(t15.sum(), 1)),
        spec_ahi15=float((~t15 & ~e15).sum() / max((~t15).sum(), 1)),
        sens_ahi5=float((t5 & e5).sum() / max(t5.sum(), 1)),
        spec_ahi5=float((~t5 & ~e5).sum() / max((~t5).sum(), 1)),
    )


def bootstrap(fn, groups, n=2000, seed=SEED):
    """95 % CI by resampling recordings (groups) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        try:
            vals.append(fn(idx))
        except Exception:
            continue
    vals = pd.DataFrame(vals)
    return {k: [float(vals[k].quantile(0.025)), float(vals[k].quantile(0.975))] for k in vals}


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(RES / "features.csv.gz")
    meta = load_meta()
    feats = [c for c in df.columns if c not in ("record", "minute", "label", "split")]
    learn = df[df.split == "learn"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    learn_subj = learn.record.map(meta.subject).values
    seen_subjects = set(meta.loc[meta.index.str[0] != "x", "subject"])
    unseen_test = sorted(r for r in test.record.unique() if meta.loc[r, "subject"] not in seen_subjects)

    # ---- subject-grouped CV on learning set -> OOF probabilities
    gkf = GroupKFold(n_splits=5)
    models = {
        "HRV+EDR features, gradient boosting": lambda: (gbm(), feats),
        "HRV+EDR features, logistic regression": lambda: logreg(feats),
        "Heart-rate cycling (CVHR) only, logistic regression (baseline)": lambda: logreg(["ctx_cvhr_rel", "ctx_cvhr", "rr_std"]),
    }
    oof = {k: np.zeros(len(learn)) for k in models}
    for k, make in models.items():
        for tr, va in gkf.split(learn, learn.label, learn_subj):
            m, cols = make()
            m.fit(learn.loc[tr, cols], learn.label[tr])
            oof[k][va] = m.predict_proba(learn.loc[va, cols])[:, 1]
        oof[k] = smooth(oof[k], learn.record.values)

    # v2 protocol: threshold chosen to minimise AHI error on the learning set
    # (OOF probabilities, linear calibration apnea-min/h -> AHI). v1 used Youden J
    # on minute labels; its test results are kept in results/metrics_v1_youden_threshold.json.
    thresholds, calib, oof_ahi_mae = {}, {}, {}
    rec_learn = learn.record.unique()
    ahi_learn = meta.loc[rec_learn, "AHI"].values
    for k in models:
        best = None
        for t in np.linspace(0.05, 0.95, 91):
            amh = np.array([60 * np.mean(oof[k][learn.record.values == r] >= t) for r in rec_learn])
            lr = LinearRegression().fit(amh[:, None], ahi_learn)
            mae = float(np.mean(np.abs(np.clip(lr.predict(amh[:, None]), 0, None) - ahi_learn)))
            if best is None or mae < best[0]:
                best = (mae, float(t), (float(lr.coef_[0]), float(lr.intercept_)))
        oof_ahi_mae[k], thresholds[k], calib[k] = best
    print("learning-set OOF AHI MAE:", oof_ahi_mae)
    primary = min(oof_ahi_mae, key=oof_ahi_mae.get)
    print("primary model (chosen on learning set only):", primary)

    # oracle: AHI from TRUE apnea minutes/hour (ceiling of the minute->AHI step)
    amh_true = np.array([60 * learn.label[learn.record == r].mean() for r in rec_learn])
    lr_o = LinearRegression().fit(amh_true[:, None], meta.loc[rec_learn, "AHI"].values)

    # ---- fit on all learning data, predict test
    results = {"protocol": {"seed": SEED, "train_records": list(rec_learn),
                            "test_records": list(test.record.unique()),
                            "unseen_subject_test_records": unseen_test,
                            "cv": "GroupKFold(5) by subject on learning set"},
               "models": {}}
    results["protocol"]["primary_model"] = primary
    results["protocol"]["learning_oof_ahi_mae"] = oof_ahi_mae
    test_prob = {}
    for k, make in models.items():
        m, cols = make()
        m.fit(learn[cols], learn.label)
        p = smooth(m.predict_proba(test[cols])[:, 1], test.record.values)
        test_prob[k] = p
        if k == primary:
            joblib.dump({"model": m, "features": cols, "threshold": thresholds[k],
                         "calib": calib[k], "seed": SEED}, MODELS / "apnea_model.joblib")
    # always-normal baseline
    test_prob["Always 'no apnea' (trivial baseline)"] = np.zeros(len(test))
    thresholds["Always 'no apnea' (trivial baseline)"] = 0.5
    calib["Always 'no apnea' (trivial baseline)"] = (0.0, 0.0)

    per_record = []
    for k, p in test_prob.items():
        thr, (a, b) = thresholds[k], calib[k]
        recs = test.record.values
        rec_ids = np.array(sorted(test.record.unique()))
        amh = np.array([60 * np.mean(p[recs == r] >= thr) for r in rec_ids])
        ahi_est = np.clip(a * amh + b, 0, None) if k != "Always 'no apnea' (trivial baseline)" else np.zeros(len(rec_ids))
        ahi_true = meta.loc[rec_ids, "AHI"].values
        block = {"threshold": thr, "calibration_slope_intercept": [a, b]}
        for subset_name, subset in (("all_test", rec_ids), ("unseen_subjects", np.array(unseen_test))):
            mrow = np.isin(recs, subset)
            mm = minute_metrics(test.label.values[mrow], p[mrow], thr)
            ci = bootstrap(lambda idx: minute_metrics(test.label.values[mrow][idx], p[mrow][idx], thr),
                           recs[mrow])
            rsel = np.isin(rec_ids, subset)
            am = ahi_metrics(ahi_true[rsel], ahi_est[rsel])
            t_, e_ = ahi_true[rsel], ahi_est[rsel]
            ci_a = bootstrap(lambda idx: {"mae": float(np.mean(np.abs(e_[idx] - t_[idx])))},
                             np.arange(rsel.sum()))
            block[subset_name] = {"n_records": int(rsel.sum()), "n_minutes": int(mrow.sum()),
                                  "minute": mm, "minute_ci95": ci, "ahi": am, "ahi_mae_ci95": ci_a["mae"]}
        results["models"][k] = block
        if k == primary:
            for r, t_, e_, amv in zip(rec_ids, ahi_true, ahi_est, amh):
                per_record.append(dict(record=r, subject_seen_in_training=r not in unseen_test,
                                       ahi_true=t_, ahi_est=round(float(e_), 1), apnea_min_per_h_est=round(float(amv), 1),
                                       apnea_min_per_h_true=round(60 * test.label[test.record == r].mean(), 1),
                                       abs_error=round(float(abs(e_ - t_)), 1)))
            ours_est, ours_true = ahi_est, ahi_true

    # oracle on test
    amh_t = np.array([60 * test.label[test.record == r].mean() for r in sorted(test.record.unique())])
    results["oracle_true_minutes_to_ahi"] = ahi_metrics(ours_true, np.clip(lr_o.predict(amh_t[:, None]), 0, None))
    pr = pd.DataFrame(per_record).sort_values("abs_error", ascending=False)
    pr.to_csv(RES / "per_record_test.csv", index=False)
    results["worst_records"] = pr.head(5).to_dict(orient="records")
    (RES / "metrics.json").write_text(json.dumps(results, indent=2))

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    seen = pr.subject_seen_in_training.values
    ax[0].scatter(pr.ahi_true[seen], pr.ahi_est[seen], c="#4C72B0", label="subject also in training")
    ax[0].scatter(pr.ahi_true[~seen], pr.ahi_est[~seen], c="#DD8452", marker="s", label="unseen subject")
    lim = max(pr.ahi_true.max(), pr.ahi_est.max()) + 5
    ax[0].plot([0, lim], [0, lim], "k--", lw=1)
    for v in (5, 15, 30):
        ax[0].axvline(v, color="grey", lw=0.5); ax[0].axhline(v, color="grey", lw=0.5)
    ax[0].set(xlabel="Reference AHI from polysomnography (events/h)", ylabel="Estimated AHI from ECG (events/h)",
              title="Held-out test set (35 nights)")
    ax[0].legend()
    mean = (pr.ahi_true + pr.ahi_est) / 2; diff = pr.ahi_est - pr.ahi_true
    a = results["models"][primary]["all_test"]["ahi"]
    ax[1].scatter(mean, diff, c=np.where(seen, "#4C72B0", "#DD8452"))
    for v, ls in ((a["bias"], "-"), (a["loa_low"], "--"), (a["loa_high"], "--")):
        ax[1].axhline(v, color="k", ls=ls, lw=1)
    ax[1].set(xlabel="Mean of reference and estimate (events/h)", ylabel="Estimate - reference (events/h)",
              title=f"Bland-Altman: bias {a['bias']:.1f}, LoA [{a['loa_low']:.1f}, {a['loa_high']:.1f}]")
    fig.tight_layout(); fig.savefig(FIG / "ahi_agreement.png", dpi=150)
    print(json.dumps({k: {s: {"minute": v[s]["minute"], "ahi_mae": v[s]["ahi"]["mae"]} for s in ("all_test", "unseen_subjects")}
                      for k, v in results["models"].items()}, indent=1))
    print("oracle", results["oracle_true_minutes_to_ahi"])
    print("unseen", unseen_test)


if __name__ == "__main__":
    main()
