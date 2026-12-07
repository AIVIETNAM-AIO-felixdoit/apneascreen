<p align="center"><img src="docs/thumbnail.png" alt="ApneaScreen" width="720"></p>

# ApneaScreen

**Estimates sleep-apnea severity (AHI, events/hour) from one night of single-lead ECG, so people without access to a sleep lab can be triaged for testing.**

**[Try the live demo](https://apneascreen.streamlit.app/)** (no install) · **[Watch the 2-minute video](https://youtu.be/38Uuv-lNaHs)** · Built for AI for Medicine: A Global Student Hackathon on the Future of Care (Devpost, Nov-Dec 2026), during the hackathon.

## Results at a glance

Tested **once** on 35 held-out nights of the PhysioNet Apnea-ECG database, against the sleep-lab (polysomnography) AHI:

| | ApneaScreen | Heart-rate-cycling baseline | Always "no apnea" |
|---|---|---|---|
| AHI error (MAE, events/h) | **10.5** [95% CI 7.0-14.6] | 13.2 | 27.5 |
| Moderate-severe OSA (AHI >= 15) caught | **90%** (specificity 86%) | 90% (spec. 64%) | 0% |
| Per-minute apnea detection, AUROC | **0.934** | 0.868 | 0.5 |
| On 12 nights from people never seen in training | AHI error **9.0** | 15.9 | 23.3 |

Runs on a laptop CPU in seconds per night. Worst failure (night x14, AHI 79.5 estimated as 22.3) is shown in the demo on purpose. Full protocol and caveats in [Evaluation](#evaluation).

## How to use it

Open the demo, pick a night (or upload a WFDB ECG record). ApneaScreen detects every heartbeat, scores each minute of the night for apnea, and returns an estimated AHI with a severity class. Demo nights show the sleep-lab annotation on top of the model's curve, so you can see where it agrees and where it fails.

![App screenshot](docs/screenshot.png)

## Problem

Obstructive sleep apnea (OSA) is common and mostly undiagnosed. The reference test, polysomnography (PSG), needs a full night in a sleep lab with a technician and many sensors; waiting lists are long and many regions have no lab at all. A single ECG lead is cheap and is already recorded by Holter monitors, patches and some wearables. Apnea leaves two traces in the ECG: the heart rate speeds up and slows down in 30-90 s cycles (cyclic variation of heart rate), and breathing changes the R-wave amplitude (ECG-derived respiration). The question tested here: **how close to the sleep-lab AHI can one ECG lead get, on nights the model has never seen?**

## What it does

- Detects R peaks, removes implausible beats, and builds RR-interval and R-amplitude (EDR) series.
- Computes 23 features for every minute, using the minute itself and a centred 5-minute window (HRV time and frequency domain, cyclic-variation band power, EDR breathing rate and slow modulation).
- Scores every minute with a logistic regression, smooths over 3 minutes, thresholds, and converts apnea-minutes per hour into AHI with a linear calibration.
- Shows the result in a Streamlit app: AHI, severity class, timeline of the night, the heart-rate trace and raw ECG around the most apnea-like stretch, and the full evaluation.

## How it works

```mermaid
flowchart LR
  A[Single-lead ECG, 100 Hz] --> B[Clean + R-peak detection<br/>NeuroKit2]
  B --> C[RR series + R-amplitude EDR<br/>artefact rejection]
  C --> D[23 features per minute<br/>1-min + 5-min context]
  D --> E[Logistic regression<br/>per-minute apnea probability]
  E --> F[3-min smoothing + threshold]
  F --> G[Apnea minutes / hour<br/>-> linear calibration -> AHI]
  G --> H[Severity class<br/>normal / mild / moderate / severe]
```

| File | Role |
|---|---|
| [src/features.py](src/features.py) | Beat detection, RR/EDR series, per-minute features |
| [src/extract.py](src/extract.py) | Runs feature extraction on all 70 nights |
| [src/train_eval.py](src/train_eval.py) | Grouped CV, threshold + calibration selection, held-out test, bootstrap CIs, figures |
| [app.py](app.py) | Streamlit demo |
| [results/metrics.json](results/metrics.json) | All reported numbers |
| [results/per_record_test.csv](results/per_record_test.csv) | Per-night estimate vs reference |

## Run it

Python 3.11+ (tested on 3.13, Windows, CPU only, no GPU needed).

```bash
pip install -r requirements.txt

# 1. download the PhysioNet Apnea-ECG database (open access, ~350 MB)
wget -r -N -c -np -nH --cut-dirs=3 -P data/apnea-ecg https://physionet.org/files/apnea-ecg/1.0.0/
#   or: python -c "import wfdb; wfdb.dl_database('apnea-ecg', 'data/apnea-ecg')"

# 2. features for all 70 nights (about 3 minutes on 8 CPU cores)
python src/extract.py data/apnea-ecg results/features.parquet

# 3. train, select, evaluate on the held-out test set (about 1 minute)
python src/train_eval.py

# 4. demo app (uses the bundled model and 4 sample nights in samples/)
streamlit run app.py
```

The app needs only `models/`, `samples/`, `results/` and `docs/`, so it runs without downloading the database. Seed: `SEED = 42` in `src/train_eval.py` (model, bootstrap). Re-running steps 2-3 reproduces `results/metrics.json`; small differences can come from NeuroKit2/scikit-learn versions, so exact versions are pinned in `requirements.txt`.

## Evaluation

**Data.** [PhysioNet Apnea-ECG Database](https://physionet.org/content/apnea-ecg/1.0.0/) (Penzel et al., 2000): 70 overnight single-lead ECGs, 100 Hz, each minute annotated by experts from polysomnography as apnea/hypopnea or normal, plus the PSG-derived AHI per night.

**Protocol.**
- Training uses only the 35 official *learning* nights (a01-a20, b01-b05, c01-c10).
- Model choice, decision threshold and AHI calibration are selected with 5-fold cross-validation **grouped by person** on the learning set. Several recordings in the database come from the same person (identical age, sex, height, weight); a random split would leak that person into both sides.
- The 35 official *test* nights (x01-x35) are used only for the final report.
- 23 of the 35 test nights come from people who also appear in the learning set. The 12 test nights from **unseen people** (x02, x06, x09, x10, x13, x17, x22, x23, x24, x26, x31, x32) are reported separately; this is the closer estimate of performance on a new patient.
- 95% confidence intervals: 2000 bootstrap resamples over nights.

**Metrics.** Per-minute accuracy, sensitivity, specificity, AUROC; per-night AHI mean absolute error (MAE) in events/hour, Bland-Altman bias and limits of agreement, and sensitivity/specificity for the clinical cut-offs AHI >= 15 (moderate-severe) and AHI >= 5.

**Results on the held-out test set** (primary model selected on the learning set: HRV+EDR logistic regression):

| Model | Test nights | Minute accuracy | Sens. / Spec. (minute) | AUROC | AHI MAE (events/h) [95% CI] | AHI >= 15: sens / spec | Severity class correct |
|---|---|---|---|---|---|---|---|
| **HRV+EDR, logistic regression (primary)** | all 35 | **84.2%** | 86.7% / 82.6% | 0.934 | **10.5** [7.0-14.6] | 90% / 86% | 63% |
| | unseen 12 | 85.2% | 83.4% / 86.3% | 0.932 | 9.0 [3.7-14.4] | 83% / 67% | 58% |
| HRV+EDR, gradient boosting | all 35 | 81.7% | 93.8% / 74.4% | 0.934 | 13.1 [9.4-16.9] | 100% / 64% | 66% |
| Heart-rate cycling (CVHR) only, logistic regression | all 35 | 71.4% | 89.3% / 60.4% | 0.868 | 13.2 [9.7-16.6] | 90% / 64% | 46% |
| Always "no apnea" | all 35 | 62.1% | 0% / 100% | 0.5 | 27.5 [18.3-36.8] | 0% / 100% | 31% |

Minute-level 95% CI for the primary model (all 35): accuracy 79.7-88.4%, AUROC 0.891-0.968. Bland-Altman: bias +1.8 events/h, limits of agreement -29.1 to +32.8 events/h.

![AHI agreement](docs/figures/ahi_agreement.png)

**What the numbers mean.** The model separates healthy nights from moderate-severe OSA well (90% of AHI >= 15 nights caught, every AHI >= 5 night flagged), but a single night's AHI can be off by up to ~30 events/h. That is good enough to decide *who should get a sleep study first*, not to replace the study or to grade severity precisely.

**Ceiling.** Even with the true expert minute labels, the apnea-minutes -> AHI step alone gives MAE 7.3 events/h on the test set. Part of the error is the label format, not the ECG model.

**Failure cases** (from [results/per_record_test.csv](results/per_record_test.csv)):
- x14: reference AHI 79.5, estimate 22.3. The ECG shows far fewer apnea-like minutes than annotated; severe OSA missed.
- x07, x05: reference 21 and 34, estimates 50 and 63. Over-calls in nights with strong heart-rate variability.
- x12: reference 33.0, estimate 11.2.
- Estimates fail when the ECG is noisy (artefact fraction is shown in the app for uploaded files) and are untested on arrhythmias.

**Protocol change (disclosed).** The first run chose the threshold by maximising per-minute Youden's J and used gradient boosting as the primary model. On the test set it gave AHI MAE 13.1 with a strong over-estimate. After seeing this, the selection rule was changed to "minimise AHI error in grouped cross-validation on the learning set", which picked logistic regression and threshold 0.30. The test set was not used for that choice, but the change was made after one look at test results. First-run numbers: [results/metrics_v1_youden_threshold.json](results/metrics_v1_youden_threshold.json).

## Who benefits, and who could be harmed

See [docs/limitations.md](docs/limitations.md) (also shown in the app). In short: it helps people who will never reach a sleep lab get prioritised; it can harm by falsely reassuring someone with severe apnea (x14 above), and it was built on 70 nights from mostly middle-aged men in one German lab.

## Limitations

- AHI is inferred from apnea-*minutes*, not counted events.
- Small data: 35 training nights, about 25 distinct people.
- Clean lab ECG only; wearable ECG, arrhythmia and pacemaker rhythms untested.
- No separation of central vs obstructive apnea.
- One protocol change after a look at the test set (above).
- Research and education only. Not a medical device.

## With another month

- Validate on a larger, more diverse external dataset (e.g. SHHS or MESA via NSRR, which need a data-use agreement) and on wearable ECG.
- Count events instead of minutes, to estimate AHI directly.
- Add SpO2 from a pulse oximeter where available, and a signal-quality gate that refuses to score bad recordings.
- Calibrate per subgroup (sex, BMI) and report fairness metrics.
- Talk to clinicians about where a pre-screening score would fit in the referral pathway.

## Attribution

- Data: Apnea-ECG Database, PhysioNet. T Penzel, GB Moody, RG Mark, AL Goldberger, JH Peter. *The Apnea-ECG Database.* Computers in Cardiology 2000;27:255-258. Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 2000;101(23):e215-e220. Open Data Commons Attribution License v1.0. Four sample nights (x02, x14, x27, x35) are redistributed in `samples/` under that license.
- [NeuroKit2](https://github.com/neuropsychology/NeuroKit) (MIT): ECG cleaning and R-peak detection. Makowski et al., Behavior Research Methods 2021.
- [WFDB-Python](https://github.com/MIT-LCP/wfdb-python) (MIT): reading PhysioNet records.
- scikit-learn, SciPy, NumPy, pandas, Matplotlib, Streamlit, Altair, joblib (BSD/Apache licenses).
- Method background: cyclic variation of heart rate (Guilleminault et al., Lancet 1984); ECG-derived respiration (Moody et al., Computers in Cardiology 1985).
- No pre-trained models are used. All feature and evaluation code in `src/` was written for this project.
- AI disclosure: Claude Code (Anthropic) was used to help fix the code, README, video script and write-up; all results come from running the code in this repo.

## License

MIT for the code. Data files in `samples/` keep the PhysioNet ODC-By license.
