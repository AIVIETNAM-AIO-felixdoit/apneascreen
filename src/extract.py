"""Extract per-minute features + labels for all 70 Apnea-ECG records.

Usage: python src/extract.py [data_dir] [out_file]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURE_NAMES, record_features  # noqa: E402

LEARN = [f"a{i:02d}" for i in range(1, 21)] + [f"b{i:02d}" for i in range(1, 6)] + [f"c{i:02d}" for i in range(1, 11)]
TEST = [f"x{i:02d}" for i in range(1, 36)]


def one(data_dir: Path, rec: str) -> pd.DataFrame:
    r = wfdb.rdrecord(str(data_dir / rec))
    ann = wfdb.rdann(str(data_dir / rec), "apn")
    labels = np.array([1 if s == "A" else 0 for s in ann.symbol])
    ecg = r.p_signal[:, 0]
    X, _, _ = record_features(ecg, r.fs, n_minutes=len(labels))
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df.insert(0, "minute", np.arange(len(labels)))
    df.insert(0, "record", rec)
    df["label"] = labels
    df["split"] = "learn" if rec in LEARN else "test"
    return df


def main():
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/apnea-ecg")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/features.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    dfs = Parallel(n_jobs=-1, verbose=5)(delayed(one)(data_dir, r) for r in LEARN + TEST)
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(out.with_suffix(".csv.gz"), index=False)
    print(df.shape, df.groupby("split").label.mean().to_dict())


if __name__ == "__main__":
    main()
