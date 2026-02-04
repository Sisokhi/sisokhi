import os
import pickle
import numpy as np
import pandas as pd
from collections import Counter

DATASET_ROOT = r"data/WESAD"
OUT_CSV = r"wesad_features.csv"

# WESAD wrist sampling rates (umum):
FS_ACC = 32
FS_BVP = 64
FS_EDA = 4
FS_TEMP = 4

WINDOW_SEC = 60
OVERLAP = 0.5

def load_pkl(p):
    with open(p, "rb") as f:
        return pickle.load(f, encoding="latin1")

def to_1d(x):
    return np.asarray(x).squeeze()

def acc_magnitude(acc_xyz):
    acc_xyz = np.asarray(acc_xyz)
    return np.linalg.norm(acc_xyz, axis=1)

def majority_vote(arr):
    c = Counter(arr.tolist())
    return c.most_common(1)[0][0]

def map_to_fatigue(label_raw):
    # WESAD label: baseline(1), stress(2), amusement(3)
    # proxy fatigue-like: stress
    return 1 if label_raw == 2 else 0

def win_iter(n, fs, win_sec, overlap):
    win = int(win_sec * fs)
    step = max(1, int(win * (1 - overlap)))
    for s in range(0, n - win + 1, step):
        yield s, s + win

def align_to_base(sig_1d, base_len):
    sig_1d = to_1d(sig_1d)
    idx = np.linspace(0, len(sig_1d) - 1, base_len).astype(int)
    return sig_1d[idx]

def main():
    rows = []
    subjects = sorted([d for d in os.listdir(DATASET_ROOT) if d.startswith("S")])

    for subj in subjects:
        pkl_path = os.path.join(DATASET_ROOT, subj, f"{subj}.pkl")
        if not os.path.exists(pkl_path):
            continue

        obj = load_pkl(pkl_path)

        # === struktur sesuai output kamu ===
        labels = np.asarray(obj["label"])
        wrist = obj["signal"]["wrist"]

        # base timeline pakai EDA (4Hz) agar ringan
        eda = to_1d(wrist["EDA"])
        base_len = len(eda)
        base_fs = FS_EDA

        # align labels ke base_len
        idx_lab = np.linspace(0, len(labels) - 1, base_len).astype(int)
        labels_base = labels[idx_lab]

        # align sinyal lain ke base_len
        temp = align_to_base(wrist["TEMP"], base_len)
        bvp = align_to_base(wrist["BVP"], base_len)

        acc = np.asarray(wrist["ACC"])          # Nx3
        accm = acc_magnitude(acc)               # N
        accm = align_to_base(accm, base_len)

        # windowing + ekstraksi fitur
        for s, e in win_iter(base_len, base_fs, WINDOW_SEC, OVERLAP):
            eda_w = eda[s:e]
            temp_w = temp[s:e]
            bvp_w = bvp[s:e]
            acc_w = accm[s:e]

            lab_raw = majority_vote(labels_base[s:e])
            lab_fat = map_to_fatigue(lab_raw)

            rows.append({
                "subject": subj,
                "eda_mean": float(np.mean(eda_w)),
                "eda_std": float(np.std(eda_w)),
                "temp_mean": float(np.mean(temp_w)),
                "temp_std": float(np.std(temp_w)),
                "bvp_mean": float(np.mean(bvp_w)),
                "bvp_std": float(np.std(bvp_w)),
                "acc_mag_mean": float(np.mean(acc_w)),
                "acc_mag_std": float(np.std(acc_w)),
                "label_raw": int(lab_raw),
                "label_fatigue": int(lab_fat)
            })

        print(f"[OK] {subj} windows extracted")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved -> {OUT_CSV}")
    print("Rows:", len(df))
    print(df["label_fatigue"].value_counts())

if __name__ == "__main__":
    main()
