import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# ====== PATH ======
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_CSV = os.path.join(BASE_DIR, "outputs", "wesad_features.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")

# ====== LOAD DATA ======
if not os.path.exists(DATA_CSV):
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_CSV}")

df = pd.read_csv(DATA_CSV)

print("Kolom dataset:", df.columns.tolist())
print("Jumlah data:", len(df))

# ====== FEATURE & LABEL ======
feature_cols = [
    "eda_mean","eda_std",
    "temp_mean","temp_std",
    "bvp_mean","bvp_std",
    "acc_mag_mean","acc_mag_std"
]

for col in feature_cols:
    if col not in df.columns:
        raise KeyError(f"Kolom fitur tidak ditemukan: {col}")

if "label_fatigue" not in df.columns:
    raise KeyError("Kolom label_fatigue tidak ditemukan")

X = df[feature_cols].values
y = df["label_fatigue"].values

print("Distribusi label:", np.unique(y, return_counts=True))

# ====== SPLIT ======
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ====== SCALING ======
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# ====== RANDOM FOREST ======
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train_sc, y_train)
rf_pred = rf.predict(X_test_sc)

# ====== SVM ======
svm = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    class_weight="balanced",
    probability=True
)
svm.fit(X_train_sc, y_train)
svm_pred = svm.predict(X_test_sc)

# ====== EVALUATION ======
def print_eval(name, y_true, y_pred):
    print(f"\n===== {name} =====")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("F1 (macro):", f1_score(y_true, y_pred, average="macro"))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred, digits=4))

print_eval("Random Forest", y_test, rf_pred)
print_eval("SVM", y_test, svm_pred)

# ====== SAVE MODEL ======
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(rf, os.path.join(MODEL_DIR, "model_random_forest.pkl"))
joblib.dump(svm, os.path.join(MODEL_DIR, "model_svm.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("\nModel dan scaler berhasil disimpan.")
