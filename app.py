from flask import Flask, render_template, request
import numpy as np
import joblib
import os
import pandas as pd

app = Flask(__name__)

RF_MODEL_PATH = os.path.join("model", "model_random_forest.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")
CSV_PATH = os.path.join("outputs", "wesad_features.csv")

FEATURE_ORDER = [
    "eda_mean","eda_std",
    "temp_mean","temp_std",
    "bvp_mean","bvp_std",
    "acc_mag_mean","acc_mag_std"
]

# ---- load model saat start ----
print("[INFO] Loading model/scaler...")
rf_model = joblib.load(RF_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
print("[INFO] Model loaded OK.")

@app.route("/", methods=["GET"])
def index():
    return render_template("input.html", defaults=None, sample_meta=None)

@app.route("/sample", methods=["GET"])
def sample():
    if not os.path.exists(CSV_PATH):
        return f"CSV tidak ditemukan: {CSV_PATH}", 500

    df = pd.read_csv(CSV_PATH)

    cls = request.args.get("cls", default=None, type=int)
    if cls in [0, 1] and "label_fatigue" in df.columns:
        df = df[df["label_fatigue"] == cls]

    if len(df) == 0:
        return "Tidak ada data setelah filter.", 500

    row = df.sample(1).iloc[0]
    defaults = {feat: float(row[feat]) for feat in FEATURE_ORDER}
    meta = {
        "subject": str(row.get("subject", "")),
        "label_fatigue": int(row.get("label_fatigue", -1)) if "label_fatigue" in df.columns else None
    }
    return render_template("input.html", defaults=defaults, sample_meta=meta)

@app.route("/predict", methods=["POST"])
def predict():
    values = [float(request.form[f]) for f in FEATURE_ORDER]
    X = np.array([values], dtype=float)
    Xs = scaler.transform(X)

    pred = int(rf_model.predict(Xs)[0])
    label = "Fatigue (Kelelahan) [1]" if pred == 1 else "Non-Fatigue (Tidak Kelelahan) [0]"

    prob = None
    if hasattr(rf_model, "predict_proba"):
        prob = float(rf_model.predict_proba(Xs)[0][1])

    return render_template("result.html", prediction=label, prob=prob, details=dict(zip(FEATURE_ORDER, values)), notes=[
        "Prediksi berbasis fitur statistik (mean & std) dari sinyal wearable pada window waktu tertentu.",
        "Label Fatigue adalah proxy dari kondisi stress pada WESAD (bukan diagnosis klinis)."
    ])

if __name__ == "__main__":
    # kalau port 5000 bermasalah, ganti ke 5001
    print("[INFO] Starting Flask server...")
    app.run(debug=True, host="127.0.0.1", port=5000)
