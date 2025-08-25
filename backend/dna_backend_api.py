import os
import tempfile
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from quantum_dna_disease_vqc import VQC, evaluate_split

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import json

# ---------------------------
# Classical baseline
# ---------------------------
def train_baseline(X_train, y_train, X_test, y_test):
    clf = RandomForestClassifier()
    clf.fit(X_train, y_train)
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)
    return {
        "train": accuracy_score(y_train, y_pred_train),
        "test": accuracy_score(y_test, y_pred_test)
    }

# ---------------------------
# Flask app
# ---------------------------
app = Flask(__name__)
CORS(app)

MODEL_PATH = "models/vqc_params.json"
os.makedirs("models", exist_ok=True)

# ---------------------------
# CSV preprocessing
# ---------------------------
def preprocess_csv(csv_path):
    df = pd.read_csv(csv_path)
    required_cols = ["chromosome","position","ref","alt","variant_type","label"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    # Encode categorical columns
    df['ref'] = df['ref'].astype('category').cat.codes
    df['alt'] = df['alt'].astype('category').cat.codes
    df['variant_type'] = df['variant_type'].astype('category').cat.codes

    X = df[["chromosome","position","ref","alt","variant_type"]].values
    y = df["label"].values
    return X, y

# ---------------------------
# Helper: load VQC weights safely
# ---------------------------
def load_vqc_weights(vqc, path):
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r") as f:
            data = f.read().strip()
            if not data:
                return False
            weights_list = json.loads(data)
        vqc.weights = np.array(weights_list)
        return True
    except Exception:
        return False

# ---------------------------
# Prediction route
# ---------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "csv" not in request.files:
        return jsonify({"error": "No CSV uploaded"}), 400

    file = request.files["csv"]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        file.save(tmp.name)
        csv_path = tmp.name

    try:
        X, y = preprocess_csv(csv_path)

        # Simple 70/30 split
        split_idx = int(0.7*len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Train classical baseline
        baseline_metrics = train_baseline(X_train, y_train, X_test, y_test)

        # Initialize VQC
        vqc = VQC(n_features=X_train.shape[1], layers=2)

        # Load VQC weights safely
        loaded = load_vqc_weights(vqc, MODEL_PATH)
        if not loaded:
            # Train and save new weights
            vqc.fit(X_train, y_train, X_test, y_test, epochs=10)
            with open(MODEL_PATH, "w") as f:
                json.dump(vqc.weights.tolist(), f)

        # Predict using VQC
        vqc_preds = vqc.predict_proba(X_test)
        vqc_metrics = evaluate_split(y_test, vqc_preds)

        result = {"baseline": baseline_metrics, "vqc": vqc_metrics}

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(csv_path):
            os.remove(csv_path)

    return jsonify(result)

# ---------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
