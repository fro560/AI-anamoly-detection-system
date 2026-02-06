from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import json
from datetime import datetime

app = Flask(__name__)

# -----------------------------
# Load model artifacts
# -----------------------------

scaler = joblib.load("model/scaler.pkl")
iso_forest = joblib.load("model/isolation_forest.pkl")

# Load metadata properly (JSON)
with open("model/model_metadata.json", "r") as f:
    meta = json.load(f)

FEATURES = meta["features"]
GLOBAL_THRESHOLD = -iso_forest.offset_

# -----------------------------
# Mock user profile (Replace with DB later)
# -----------------------------
USER_PROFILE = {
    "mean_login_hour": 16,
    "known_countries": {"US", "NO", "SE"},
    "known_ips": {"81.166.160.31", "170.39.78.34"},
    "user_threshold": 0.55   # Per-user threshold
}


# -----------------------------
# Routes
# -----------------------------

@app.route("/")
def login_page():
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():

    data = request.json
    hour = int(data["login_hour"])

    # -----------------------------
    # Feature Engineering (same as training)
    # -----------------------------

    features = {
        "login_success": 0,
        "failed_login_count": 5,
        "login_interval_sec": 5,
        "is_generic_password_attempt": 1,

        "login_hour_sin": np.sin(2 * np.pi * hour / 24),
        "login_hour_cos": np.cos(2 * np.pi * hour / 24),
        "hour_deviation": abs(hour - USER_PROFILE["mean_login_hour"]),

        "new_ip_flag": int(data["ip_address"] not in USER_PROFILE["known_ips"]),
        "new_country_flag": int(data["country"] not in USER_PROFILE["known_countries"]),
        "country_frequency": 0.005
    }

    # Ensure feature order matches training
    X = pd.DataFrame([features])
    X = X[FEATURES]

    # Scale
    X_scaled = scaler.transform(X)

    # Score
    score = -iso_forest.score_samples(X_scaled)[0]

    # Use user threshold if exists, otherwise global
    threshold = USER_PROFILE.get("user_threshold", GLOBAL_THRESHOLD)

    flagged = score >= threshold

    return jsonify({
    "anomaly_score": float(round(score, 4)),
    "flagged": bool(flagged),
    "risk_level": "HIGH" if bool(flagged) else "LOW"
})



@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


if __name__ == "__main__":
    app.run(debug=True)
