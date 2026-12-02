"""
app.py
Web UI Server for the Graduate Employability Prediction System (Random Forest)
------------------------------------------------------------------------------
Serves two high-accuracy 10k-50k models:
  1. 50K Kaggle Graduates Sample (graduates_50k_kaggle.csv -> ~90.4% accuracy)
  2. 35K University Graduates Dataset (raw_graduate_data_35k.csv -> ~92.5% accuracy)

Run with:
    python app.py
Then open:
    http://127.0.0.1:8000
"""

import json
import os
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import joblib
import pandas as pd

import train_ui_models


HOST = "127.0.0.1"
PORT = 8000

MODELS = {}
METADATA = {}


def load_resources():
    if not (
        os.path.exists("models/rf_50k_kaggle.joblib")
        and os.path.exists("models/rf_35k_uni.joblib")
        and os.path.exists("models/metadata.json")
    ):
        print("Saved models not found. Running initial training...")
        train_ui_models.main()

    print("Loading trained Random Forest models...")
    MODELS["50k_kaggle"] = joblib.load("models/rf_50k_kaggle.joblib")
    MODELS["35k_uni"] = joblib.load("models/rf_35k_uni.joblib")
    with open("models/metadata.json", "r", encoding="utf-8") as f:
        METADATA.update(json.load(f))
    print("Models loaded successfully!")


def predict_50k_kaggle(data: dict) -> dict:
    bundle = MODELS["50k_kaggle"]
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]

    edu_map = {"Diploma": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}
    lang_map = {"Basic": 1, "Intermediate": 2, "Advanced": 3, "Fluent": 4}
    rank_map = {"Low": 1, "Medium": 2, "High": 3}
    intern_map = {"No": 0, "Yes": 1}

    row = {col: 0 for col in feature_cols}
    row["GPA"] = min(4.0, max(0.0, float(data.get("GPA", 3.45))))
    row["Internship_Encoded"] = intern_map.get(data.get("Internship_Experience", "Yes"), 1)
    row["Education_Level_Encoded"] = edu_map.get(data.get("Education_Level", "Bachelor's"), 2)
    row["Language_Proficiency_Encoded"] = lang_map.get(data.get("Language_Proficiency", "Advanced"), 3)
    row["University_Ranking_Encoded"] = rank_map.get(data.get("University_Ranking", "Medium"), 2)
    row["Age"] = float(data.get("Age", 24))
    row["Years_Since_Graduation"] = float(data.get("Years_Since_Graduation", 2))

    field_col = f"Field_of_Study_{data.get('Field_of_Study', 'IT')}"
    if field_col in row:
        row[field_col] = 1

    X_input = pd.DataFrame([row], columns=feature_cols)
    proba = model.predict_proba(X_input)[0]
    pred = int(model.predict(X_input)[0])

    prob_emp = round(float(proba[1]) * 100, 1)
    prob_unemp = round(float(proba[0]) * 100, 1)

    recs = []
    if row["Language_Proficiency_Encoded"] <= 2:
        recs.append("Communication & Language Training: Language proficiency is the top predictor — enroll student in workplace communication workshops.")
    if row["GPA"] < 3.0:
        recs.append("Academic Advising: GPA is below 3.00 — provide tutoring and hands-on skill certifications.")
    if row["Internship_Encoded"] == 0:
        recs.append("Internship / OJT Placement: No internship experience recorded — connect student with partner companies before graduation.")
    if row["Education_Level_Encoded"] == 1:
        recs.append("Credential Upgrading: Recommend specialized industry certifications or bridging coursework.")
    if not recs:
        recs.append("Career Ready: High employability probability! Focus on direct employer referrals and campus recruitment.")

    risk = (
        "Low Risk (High Employability)" if prob_emp >= 70
        else ("Moderate Risk (Needs Coaching)" if prob_emp >= 45 else "High Risk (Early Intervention Needed)")
    )

    return {
        "prediction": "Employed" if pred == 1 else "Unemployed",
        "prediction_code": pred,
        "probability_employed": prob_emp,
        "probability_unemployed": prob_unemp,
        "risk_level": risk,
        "recommendations": recs
    }


def predict_35k_uni(data: dict) -> dict:
    bundle = MODELS["35k_uni"]
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]

    skill_map = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
    intern_map = {"No": 0, "Yes": 1}

    row = {col: 0 for col in feature_cols}
    row["GPA"] = min(4.0, max(1.0, float(data.get("GPA", 3.35))))
    row["Tech_Skills_Encoded"] = skill_map.get(data.get("Technical_Skills_Level", "Intermediate"), 2)
    row["Communication_Skills_Score"] = min(100.0, max(40.0, float(data.get("Communication_Skills_Score", 82))))
    row["Internship_Encoded"] = intern_map.get(data.get("Internship_Completed", "Yes"), 1)
    row["Internship_Hours"] = float(data.get("Internship_Hours", 486)) if row["Internship_Encoded"] == 1 else 0.0
    row["Certifications_Count"] = float(data.get("Certifications_Count", 2))

    deg_col = f"Degree_{data.get('Degree_Program', 'BSIT')}"
    if deg_col in row:
        row[deg_col] = 1

    X_input = pd.DataFrame([row], columns=feature_cols)
    proba = model.predict_proba(X_input)[0]
    pred = int(model.predict(X_input)[0])

    prob_emp = round(float(proba[1]) * 100, 1)
    prob_unemp = round(float(proba[0]) * 100, 1)

    recs = []
    if row["Internship_Encoded"] == 0 or row["Internship_Hours"] < 300:
        recs.append("OJT / Internship Priority: Internship hours are the #1 employability driver — ensure at least 300–500 OJT hours.")
    if row["GPA"] < 2.8:
        recs.append("Academic Support: GPA is below 2.80 — provide academic coaching and capstone mentoring.")
    if row["Tech_Skills_Encoded"] == 1:
        recs.append("Technical Upskilling: Technical skill is Beginner — enroll student in practical bootcamps and portfolio projects.")
    if row["Communication_Skills_Score"] < 75:
        recs.append("Soft Skills & Interview Prep: Communication score is below 75 — schedule mock interviews and presentation training.")
    if row["Certifications_Count"] < 1:
        recs.append("Industry Certifications: Earning 1–2 relevant certifications significantly improves graduate hireability.")
    if not recs:
        recs.append("Career Ready: Strong profile across GPA, OJT hours, and skills! Ready for campus job fairs and employer referrals.")

    risk = (
        "Low Risk (High Employability)" if prob_emp >= 70
        else ("Moderate Risk (Needs Coaching)" if prob_emp >= 45 else "High Risk (Early Intervention Needed)")
    )

    return {
        "prediction": "Employed" if pred == 1 else "Unemployed",
        "prediction_code": pred,
        "probability_employed": prob_emp,
        "probability_unemployed": prob_unemp,
        "risk_level": risk,
        "recommendations": recs
    }


class EmployabilityHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, filepath):
        if not os.path.isfile(filepath):
            self.send_error(404, "File not found")
            return
        mime, _ = mimetypes.guess_type(filepath)
        with open(filepath, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_file("ui/index.html")
        elif path == "/api/info":
            self._send_json(METADATA)
        elif path.startswith("/charts/"):
            fname = os.path.basename(path)
            if fname in ("50k_kaggle_rf_charts.png", "35k_rf_charts.png"):
                self._send_file(fname)
            else:
                self.send_error(404, "Chart not found")
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/predict":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8")
            try:
                payload = json.loads(raw)
                dataset_id = payload.get("dataset", "50k_kaggle")
                features = payload.get("features", {})
                if dataset_id == "35k_uni":
                    result = predict_35k_uni(features)
                else:
                    result = predict_50k_kaggle(features)
                self._send_json(result)
            except Exception as e:
                self._send_json({"error": str(e)}, status=400)
        else:
            self.send_error(404, "Not found")

    def log_message(self, format, *args):
        print(f"[Server] {self.address_string()} - {format % args}")


def main():
    load_resources()
    server = ThreadingHTTPServer((HOST, PORT), EmployabilityHandler)
    print("=" * 68)
    print(f"Graduate Employability Prediction System UI is running!")
    print(f"Open in your browser: http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop the server.")
    print("=" * 68)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
