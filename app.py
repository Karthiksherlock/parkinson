import os
from pydub import AudioSegment
import io
import uuid
import json
import csv
import io
import numpy as np
import pandas as pd
import joblib
import opensmile
from flask import Flask, request, jsonify, render_template, send_file, redirect, url_for
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from werkzeug.utils import secure_filename

# ─────────────────────────────────────────────
#  App Config
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
REPORT_FOLDER = os.path.join(BASE_DIR, "reports")
MODEL_PATH    = os.path.join(BASE_DIR, "model", "xgb_is10_model3.pkl")

app.config["UPLOAD_FOLDER"]       = UPLOAD_FOLDER
app.config["REPORT_FOLDER"]       = REPORT_FOLDER
app.config["MAX_CONTENT_LENGTH"]  = 50 * 1024 * 1024          # 50 MB max upload
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "parkinsons.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# ─────────────────────────────────────────────
#  Database Model
# ─────────────────────────────────────────────
class AnalysisRecord(db.Model):
    __tablename__ = "analysis_records"

    id              = db.Column(db.Integer,  primary_key=True)
    record_id       = db.Column(db.String(64), unique=True, nullable=False)
    filename        = db.Column(db.String(256), nullable=False)
    source          = db.Column(db.String(32), nullable=False)   # "upload" or "recording"
    prediction      = db.Column(db.String(64), nullable=False)   # "Normal" or "Parkinson's Detected"
    confidence      = db.Column(db.Float,    nullable=False)
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)
    report_path     = db.Column(db.String(256), nullable=True)

    def to_dict(self):
        return {
            "record_id":   self.record_id,
            "filename":    self.filename,
            "source":      self.source,
            "prediction":  self.prediction,
            "confidence":  round(self.confidence * 100, 2),
            "created_at":  self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "report_path": self.report_path,
        }

# ─────────────────────────────────────────────
#  Load ML Model
# ─────────────────────────────────────────────
print("Loading XGBoost model…")
model = joblib.load(MODEL_PATH)
print("Model loaded.")

# ─────────────────────────────────────────────
#  Feature Engineering Helpers
# ─────────────────────────────────────────────
def clean_feature_names(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate exact cleaning from notebook."""
    df = df.copy()
    df.columns = (
        df.columns
        .str.replace(r"\[",  "_", regex=True)
        .str.replace(r"\]",  "_", regex=True)
        .str.replace(r"<",   "_", regex=True)
        .str.replace(r">",   "_", regex=True)
        .str.replace(r"\(",  "_", regex=True)
        .str.replace(r"\)",  "_", regex=True)
        .str.replace(r"\s+", "_", regex=True)
    )
    return df


def convert_to_wav(input_path: str) -> str:
    """Convert any browser audio format to proper 16kHz mono WAV using pydub."""
    output_path = input_path.rsplit(".", 1)[0] + "_converted.wav"
    try:
        # Try loading as webm/ogg first (browser recording format)
        audio = AudioSegment.from_file(input_path)
    except Exception:
        # Already a valid wav, just read it directly
        audio = AudioSegment.from_wav(input_path)

    # Standardize to 16kHz mono 16-bit — same as training data format
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    audio.export(output_path, format="wav")
    return output_path


def extract_features(wav_path: str) -> pd.DataFrame:
    converted_path = convert_to_wav(wav_path)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.IS10,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    features = smile.process_file(converted_path)
    features = clean_feature_names(features)
    features = features.fillna(features.median(numeric_only=True))

    # Get exact columns the model was trained on
    expected_cols = model.get_booster().feature_names

    # Add any missing columns with 0 (handles renamed columns like Turn_numOnsets vs Turn_onsetRate)
    for col in expected_cols:
        if col not in features.columns:
            features[col] = 0.0

    # Drop any extra columns not in model, reorder to exact match
    features = features[expected_cols]

    return features

def run_inference(features: pd.DataFrame) -> tuple[str, float]:
    """Return (label, probability) using loaded XGBoost model."""
    proba  = model.predict_proba(features)[0]          # [prob_control, prob_pd]
    pd_prob = float(proba[1])
    label  = "Parkinson's Detected" if pd_prob >= 0.5 else "Normal"
    return label, pd_prob


def save_report(record_id: str, filename: str, features: pd.DataFrame,
                prediction: str, confidence: float) -> str:
    """Save feature extraction report as CSV and return its path."""
    report_name = f"report_{record_id}.csv"
    report_path = os.path.join(REPORT_FOLDER, report_name)

    meta = pd.DataFrame([{
        "record_id":  record_id,
        "filename":   filename,
        "prediction": prediction,
        "confidence": round(confidence * 100, 2),
        "timestamp":  datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
    }])

    with open(report_path, "w", newline="") as f:
        meta.to_csv(f, index=False)
        f.write("\n# Feature Values\n")
        features.to_csv(f, index=False)

    return report_path

# ─────────────────────────────────────────────
#  Routes — Pages
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/processing.html")
def processing():
    return render_template("processing.html")

# ─────────────────────────────────────────────
#  Routes — API
# ─────────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Accepts multipart/form-data with:
      - file  : WAV audio file  (key = "file")
      - source: "upload" | "recording"
    Returns JSON with prediction result.
    """
    if "file" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["file"]
    source     = request.form.get("source", "upload")

    if audio_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save WAV to disk
    record_id = str(uuid.uuid4())
    safe_name = secure_filename(audio_file.filename) or f"{record_id}.wav"
    wav_path  = os.path.join(UPLOAD_FOLDER, f"{record_id}_{safe_name}")
    audio_file.save(wav_path)

    try:
        # Feature extraction
        features = extract_features(wav_path)

        # Inference
        prediction, confidence = run_inference(features)

        # Save report
        report_path = save_report(record_id, safe_name, features, prediction, confidence)

        # Persist to SQL database
        record = AnalysisRecord(
            record_id   = record_id,
            filename    = safe_name,
            source      = source,
            prediction  = prediction,
            confidence  = confidence,
            report_path = report_path,
        )
        db.session.add(record)
        db.session.commit()

        return jsonify({
            "record_id":  record_id,
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "report_url": f"/api/report/{record_id}",
        })

    except Exception as e:
        db.session.rollback()
        return jsonify({"error": str(e)}), 500


@app.route("/api/report/<record_id>")
def download_report(record_id):
    """Download the feature extraction CSV report for a given record."""
    record = AnalysisRecord.query.filter_by(record_id=record_id).first()
    if not record or not os.path.exists(record.report_path):
        return jsonify({"error": "Report not found"}), 404
    return send_file(
        record.report_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"parkinson_report_{record_id[:8]}.csv",
    )


@app.route("/api/records")
def list_records():
    """Return all analysis records from the database."""
    records = AnalysisRecord.query.order_by(AnalysisRecord.created_at.desc()).all()
    return jsonify([r.to_dict() for r in records])


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        print("Database tables created.")
    app.run(debug=True, host="0.0.0.0", port=5000)
