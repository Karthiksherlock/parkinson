import os
import uuid
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from feature_pipeline import extract_features

app = Flask(__name__)
CORS(app)

MODEL_PATH = "xgb_is10_model3.pkl"
UPLOAD_FOLDER = "temp_uploads"
REPORT_FOLDER = "generated_reports"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

model = joblib.load(MODEL_PATH)


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_FOLDER, f"{file_id}.wav")
    file.save(file_path)

    try:
        features = extract_features(file_path)

        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict(features_array)[0]
        probability = model.predict_proba(features_array)[0][1]

        label = "Parkinson's Disease Detected" if prediction == 1 else "No Parkinson's Disease Detected"

        report_path = os.path.join(REPORT_FOLDER, f"{file_id}_report.csv")
        df = pd.DataFrame([features])
        df.to_csv(report_path, index=False)

        return jsonify({
            "prediction": label,
            "probability": float(probability),
            "report_file": f"/download/{file_id}"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/download/<file_id>", methods=["GET"])
def download_report(file_id):
    report_path = os.path.join(REPORT_FOLDER, f"{file_id}_report.csv")
    if os.path.exists(report_path):
        return send_file(report_path, as_attachment=True)
    return jsonify({"error": "File not found"}), 404


if __name__ == "__main__":
    app.run(debug=True)
