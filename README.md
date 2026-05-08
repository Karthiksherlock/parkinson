# Voice-Based Parkinson's Disease Detection — Flask App

## Project Structure

```
parkinson_app/
│
├── app.py                        ← Flask backend (main server)
├── requirements.txt              ← Python dependencies
├── parkinsons.db                 ← SQLite database (auto-created on first run)
│
├── model/
│   └── xgb_is10_model3.pkl       ← ⚠️  Place your trained model here
│
├── templates/                    ← Flask HTML templates (served by Flask)
│   ├── index.html                ← Main upload / record page
│   └── processing.html           ← Spinner → result page
│
├── static/                       ← CSS / JS served as static files
│   ├── style.css
│   └── script.js
│
├── uploads/                      ← WAV files saved here (auto-created)
└── reports/                      ← CSV feature reports saved here (auto-created)
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your model
Copy `xgb_is10_model3.pkl` into the `model/` folder:
```
parkinson_app/model/xgb_is10_model3.pkl
```

### 3. Run Flask server
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

---

## How It Works (Full Flow)

```
User (Browser)
    │
    ├── Upload WAV  ──┐
    │                 ├──► script.js encodes audio to base64
    └── Record Audio ─┘         │
                                 ▼
                        sessionStorage (payload)
                                 │
                    navigate to /processing.html
                                 │
                    processing.html sends FormData
                                 │
                           POST /api/analyze
                                 │
                           Flask (app.py)
                           ├── Save WAV to /uploads/
                           ├── Extract IS10 features via OpenSMILE (1582 features)
                           ├── Clean feature names (exact notebook logic)
                           ├── fillna(median)
                           ├── XGBoost model.predict_proba()
                           ├── Save result + features to /reports/report_<id>.csv
                           └── Store in SQLite (analysis_records table)
                                 │
                           JSON response:
                           { prediction, confidence, report_url }
                                 │
                    processing.html displays result:
                    ✅ "Normal"  or  🔴 "Parkinson's Detected"
                    + confidence %
                    + Download Report button
```

---

## SQL Database Schema

Table: `analysis_records`

| Column      | Type    | Description                          |
|-------------|---------|--------------------------------------|
| id          | Integer | Auto-increment primary key           |
| record_id   | String  | UUID for each analysis               |
| filename    | String  | Original WAV filename                |
| source      | String  | "upload" or "recording"              |
| prediction  | String  | "Normal" or "Parkinson's Detected"   |
| confidence  | Float   | Model probability (0.0 – 1.0)        |
| created_at  | DateTime| Timestamp of analysis                |
| report_path | String  | Path to CSV feature report           |

---

## API Endpoints

| Method | Endpoint              | Description                        |
|--------|-----------------------|------------------------------------|
| GET    | /                     | Serve index.html                   |
| GET    | /processing.html      | Serve processing.html              |
| POST   | /api/analyze          | Receive WAV, run inference, return result |
| GET    | /api/report/<id>      | Download feature CSV report        |
| GET    | /api/records          | List all past analyses (JSON)      |

---

## Notes
- WAV files are stored in `/uploads/` for record-keeping.
- Feature extraction reports (CSV) are in `/reports/`.
- The SQLite database `parkinsons.db` is auto-created on first run.
- To use PostgreSQL/MySQL instead of SQLite, change `SQLALCHEMY_DATABASE_URI` in `app.py`.
