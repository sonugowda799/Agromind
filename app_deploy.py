"""
ESP32 LoRa Flask server with ML crop prediction.

Based on app_local_hostv1.py. What changed:
  * loads the trained model  crop_model.joblib  (made by the notebook)
  * soil type + pH/N/P/K are simulated per packet (same generator as the training data)
  * the model predicts the crop from: humidity, temperature, 11 land-cover %, pH, N, P, K, soil type
  * dashboard shows soil type, predicted crop and the top-3 probabilities
  * new endpoints: POST /api/predict (manual test) and GET /api/model_info

Run:   pip install flask pandas scikit-learn joblib
       python app_deploy.py
Keep crop_model.joblib in the same folder. Use the same scikit-learn version
that trained the model (see model_meta.json).
"""
from flask import Flask, request, jsonify, render_template_string
from datetime import datetime
import os
import threading
import time
import socket
import random
from collections import deque

import joblib
import pandas as pd

app = Flask(__name__)

# ============================================================
# PAYLOAD FIELD MAPPING
# Payload (13 fields):  hum, temp, then 11 land-cover percentages
#   0  humidity
#   1  temperature
#   2..12  land classes, in the order listed below
# ============================================================
LAND_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "Sealake", "background",
]
LAND_START_INDEX = 2

FIELD_MAP = {"humidity": 0, "temperature": 1}
for _i, _name in enumerate(LAND_CLASSES):
    FIELD_MAP[_name] = LAND_START_INDEX + _i

FIELD_LABELS = ["humidity", "temperature"] + LAND_CLASSES


# ============================================================
# MODEL
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crop_model.joblib")

# Column order the model was trained with (same as the notebook)
FEATURE_COLUMNS = (["humidity", "temperature"] + LAND_CLASSES +
                   ["pH", "N", "P", "K", "soil_type"])

model = None
model_error = None
try:
    model = joblib.load(MODEL_PATH)
    if hasattr(model, "feature_names_in_"):
        FEATURE_COLUMNS = list(model.feature_names_in_)
except Exception as e:                      # missing file or sklearn version mismatch
    model_error = str(e)


def model_name():
    if model is None:
        return None
    return type(model.named_steps["clf"]).__name__


def predict_crop(humidity, temperature, land, ph, n, p, k, soil_type):
    """Return {'crop', 'probability', 'top3'} or None if the model is unavailable."""
    if model is None:
        return None
    row = {"humidity": humidity, "temperature": temperature,
           "pH": ph, "N": n, "P": p, "K": k, "soil_type": soil_type}
    for c in LAND_CLASSES:
        row[c] = (land or {}).get(c) or 0.0
    X = pd.DataFrame([row])[FEATURE_COLUMNS]
    proba = model.predict_proba(X)[0]
    classes = model.named_steps["clf"].classes_
    ranked = sorted(zip(classes, proba), key=lambda t: -t[1])[:3]
    top3 = [{"crop": str(c), "probability": round(float(pr) * 100, 1)} for c, pr in ranked]
    return {"crop": top3[0]["crop"], "probability": top3[0]["probability"], "top3": top3}


# ============================================================
# SOIL SIMULATION  (same generator used to build the training data)
# ============================================================
LAND_PROFILES = {      # (pH, N, P, K) mg/kg typical for each land class
    "AnnualCrop":           (6.8,  70, 30, 150),
    "Forest":               (6.0, 110, 25, 180),
    "HerbaceousVegetation": (6.4,  75, 20, 130),
    "Highway":              (7.6,  30, 10,  95),
    "Industrial":           (7.8,  25,  8,  90),
    "Pasture":              (6.5,  90, 22, 140),
    "PermanentCrop":        (6.6,  80, 28, 170),
    "Residential":          (7.2,  45, 15, 110),
    "River":                (6.9,  60, 18, 120),
    "Sealake":              (7.5,  40, 12, 100),
    "background":           (6.8,  60, 20, 130),
}
DEFAULT_PROFILE = (6.8, 60, 20, 130)

SOIL_PROFILES = {      # (pH, N, P, K, inherent fertility)
    "Alluvial": (7.0, 100, 30, 190, "High"),
    "Loamy":    (6.7,  95, 28, 170, "High"),
    "Black":    (7.8,  60, 14, 200, "Medium"),
    "Clay":     (7.2,  70, 20, 150, "Medium"),
    "Red":      (6.2,  45, 10, 100, "Low"),
    "Laterite": (5.3,  35,  8,  80, "Low"),
    "Sandy":    (6.5,  30,  9,  70, "Low"),
}

SOIL_WEIGHTS_BY_LAND = {
    "AnnualCrop":           {"Alluvial": 3, "Black": 3, "Loamy": 2, "Red": 2},
    "Forest":               {"Laterite": 3, "Red": 2, "Loamy": 2},
    "HerbaceousVegetation": {"Loamy": 2, "Red": 2, "Sandy": 1, "Clay": 1},
    "Highway":              {"Sandy": 2, "Clay": 2, "Red": 1, "Laterite": 1},
    "Industrial":           {"Sandy": 2, "Clay": 2, "Laterite": 1},
    "Pasture":              {"Loamy": 3, "Red": 2, "Black": 1, "Clay": 1},
    "PermanentCrop":        {"Loamy": 3, "Alluvial": 2, "Red": 2, "Laterite": 1},
    "Residential":          {"Clay": 2, "Red": 2, "Loamy": 1, "Sandy": 1},
    "River":                {"Alluvial": 5, "Sandy": 1, "Clay": 1},
    "Sealake":              {"Clay": 2, "Sandy": 2, "Alluvial": 1},
    "background":           {t: 1 for t in SOIL_PROFILES},
}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def pick_soil_type(land):
    weights = {t: 0.0 for t in SOIL_PROFILES}
    for cls, pct in (land or {}).items():
        if not pct:
            continue
        for t, w in SOIL_WEIGHTS_BY_LAND.get(cls, {}).items():
            weights[t] += w * pct
    if sum(weights.values()) <= 0:
        weights = {t: 1.0 for t in SOIL_PROFILES}
    return random.choices(list(weights), weights=list(weights.values()))[0]


def synth_soil(land, soil_type):
    """Random pH, N, P, K from the land-cover mix and the soil type."""
    w = {k: v for k, v in (land or {}).items() if v}
    total = sum(w.values())
    if total <= 0:
        land_prof = DEFAULT_PROFILE
    else:
        land_prof = tuple(
            sum(LAND_PROFILES.get(k, DEFAULT_PROFILE)[i] * v for k, v in w.items()) / total
            for i in range(4))
    soil_prof = SOIL_PROFILES[soil_type][:4]
    prof = tuple(0.5 * land_prof[i] + 0.5 * soil_prof[i] for i in range(4))
    ph = round(clamp(random.gauss(prof[0], 0.25), 4.5, 9.0), 1)
    n = int(clamp(round(random.gauss(prof[1], 12)), 5, 200))
    p = int(clamp(round(random.gauss(prof[2], 4)), 2, 80))
    k = int(clamp(round(random.gauss(prof[3], 15)), 20, 300))
    return ph, n, p, k


# ============================================================
# GLOBAL DATA
# ============================================================

latest_data = {
    "lora_payload": "",
    "remote_temperature": None,
    "remote_humidity": None,
    "land_cover": {},
    "dominant_class": None,
    "field_labels": FIELD_LABELS,

    "local_temperature": None,
    "local_humidity": None,
    "local_soil_raw": None,
    "local_soil_percent": None,

    "rssi": None,
    "snr": None,

    # Simulated soil values (regenerated on every packet)
    "soil_type": None,
    "soil_inherent": None,
    "ph": None,
    "n": None,
    "p": None,
    "k": None,

    # ML prediction
    "crop": None,
    "model_name": None,
    "model_error": None,
    "npk_history": [],

    "received_at": "Waiting for data...",
    "received_ts": 0,
    "status": "Waiting for ESP32",
    "esp32_ip": None,
    "all_fields": []
}

data_lock = threading.Lock()
npk_history = deque(maxlen=10)   # last 10 readings
OFFLINE_TIMEOUT = 30             # seconds without a packet before showing Offline


# ============================================================
# HELPERS
# ============================================================

def parse_lora_payload(raw):
    if not raw:
        return [], {}
    fields = [f.strip() for f in raw.split(",")]
    mapped = {}
    for name, idx in FIELD_MAP.items():
        if idx is None:
            continue
        mapped[name] = fields[idx] if 0 <= idx < len(fields) else None
    return fields, mapped


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def get_local_ip():
    """Return the PC's LAN IP as seen by the network."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "unknown"


# ============================================================
# RECEIVE DATA FROM ESP32
# ============================================================

@app.route("/api/esp32", methods=["POST"])
def receive_esp32():
    try:
        received = request.get_json()
        if received is None:
            return jsonify({"status": "error", "message": "No JSON"}), 400

        print()
        print("=" * 60)
        print("DATA RECEIVED FROM ESP32  (from %s)" % request.remote_addr)
        print("=" * 60)
        print(received)

        raw_payload = received.get("lora_payload", "") or ""
        fields, mapped = parse_lora_payload(raw_payload)

        with data_lock:
            latest_data["lora_payload"] = raw_payload
            latest_data["all_fields"] = fields

            latest_data["remote_humidity"]    = to_float(mapped.get("humidity"))
            latest_data["remote_temperature"] = to_float(mapped.get("temperature"))

            land = {name: to_float(mapped.get(name)) for name in LAND_CLASSES}
            latest_data["land_cover"] = land
            valid = {k: v for k, v in land.items() if v is not None}
            if valid and max(valid.values()) > 0:
                latest_data["dominant_class"] = max(valid, key=valid.get)
            else:
                latest_data["dominant_class"] = None

            latest_data["local_temperature"]   = received.get("temperature")
            latest_data["local_humidity"]      = received.get("humidity")
            latest_data["local_soil_raw"]      = received.get("soil_raw")
            latest_data["local_soil_percent"]  = received.get("soil_percent")

            latest_data["rssi"] = received.get("rssi")
            latest_data["snr"]  = received.get("snr")

            # ---- Simulated soil type + pH/N/P/K for this packet ----
            stamp = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            soil_type = pick_soil_type(land)
            ph, n, p, k = synth_soil(land, soil_type)
            latest_data["soil_type"]    = soil_type
            latest_data["soil_inherent"] = SOIL_PROFILES[soil_type][4]
            latest_data["ph"], latest_data["n"] = ph, n
            latest_data["p"],  latest_data["k"] = p, k

            # ---- ML crop prediction ----
            hum = latest_data["remote_humidity"]
            if hum is None:
                hum = to_float(latest_data["local_humidity"])
            temp = latest_data["remote_temperature"]
            if temp is None:
                temp = to_float(latest_data["local_temperature"])
            hum = 65.0 if hum is None else hum
            temp = 28.0 if temp is None else temp

            crop = None
            try:
                crop = predict_crop(hum, temp, land, ph, n, p, k, soil_type)
            except Exception as e:
                print("Prediction error:", e)
                latest_data["model_error"] = str(e)
            latest_data["crop"] = crop
            latest_data["model_name"] = model_name()
            if model is None:
                latest_data["model_error"] = model_error

            npk_history.appendleft({
                "time": stamp, "soil_type": soil_type,
                "ph": ph, "n": n, "p": p, "k": k,
                "crop": crop["crop"] if crop else "--",
            })
            latest_data["npk_history"] = list(npk_history)

            latest_data["received_ts"] = time.time()
            latest_data["received_at"] = stamp
            latest_data["status"]      = "Online"
            latest_data["esp32_ip"]    = request.remote_addr

        print("Predicted crop:", crop["crop"] if crop else None)
        print("=" * 60)
        return jsonify({"status": "success", "fields": len(fields),
                        "crop": crop["crop"] if crop else None})

    except Exception as e:
        print("Error:", e)
        return jsonify({"status": "error", "message": str(e)}), 500


# ============================================================
# MANUAL PREDICTION + MODEL INFO
# ============================================================

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """POST JSON, for example:
       {"humidity":67,"temperature":30,"Pasture":100,
        "pH":6.4,"N":90,"P":24,"K":140,"soil_type":"Loamy"}"""
    if model is None:
        return jsonify({"status": "error", "message": "Model not loaded: %s" % model_error}), 503
    body = request.get_json(silent=True) or {}
    land = {c: to_float(body.get(c)) or 0.0 for c in LAND_CLASSES}
    soil_type = body.get("soil_type", "Loamy")
    try:
        result = predict_crop(
            to_float(body.get("humidity")) or 65.0,
            to_float(body.get("temperature")) or 28.0,
            land,
            to_float(body.get("pH")) or 6.8,
            to_float(body.get("N")) or 60.0,
            to_float(body.get("P")) or 20.0,
            to_float(body.get("K")) or 130.0,
            soil_type)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400
    return jsonify({"status": "success", **result})


@app.route("/api/model_info", methods=["GET"])
def model_info():
    if model is None:
        return jsonify({"loaded": False, "error": model_error}), 503
    return jsonify({
        "loaded": True,
        "model": model_name(),
        "features": FEATURE_COLUMNS,
        "classes": [str(c) for c in model.named_steps["clf"].classes_],
    })


# ============================================================
# PING / HEALTH
# ============================================================

@app.route("/api/ping", methods=["GET"])
def ping():
    return jsonify({
        "status": "ok",
        "server_time": datetime.now().isoformat(),
        "server_ip": get_local_ip(),
        "server_port": 5000,
        "model_loaded": model is not None,
    })


# ============================================================
# DASHBOARD DATA
# ============================================================

@app.route("/api/data", methods=["GET"])
def get_data():
    with data_lock:
        data = dict(latest_data)

    age = time.time() - data["received_ts"]

    if data["received_ts"] == 0:
        data["status"] = "Waiting for ESP32"
    elif age > OFFLINE_TIMEOUT:
        data["status"] = "Offline"
    else:
        data["status"] = "Online"

    data["age_seconds"] = round(age, 1)
    return jsonify(data)


# ============================================================
# DASHBOARD
# ============================================================

HTML = r"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ESP32 LoRa Monitoring</title>
    <style>
        * { box-sizing: border-box; }
        body { margin: 0; font-family: Arial, Helvetica, sans-serif;
               background: #eef2f7; color: #1f2937; }
        .header { background: #111827; color: white; padding: 22px; text-align: center; }
        .header h1 { margin: 0; font-size: 28px; }
        .header p  { margin: 8px 0 0; color: #cbd5e1; }

        .status-container { max-width: 1200px; margin: 20px auto 0; padding: 0 20px; }
        .status { background: white; border-radius: 12px; padding: 15px 20px;
                  box-shadow: 0 3px 12px rgba(0,0,0,0.08);
                  display: flex; justify-content: space-between;
                  align-items: center; flex-wrap: wrap; gap: 10px; }
        .online  { color: #16a34a; font-weight: bold; }
        .offline { color: #dc2626; font-weight: bold; }
        .waiting { color: #d97706; font-weight: bold; }

        .container { max-width: 1200px; margin: 20px auto; padding: 0 20px; }
        .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
                 gap: 20px; }
        .card { background: white; border-radius: 14px; padding: 25px;
                box-shadow: 0 4px 14px rgba(0,0,0,0.08); transition: transform 0.2s; }
        .card:hover { transform: translateY(-3px); }
        .card.remote { border-left: 5px solid #2563eb; }
        .card.local  { border-left: 5px solid #16a34a; }
        .card.radio  { border-left: 5px solid #9333ea; }
        .card.npk    { border-left: 5px solid #ea580c; }
        .card.soil   { border-left: 5px solid #92400e; }
        .card.crop   { border-left: 5px solid #16a34a; background: #f0fdf4; }
        .card.land   { border-left: 5px solid #0d9488; padding: 18px 20px; }
        .card.land.top { background: #ecfdf5; border-left-color: #16a34a; }
        .land .value { font-size: 28px; }
        .bar { height: 8px; background: #e5e7eb; border-radius: 4px; margin-top: 10px; overflow: hidden; }
        .bar > div { height: 100%; background: #0d9488; width: 0; transition: width 0.4s; }
        .land.top .bar > div { background: #16a34a; }
        .dominant { margin-bottom: 15px; font-size: 16px; color: #475569; }
        .dominant b { color: #111827; }

        .rating { display: inline-block; margin-top: 10px; padding: 3px 12px; border-radius: 12px;
                  font-size: 13px; font-weight: bold; background: #e5e7eb; color: #475569; }
        .r-low    { background: #fee2e2; color: #b91c1c; }
        .r-medium { background: #fef3c7; color: #b45309; }
        .r-high   { background: #dcfce7; color: #15803d; }
        .prob-row { display: flex; align-items: center; gap: 10px; margin-top: 8px; font-size: 14px; }
        .prob-row .name { width: 90px; color: #475569; }
        .prob-row .bar  { flex: 1; margin: 0; }
        .prob-row .pct  { width: 52px; text-align: right; font-weight: bold; }

        .card-title { color: #64748b; font-size: 15px; margin-bottom: 12px; }
        .value { font-size: 34px; font-weight: bold; color: #111827; }
        .unit  { font-size: 16px; color: #64748b; margin-left: 4px; }

        .section { margin-top: 30px; }
        .section h2 { margin-bottom: 15px; font-size: 20px; }

        .payload-box { background: #111827; color: #22c55e; padding: 20px;
                       border-radius: 12px; font-family: Consolas, monospace;
                       word-break: break-all; min-height: 60px; }

        .table-container { overflow-x: auto; background: white;
                           border-radius: 12px;
                           box-shadow: 0 3px 12px rgba(0,0,0,0.08); }
        table { width: 100%; border-collapse: collapse; }
        th { background: #1f2937; color: white; padding: 14px; }
        td { padding: 13px; border-bottom: 1px solid #e5e7eb; text-align: center; }

        .footer { text-align: center; color: #64748b; padding: 30px; }

        @media (max-width: 600px) {
            .header h1 { font-size: 22px; }
            .value     { font-size: 28px; }
        }
    </style>
</head>
<body>

<div class="header">
    <h1>ESP32 LoRa Environmental Monitoring</h1>
    <p>LoRa Transmitter &rarr; ESP32 Gateway &rarr; Wi-Fi &rarr; Flask &rarr; ML Crop Prediction</p>
</div>

<div class="status-container">
    <div class="status">
        <div>Status: <span id="status" class="waiting">Waiting...</span></div>
        <div>Last Update: <span id="time">--</span></div>
        <div>LDU: <span id="age">--</span></div>
        <div>ESP32 IP: <span id="esp32ip">--</span></div>
    </div>
</div>

<div class="container">

    <div class="section">
        <h2>📡 Remote LoRa Values</h2>
        <div class="cards">
            <div class="card remote">
                <div class="card-title">🌡 Remote Temperature</div>
                <div class="value"><span id="remote_temp">--</span><span class="unit">°C</span></div>
            </div>
            <div class="card remote">
                <div class="card-title">💧 Remote Humidity</div>
                <div class="value"><span id="remote_hum">--</span><span class="unit">%</span></div>
            </div>
        </div>
    </div>

    <div class="section">
        <h2>🏠 Local Gateway Values</h2>
        <div class="cards">
            <div class="card local">
                <div class="card-title">🌡 Local Temperature</div>
                <div class="value"><span id="local_temp">--</span><span class="unit">°C</span></div>
            </div>
            <div class="card local">
                <div class="card-title">💧 Local Humidity</div>
                <div class="value"><span id="local_hum">--</span><span class="unit">%</span></div>
            </div>
            <div class="card local">
                <div class="card-title">🌱 Local Soil</div>
                <div class="value"><span id="local_soil">--</span><span class="unit">%</span></div>
            </div>
            <div class="card local">
                <div class="card-title">📊 Local Soil ADC</div>
                <div class="value"><span id="local_soil_raw">--</span></div>
            </div>
        </div>
    </div>

    <div class="section">
        <h2>🗺 Land Cover (% of area)</h2>
        <div class="dominant">Dominant class: <b id="dominant">--</b></div>
        <div class="cards" id="land_cards"></div>
    </div>

    <div class="section">
        <h2>🧪 Soil (Simulated) &amp; 🌾 Crop Prediction (ML)</h2>
        <div class="cards">
            <div class="card soil">
                <div class="card-title">🪨 Soil Type</div>
                <div class="value"><span id="soil_type">--</span></div>
                <span class="rating" id="soil_inherent"></span>
            </div>
            <div class="card npk">
                <div class="card-title">⚗️ pH</div>
                <div class="value"><span id="npk_ph">--</span></div>
            </div>
            <div class="card npk">
                <div class="card-title">🟢 Nitrogen (N)</div>
                <div class="value"><span id="npk_n">--</span><span class="unit">mg/kg</span></div>
            </div>
            <div class="card npk">
                <div class="card-title">🟠 Phosphorus (P)</div>
                <div class="value"><span id="npk_p">--</span><span class="unit">mg/kg</span></div>
            </div>
            <div class="card npk">
                <div class="card-title">🟣 Potassium (K)</div>
                <div class="value"><span id="npk_k">--</span><span class="unit">mg/kg</span></div>
            </div>
            <div class="card crop">
                <div class="card-title">🌾 Predicted Crop <span id="model_name" style="font-size:12px"></span></div>
                <div class="value"><span id="crop_name">--</span></div>
                <div id="crop_probs"></div>
                <div id="model_error" style="color:#b91c1c;font-size:13px;margin-top:8px"></div>
            </div>
        </div>
        <div class="table-container" style="margin-top:20px">
            <table>
                <thead><tr><th>Received At</th><th>Soil Type</th><th>pH</th><th>N</th><th>P</th><th>K</th><th>Crop</th></tr></thead>
                <tbody id="npk_history">
                    <tr><td colspan="7">Waiting for data...</td></tr>
                </tbody>
            </table>
        </div>
    </div>

    <div class="section">
        <h2>📶 Radio Link</h2>
        <div class="cards">
            <div class="card radio">
                <div class="card-title">📡 RSSI</div>
                <div class="value"><span id="rssi">--</span><span class="unit">dBm</span></div>
            </div>
            <div class="card radio">
                <div class="card-title">📶 SNR</div>
                <div class="value"><span id="snr">--</span><span class="unit">dB</span></div>
            </div>
        </div>
    </div>

    <div class="section">
        <h2>Raw LoRa Payload</h2>
        <div class="payload-box" id="payload">Waiting for LoRa packet...</div>
    </div>

    <div class="section">
        <h2>All LoRa Fields (Name &amp; Value)</h2>
        <div class="table-container">
            <table>
                <thead><tr><th>Name</th><th>Value</th></tr></thead>
                <tbody id="fields">
                    <tr><td colspan="2">Waiting for data...</td></tr>
                </tbody>
            </table>
        </div>
    </div>

</div>

<div class="footer">ESP32 LoRa Monitoring System</div>

<script>
function setText(id, v, fb = "--") {
    const el = document.getElementById(id);
    el.innerText = (v === null || v === undefined || v === "") ? fb : v;
}
function esc(v) {
    return String(v).replace(/&/g,"&amp;").replace(/</g,"&lt;")
        .replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#039;");
}
async function updateDashboard() {
    try {
        const r = await fetch("/api/data", { cache: "no-store" });
        const d = await r.json();

        setText("remote_temp", d.remote_temperature);
        setText("remote_hum",  d.remote_humidity);

        const land = d.land_cover || {};
        const names = Object.keys(land);
        document.getElementById("dominant").innerText = d.dominant_class || "--";
        document.getElementById("land_cards").innerHTML = names.length === 0
            ? '<div class="card land"><div class="card-title">Waiting for data...</div></div>'
            : names.map(n => {
                const v = land[n];
                const pct = (v === null || v === undefined) ? null : v;
                const w = pct === null ? 0 : Math.max(0, Math.min(100, pct));
                const top = (n === d.dominant_class) ? " top" : "";
                return `<div class="card land${top}">` +
                       `<div class="card-title">${esc(n)}</div>` +
                       `<div class="value">${pct === null ? "--" : pct}<span class="unit">%</span></div>` +
                       `<div class="bar"><div style="width:${w}%"></div></div></div>`;
            }).join("");

        setText("local_temp",     d.local_temperature);
        setText("local_hum",      d.local_humidity);
        setText("local_soil",     d.local_soil_percent);
        setText("local_soil_raw", d.local_soil_raw);

        setText("soil_type", d.soil_type);
        const si = document.getElementById("soil_inherent");
        si.innerText = d.soil_inherent ? d.soil_inherent + " fertility" : "";
        si.className = "rating" + (d.soil_inherent ? " r-" + d.soil_inherent.toLowerCase() : "");
        setText("npk_ph", d.ph);
        setText("npk_n",  d.n);
        setText("npk_p",  d.p);
        setText("npk_k",  d.k);

        const c = d.crop;
        setText("crop_name", c ? c.crop : null);
        setText("model_name", d.model_name ? "(" + d.model_name + ")" : "");
        document.getElementById("crop_probs").innerHTML = c
            ? c.top3.map(t =>
                `<div class="prob-row"><span class="name">${esc(t.crop)}</span>` +
                `<div class="bar"><div style="width:${t.probability}%"></div></div>` +
                `<span class="pct">${t.probability}%</span></div>`).join("")
            : "";
        setText("model_error", d.model_error ? "Model: " + d.model_error : "", "");

        const hist = d.npk_history || [];
        document.getElementById("npk_history").innerHTML = hist.length === 0
            ? '<tr><td colspan="7">Waiting for data...</td></tr>'
            : hist.map(h => `<tr><td>${esc(h.time)}</td><td>${esc(h.soil_type)}</td>` +
                            `<td>${h.ph}</td><td>${h.n}</td><td>${h.p}</td><td>${h.k}</td>` +
                            `<td>${esc(h.crop)}</td></tr>`).join("");

        setText("rssi", d.rssi);
        setText("snr",  d.snr);
        setText("esp32ip", d.esp32_ip);

        document.getElementById("payload").innerText =
            d.lora_payload || "Waiting for LoRa packet...";

        const st = document.getElementById("status");
        st.innerText = d.status || "Unknown";
        st.className = d.status === "Online"  ? "online"
                     : d.status === "Offline" ? "offline"
                     : "waiting";

        document.getElementById("time").innerText = d.received_at || "--";
        document.getElementById("age").innerText =
            (d.received_ts && d.received_ts > 0)
                ? d.age_seconds.toFixed(1) + " s"
                : "--";

        const fields = d.all_fields || [];
        let html = "";
        if (fields.length === 0) {
            html = '<tr><td colspan="2">Waiting for data...</td></tr>';
        } else {
            fields.forEach((v, i) => {
                const name = (d.field_labels && d.field_labels[i]) ? d.field_labels[i] : ("Field " + i);
                html += `<tr><td>${esc(name)}</td><td>${esc(v)}</td></tr>`;
            });
        }
        document.getElementById("fields").innerHTML = html;

    } catch (e) {
        console.error(e);
        const st = document.getElementById("status");
        st.innerText = "Server Error";
        st.className = "offline";
    }
}
setInterval(updateDashboard, 1000);
updateDashboard();
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML)


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    ip = get_local_ip()

    print()
    print("=" * 60)
    print(" ESP32 LoRa FLASK SERVER + ML CROP PREDICTION")
    print("=" * 60)
    print()
    if model is not None:
        print(" Model       : %s  (%d crops)" % (model_name(),
              len(model.named_steps["clf"].classes_)))
    else:
        print(" Model       : NOT LOADED  ->", model_error)
        print("               put crop_model.joblib next to this file")
    print(" PC LAN IP   : %s" % ip)
    print(" Listening   : 0.0.0.0:5000  (all interfaces)")
    print()
    print(" ESP32 URL   : http://%s:5000/api/esp32" % ip)
    print(" Ping URL    : http://%s:5000/api/ping"  % ip)
    print(" Dashboard   : http://%s:5000/"          % ip)
    print()
    print(" ^^^  Put this URL in the ESP32 sketch:  ^^^")
    print("      const char* SERVER_URL = \"http://%s:5000/api/esp32\";" % ip)
    print()
    print(" Waiting for ESP32...")
    print("=" * 60)
    print()

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
