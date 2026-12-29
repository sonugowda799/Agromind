from flask import Flask, request, jsonify, render_template_string, send_file
from datetime import datetime
import threading
import time
import socket
import random
import os
import json
from collections import deque

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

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


# Soil types the crop model was trained on (no sensor measures this;
# the user picks it on the dashboard)
SOIL_TYPES = ["Alluvial", "Black", "Clay", "Laterite", "Loamy", "Red", "Sandy"]
DEFAULT_SOIL_TYPE = "Loamy"       # no sensor measures this - pick it on the dashboard

# ============================================================
# IRRIGATION / PUMP CONFIGURATION
# (keep these in sync with the thresholds in the ESP32 sketch)
# ============================================================
SOIL_DRY_THRESHOLD = 30    # below this  -> soil is DRY  -> irrigation required
SOIL_WET_THRESHOLD = 45    # above this  -> soil is WET  -> irrigation not required
SOIL_SATURATED     = 75    # above this  -> soil is saturated, avoid over-watering
HOT_TEMP_C         = 35    # hot weather makes 'moist' soil dry out faster

# ============================================================
# EXCEL LOG
# ============================================================
EXCEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "lora_sensor_log.xlsx")
SHEET_DATA = "Sensor Log"
SHEET_PUMP = "Pump Events"

DATA_HEADERS = (
    ["Date", "Time",
     "Remote Temp (C)", "Remote Humidity (%)",
     "Local Temp (C)", "Local Humidity (%)",
     "Soil ADC (raw)", "Soil Moisture (%)", "Soil Condition",
     "Pump State", "Irrigation Advice",
     "pH", "N (mg/kg)", "P (mg/kg)", "K (mg/kg)",
     "Soil Type (selected)", "Recommended Crop", "Crop Confidence (%)", "Top 3 Crops",
     "RSSI (dBm)", "SNR (dB)", "Dominant Land Class"]
    + [c + " (%)" for c in LAND_CLASSES]
    + ["Raw LoRa Payload"]
)
PUMP_HEADERS = ["Date", "Time", "Pump State", "Soil Moisture (%)",
                "Reason", "Source", "Previous ON Duration (s)"]

excel_lock = threading.Lock()
pending_rows = {SHEET_DATA: [], SHEET_PUMP: []}   # rows waiting if the file is locked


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

    # Pump + irrigation advice
    "pump_state": "Unknown",          # ON / OFF / Unknown
    "pump_since": None,                # when the pump entered its current state
    "soil_condition": "Unknown",
    "irrigation_advice": "Waiting for soil data...",
    "irrigation_level": "unknown",     # required / soon / ok / saturated / unknown
    "reading_history": [],
    "pump_events": [],
    "crop_recommendations": [],
    "best_crop": None,
    "best_crop_score": None,
    "crop_basis": {},
    "soil_type": DEFAULT_SOIL_TYPE,
    "soil_types": SOIL_TYPES,
    "model_info": "",
    "excel_file": os.path.basename(EXCEL_FILE),
    "excel_rows": 0,

    # Simulated soil nutrient values (regenerated on every packet)
    "ph": None,
    "n": None,
    "p": None,
    "k": None,
    "npk_history": [],

    "received_at": "Waiting for data...",
    "received_ts": 0,
    "status": "Waiting for ESP32",
    "esp32_ip": None,
    "all_fields": []
}

data_lock = threading.Lock()
npk_history = deque(maxlen=10)   # last 10 simulated NPK readings
reading_history = deque(maxlen=15)   # last 15 full readings (shown on dashboard)
pump_events = deque(maxlen=15)       # last 15 pump ON/OFF events
pump_on_since_ts = None              # epoch seconds when pump last turned ON
OFFLINE_TIMEOUT = 30   # seconds without a packet before showing Offline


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


def irrigation_advice(soil_pct, pump_state, temp_c=None):
    """Decide soil condition + irrigation suggestion from soil moisture (%)."""
    if soil_pct is None:
        return {"condition": "Unknown", "level": "unknown",
                "advice": "No soil moisture data yet."}

    hot = (temp_c is not None) and temp_c >= HOT_TEMP_C

    if soil_pct < SOIL_DRY_THRESHOLD:
        cond, level = "Dry", "required"
        if pump_state == "ON":
            advice = "Irrigation IN PROGRESS - soil is dry (%s%%), pump is ON." % soil_pct
        else:
            advice = "IRRIGATION REQUIRED - soil is dry (%s%%, below %s%%)." % (
                soil_pct, SOIL_DRY_THRESHOLD)
    elif soil_pct <= SOIL_WET_THRESHOLD:
        cond, level = "Moist", "soon"
        advice = "Irrigation may be needed soon - soil moisture is %s%% (dry limit %s%%)." % (
            soil_pct, SOIL_DRY_THRESHOLD)
        if hot:
            advice += " Hot weather (%.1f C) will dry the soil faster." % temp_c
        if pump_state == "ON":
            advice = "Pump is ON - soil recovering (%s%%), will stop above %s%%." % (
                soil_pct, SOIL_WET_THRESHOLD)
    elif soil_pct <= SOIL_SATURATED:
        cond, level = "Wet", "ok"
        advice = "Irrigation NOT required - soil is sufficiently wet (%s%%)." % soil_pct
        if pump_state == "ON":
            advice += " Pump is still ON and should switch OFF shortly."
    else:
        cond, level = "Saturated", "saturated"
        advice = "Irrigation NOT required - soil is saturated (%s%%). Avoid over-watering." % soil_pct
        if pump_state == "ON":
            advice += " Pump is still ON and should switch OFF shortly."

    return {"condition": cond, "level": level, "advice": advice}


def pump_state_from(value):
    """Convert True/False/None (or 'on'/'off') into 'ON' / 'OFF' / 'Unknown'."""
    if value is None:
        return "Unknown"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("on", "true", "1"):
            return "ON"
        if v in ("off", "false", "0"):
            return "OFF"
        return "Unknown"
    return "ON" if value else "OFF"


# ============================================================
# CROP RECOMMENDATION  (trained Gradient Boosting model)
# Files expected next to this script:
#   crop_model.joblib   - scikit-learn Pipeline (scaler + one-hot + classifier)
#   model_meta.json     - feature list, classes, accuracy
# The model was saved with scikit-learn 1.6.1 -> pip install scikit-learn==1.6.1
# ============================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "crop_model.joblib")
META_FILE  = os.path.join(BASE_DIR, "model_meta.json")

crop_model = None
model_meta = {}


def load_crop_model():
    """Load the trained model once at start-up. Never crashes the server."""
    global crop_model, model_meta
    try:
        import joblib
        import pandas  # noqa: F401  (needed to build the model input row)
        crop_model = joblib.load(MODEL_FILE)
        with open(META_FILE, "r", encoding="utf-8") as f:
            model_meta = json.load(f)
        print("Crop model loaded: %s  (test accuracy %.1f%%, %d crops)" % (
            model_meta.get("model", "?"), 100 * model_meta.get("test_accuracy", 0),
            len(model_meta.get("classes", []))))
    except Exception as e:
        crop_model = None
        print("!! Crop model NOT loaded:", e)
        print("!! Put crop_model.joblib and model_meta.json next to this script and run:")
        print("!!    pip install scikit-learn==1.6.1 pandas joblib")


def model_status_text():
    if crop_model is None:
        return "Crop model not loaded - see the server console"
    return "%s - test accuracy %.1f%%" % (model_meta.get("model", "Model"),
                                          100 * model_meta.get("test_accuracy", 0))


def predict_crops(values, soil_type, top=3):
    """values: dict with humidity, temperature, the 11 land classes, pH, N, P, K.
    Returns the best `top` crops as [{crop, score}] where score = probability in %."""
    if crop_model is None:
        return []
    try:
        import pandas as pd
        row = {}
        for feat in model_meta["features"]:
            if feat == "soil_type":
                row[feat] = soil_type
            else:
                v = values.get(feat)
                if v is None:
                    if feat in LAND_CLASSES:
                        v = 0.0               # a missing land-cover share counts as 0 %
                    else:
                        return []             # climate / soil value missing -> cannot predict
                row[feat] = float(v)
        X = pd.DataFrame([row])[model_meta["features"]]
        proba = crop_model.predict_proba(X)[0]
        classes = crop_model.named_steps["clf"].classes_
        order = sorted(range(len(classes)), key=lambda i: proba[i], reverse=True)[:top]
        return [{"crop": str(classes[i]), "score": round(float(proba[i]) * 100, 1)}
                for i in order]
    except Exception as e:
        print("!! Crop prediction error:", e)
        return []


def compute_crop_recommendation():
    """Predict from the current latest_data and store the result. Caller holds data_lock."""
    d = latest_data
    hum  = d["remote_humidity"]    if d["remote_humidity"]    is not None else to_float(d["local_humidity"])
    temp = d["remote_temperature"] if d["remote_temperature"] is not None else to_float(d["local_temperature"])
    values = {"humidity": hum, "temperature": temp,
              "pH": d["ph"], "N": d["n"], "P": d["p"], "K": d["k"]}
    values.update(d["land_cover"] or {})
    recs = predict_crops(values, d["soil_type"])
    d["crop_recommendations"] = recs
    d["best_crop"]       = recs[0]["crop"]  if recs else None
    d["best_crop_score"] = recs[0]["score"] if recs else None
    d["crop_basis"] = {"humidity": hum, "temperature": temp, "soil_type": d["soil_type"],
                       "ph": d["ph"], "n": d["n"], "p": d["p"], "k": d["k"],
                       "land": d["dominant_class"]}
    return recs


# ============================================================
# EXCEL LOGGING
# ============================================================

def _style_header(ws, headers):
    fill = PatternFill("solid", start_color="1F2937")
    for col, name in enumerate(headers, start=1):
        c = ws.cell(row=1, column=col, value=name)
        c.font = Font(name="Arial", bold=True, color="FFFFFF")
        c.fill = fill
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(col)].width = max(14, len(name) + 4)
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "C2"


def _open_workbook():
    """Open the log workbook, creating it (with headers) on first use."""
    if os.path.exists(EXCEL_FILE):
        wb = load_workbook(EXCEL_FILE)
        if SHEET_DATA in wb.sheetnames:
            old_hdr = [c.value for c in wb[SHEET_DATA][1]]
            if old_hdr != DATA_HEADERS:          # older layout -> keep it as a backup
                wb.close()
                backup = EXCEL_FILE.replace(".xlsx", "_old_%s.xlsx" %
                                            datetime.now().strftime("%Y%m%d_%H%M%S"))
                os.replace(EXCEL_FILE, backup)
                print("Excel layout changed - old file saved as", os.path.basename(backup))
                return _open_workbook()
        for name, headers in ((SHEET_DATA, DATA_HEADERS), (SHEET_PUMP, PUMP_HEADERS)):
            if name not in wb.sheetnames:
                _style_header(wb.create_sheet(name), headers)
        return wb
    wb = Workbook()
    ws = wb.active
    ws.title = SHEET_DATA
    _style_header(ws, DATA_HEADERS)
    _style_header(wb.create_sheet(SHEET_PUMP), PUMP_HEADERS)
    ws.column_dimensions["K"].width = 60       # Irrigation Advice
    return wb


def _append_row(ws, values):
    ws.append(values)
    r = ws.max_row
    ws.cell(row=r, column=1).number_format = "DD-MM-YYYY"
    ws.cell(row=r, column=2).number_format = "HH:MM:SS"
    for c in ws[r]:
        c.font = Font(name="Arial", size=10)


def excel_log(sheet, row):
    """Append one row to the Excel file. If the file is open in Excel (locked),
    keep the row in memory and write it on the next successful save."""
    with excel_lock:
        pending_rows[sheet].append(row)
        try:
            wb = _open_workbook()
            for name in (SHEET_DATA, SHEET_PUMP):
                for r in pending_rows[name]:
                    _append_row(wb[name], r)
            wb.save(EXCEL_FILE)
            for name in pending_rows:
                pending_rows[name].clear()
            return True
        except PermissionError:
            print("!! Excel file is open/locked - close '%s'. "
                  "%d row(s) waiting, will be saved on next packet." % (
                      os.path.basename(EXCEL_FILE),
                      sum(len(v) for v in pending_rows.values())))
            return False
        except Exception as e:
            print("!! Excel logging error:", e)
            return False


def log_pump_event(new_state, soil_pct, reason, source, when=None):
    """Record a pump ON/OFF change (dashboard list + Excel). Caller holds data_lock."""
    global pump_on_since_ts
    when = when or datetime.now()
    prev_duration = None
    if new_state == "ON":
        pump_on_since_ts = time.time()
    elif new_state == "OFF" and pump_on_since_ts is not None:
        prev_duration = round(time.time() - pump_on_since_ts, 1)
        pump_on_since_ts = None

    pump_events.appendleft({
        "time": when.strftime("%d-%m-%Y %H:%M:%S"),
        "state": new_state,
        "soil": soil_pct,
        "reason": reason,
        "source": source,
        "duration": prev_duration,
    })
    latest_data["pump_events"] = list(pump_events)
    latest_data["pump_since"] = when.strftime("%d-%m-%Y %H:%M:%S")
    print("PUMP %s  (soil %s%%)  reason: %s  [%s]" % (new_state, soil_pct, reason, source))

    return [when.date(), when.time().replace(microsecond=0), new_state,
            soil_pct, reason, source, prev_duration]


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

            now = datetime.now()
            soil_pct = to_float(received.get("soil_percent"))

            # ---- Pump state (reported by the ESP32 in every packet) ----
            new_pump = pump_state_from(received.get("pump_on"))
            pump_row = None
            if new_pump != "Unknown" and new_pump != latest_data["pump_state"]:
                # State changed (or first report). The ESP32 also posts changes to
                # /api/pump instantly, so this only fires if that post was missed.
                reason = "Initial state" if latest_data["pump_state"] == "Unknown" \
                         else "Detected from sensor packet"
                pump_row = log_pump_event(new_pump, soil_pct, reason, "LoRa packet", now)
            if new_pump != "Unknown":
                latest_data["pump_state"] = new_pump

            # ---- Soil condition + irrigation suggestion ----
            adv = irrigation_advice(soil_pct, latest_data["pump_state"],
                                    to_float(received.get("temperature")))
            latest_data["soil_condition"]    = adv["condition"]
            latest_data["irrigation_advice"] = adv["advice"]
            latest_data["irrigation_level"]  = adv["level"]

            # ---- Random pH / N / P / K for every received packet ----
            stamp = now.strftime("%d-%m-%Y %H:%M:%S")
            latest_data["ph"] = round(random.uniform(5.5, 7.5), 1)
            latest_data["n"]  = random.randint(20, 140)     # mg/kg
            latest_data["p"]  = random.randint(10, 60)      # mg/kg
            latest_data["k"]  = random.randint(80, 250)     # mg/kg
            # ---- Crop recommendation from the trained model ----
            compute_crop_recommendation()

            npk_history.appendleft({
                "time": stamp,
                "ph": latest_data["ph"],
                "n":  latest_data["n"],
                "p":  latest_data["p"],
                "k":  latest_data["k"],
            })
            latest_data["npk_history"] = list(npk_history)

            latest_data["received_ts"] = time.time()
            latest_data["received_at"] = stamp
            latest_data["status"]      = "Online"
            latest_data["esp32_ip"]    = request.remote_addr

            # ---- Reading history (dashboard) ----
            reading_history.appendleft({
                "time": stamp,
                "soil": soil_pct,
                "condition": adv["condition"],
                "pump": latest_data["pump_state"],
                "advice": adv["advice"],
                "level": adv["level"],
                "crop": latest_data["best_crop"],
            })
            latest_data["reading_history"] = list(reading_history)

            # ---- Row for the Excel log ----
            row = [
                now.date(), now.time().replace(microsecond=0),
                latest_data["remote_temperature"], latest_data["remote_humidity"],
                latest_data["local_temperature"],  latest_data["local_humidity"],
                latest_data["local_soil_raw"],     soil_pct,
                adv["condition"], latest_data["pump_state"], adv["advice"],
                latest_data["ph"], latest_data["n"], latest_data["p"], latest_data["k"],
                latest_data["soil_type"],
                latest_data["best_crop"], latest_data["best_crop_score"],
                ", ".join("%s (%s%%)" % (r["crop"], r["score"])
                          for r in latest_data["crop_recommendations"]),
                latest_data["rssi"], latest_data["snr"], latest_data["dominant_class"],
            ] + [land.get(c) for c in LAND_CLASSES] + [raw_payload]

        # ---- Write to Excel (outside the data lock so the dashboard never waits) ----
        if pump_row:
            excel_log(SHEET_PUMP, pump_row)
        saved = excel_log(SHEET_DATA, row)
        with data_lock:
            latest_data["excel_rows"] = latest_data["excel_rows"] + 1 if saved else latest_data["excel_rows"]
        print("Excel log: %s  (%s)" % (os.path.basename(EXCEL_FILE),
                                       "saved" if saved else "PENDING - file locked"))

        print("=" * 60)
        return jsonify({"status": "success", "fields": len(fields)})

    except Exception as e:
        print("Error:", e)
        return jsonify({"status": "error", "message": str(e)}), 500


# ============================================================
# PUMP EVENT (sent by the ESP32 the instant the relay switches)
# ============================================================

@app.route("/api/pump", methods=["POST"])
def receive_pump_event():
    try:
        received = request.get_json()
        if received is None:
            return jsonify({"status": "error", "message": "No JSON"}), 400

        new_state = pump_state_from(received.get("pump_on"))
        if new_state == "Unknown":
            return jsonify({"status": "error", "message": "pump_on missing"}), 400

        soil_pct = to_float(received.get("soil_percent"))
        reason   = received.get("reason") or "Relay changed"
        now = datetime.now()

        pump_row = None
        with data_lock:
            if new_state != latest_data["pump_state"]:
                pump_row = log_pump_event(new_state, soil_pct, reason, "ESP32 event", now)
            latest_data["pump_state"] = new_state
            adv = irrigation_advice(soil_pct if soil_pct is not None
                                    else latest_data["local_soil_percent"],
                                    new_state, to_float(latest_data["local_temperature"]))
            latest_data["soil_condition"]    = adv["condition"]
            latest_data["irrigation_advice"] = adv["advice"]
            latest_data["irrigation_level"]  = adv["level"]

        if pump_row:
            excel_log(SHEET_PUMP, pump_row)
        return jsonify({"status": "success", "pump": new_state})
    except Exception as e:
        print("Pump event error:", e)
        return jsonify({"status": "error", "message": str(e)}), 500


# ============================================================
# SOIL TYPE (chosen on the dashboard - input to the crop model)
# ============================================================

@app.route("/api/soil_type", methods=["POST"])
def set_soil_type():
    body = request.get_json(silent=True) or {}
    choice = body.get("soil_type")
    if choice not in SOIL_TYPES:
        return jsonify({"status": "error", "message": "soil_type must be one of %s" % SOIL_TYPES}), 400
    with data_lock:
        latest_data["soil_type"] = choice
        if latest_data["received_ts"] > 0:       # re-run the model right away
            compute_crop_recommendation()
    print("Soil type set to", choice)
    return jsonify({"status": "success", "soil_type": choice})


# ============================================================
# DOWNLOAD THE EXCEL LOG
# ============================================================

@app.route("/api/download", methods=["GET"])
def download_excel():
    with excel_lock:
        if not os.path.exists(EXCEL_FILE):
            return jsonify({"status": "error", "message": "No data logged yet"}), 404
        import io
        with open(EXCEL_FILE, "rb") as f:
            buf = io.BytesIO(f.read())      # copy, so a download never blocks logging
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return send_file(buf, as_attachment=True,
                     download_name="lora_sensor_log_%s.xlsx" % stamp,
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ============================================================
# PING / HEALTH
# ============================================================

@app.route("/api/ping", methods=["GET"])
def ping():
    return jsonify({
        "status": "ok",
        "server_time": datetime.now().isoformat(),
        "server_ip": get_local_ip(),
        "server_port": 5000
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
        .card.land   { border-left: 5px solid #0d9488; padding: 18px 20px; }
        .card.land.top { background: #ecfdf5; border-left-color: #16a34a; }
        .land .value { font-size: 28px; }
        .bar { height: 8px; background: #e5e7eb; border-radius: 4px; margin-top: 10px; overflow: hidden; }
        .bar > div { height: 100%; background: #0d9488; width: 0; transition: width 0.4s; }
        .land.top .bar > div { background: #16a34a; }
        .dominant { margin-bottom: 15px; font-size: 16px; color: #475569; }
        .dominant b { color: #111827; }

        .card.pump   { border-left: 5px solid #64748b; }
        .card.pump.on  { border-left-color: #16a34a; background: #f0fdf4; }
        .card.pump.off { border-left-color: #dc2626; background: #fef2f2; }
        .badge { display: inline-block; padding: 6px 18px; border-radius: 999px;
                 font-weight: bold; font-size: 24px; color: white; background: #64748b; }
        .badge.on  { background: #16a34a; }
        .badge.off { background: #dc2626; }
        .sub { color: #64748b; font-size: 13px; margin-top: 10px; }

        .advice { border-radius: 14px; padding: 22px 25px; font-size: 18px;
                  font-weight: bold; border-left: 8px solid #64748b; background: white;
                  box-shadow: 0 4px 14px rgba(0,0,0,0.08); }
        .advice.required  { background: #fef2f2; border-left-color: #dc2626; color: #991b1b; }
        .advice.soon      { background: #fffbeb; border-left-color: #d97706; color: #92400e; }
        .advice.ok        { background: #f0fdf4; border-left-color: #16a34a; color: #166534; }
        .advice.saturated { background: #eff6ff; border-left-color: #2563eb; color: #1e40af; }
        .advice small { display: block; font-weight: normal; margin-top: 6px; opacity: 0.8; }

        .btn { display: inline-block; background: #2563eb; color: white; text-decoration: none;
               padding: 10px 18px; border-radius: 8px; font-weight: bold; font-size: 14px; }
        .btn:hover { background: #1d4ed8; }
        .pill { padding: 3px 12px; border-radius: 999px; color: white; font-weight: bold;
                font-size: 13px; background: #64748b; }
        .pill.on, .pill.ok { background: #16a34a; }
        .pill.off, .pill.required { background: #dc2626; }
        .pill.soon { background: #d97706; }
        .pill.saturated { background: #2563eb; }
        td.left { text-align: left; }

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
    <p>LoRa Transmitter &rarr; ESP32 Gateway &rarr; Wi-Fi &rarr; Flask</p>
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
        <h2>🚿 Water Pump &amp; Irrigation Advice</h2>
        <div class="cards">
            <div class="card pump" id="pump_card">
                <div class="card-title">⚙️ Water Pump</div>
                <div><span class="badge" id="pump_state">--</span></div>
                <div class="sub">Since: <span id="pump_since">--</span></div>
            </div>
            <div class="card local">
                <div class="card-title">🌱 Soil Condition</div>
                <div class="value"><span id="soil_cond">--</span></div>
                <div class="sub">Moisture: <span id="soil_cond_pct">--</span> %
                    (dry &lt; __DRY__ %, wet &gt; __WET__ %)</div>
            </div>
        </div>
        <div class="advice" id="advice" style="margin-top:20px">
            <span id="advice_text">Waiting for soil data...</span>
            <small>Decision based on the local soil moisture sensor</small>
        </div>

        <h3 style="margin:25px 0 10px">Pump ON / OFF Log</h3>
        <div class="table-container">
            <table>
                <thead><tr><th>Date &amp; Time</th><th>Pump</th><th>Soil %</th>
                           <th>Reason</th><th>Source</th><th>Last ON (s)</th></tr></thead>
                <tbody id="pump_events">
                    <tr><td colspan="6">No pump events yet...</td></tr>
                </tbody>
            </table>
        </div>

        <h3 style="margin:25px 0 10px">Recent Readings (saved to Excel)</h3>
        <div style="margin-bottom:12px">
            <a class="btn" href="/api/download">⬇ Download Excel log</a>
            <span class="sub" style="margin-left:12px">
                File: <b id="xl_file">--</b> &middot; rows saved this session: <b id="xl_rows">0</b>
            </span>
        </div>
        <div class="table-container">
            <table>
                <thead><tr><th>Date &amp; Time</th><th>Soil %</th><th>Condition</th>
                           <th>Pump</th><th>Irrigation Advice</th><th>Best Crop</th></tr></thead>
                <tbody id="reading_history">
                    <tr><td colspan="6">Waiting for data...</td></tr>
                </tbody>
            </table>
        </div>
    </div>

    <div class="section">
        <h2>🗺 Land Cover (% of area)</h2>
        <div class="dominant">Dominant class: <b id="dominant">--</b></div>
        <div class="cards" id="land_cards"></div>
    </div>

    <div class="section">
        <h2>🧪 Soil Nutrients (Simulated)</h2>
        <div class="cards">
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
        </div>
        <div class="table-container" style="margin-top:20px">
            <table>
                <thead><tr><th>Received At</th><th>pH</th><th>N</th><th>P</th><th>K</th></tr></thead>
                <tbody id="npk_history">
                    <tr><td colspan="5">Waiting for data...</td></tr>
                </tbody>
            </table>
        </div>
    </div>

    <div class="section">
        <h2>🌾 Crop Recommendation</h2>
        <div style="margin-bottom:15px">
            Soil type:
            <select id="soil_select" onchange="setSoil(this.value)"
                    style="padding:8px 12px;border-radius:8px;border:1px solid #cbd5e1;font-size:15px"></select>
            <span class="sub" style="margin-left:10px">No sensor measures soil type - choose your field's soil.</span>
        </div>
        <div class="sub" id="model_info" style="margin:0 0 12px"></div>
        <div class="advice ok" id="crop_best" style="margin-bottom:20px">
            <span id="crop_best_text">Waiting for data...</span>
            <small id="crop_basis">Predicted by the trained crop model</small>
        </div>
        <div class="cards" id="crop_cards"></div>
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
async function setSoil(v) {
    try {
        await fetch("/api/soil_type", { method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ soil_type: v }) });
    } catch (e) { console.error(e); }
    updateDashboard();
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

        // ---- Pump state ----
        const ps = (d.pump_state || "Unknown");
        const psCls = ps === "ON" ? "on" : ps === "OFF" ? "off" : "";
        const pb = document.getElementById("pump_state");
        pb.innerText = ps;
        pb.className = "badge " + psCls;
        document.getElementById("pump_card").className = "card pump " + psCls;
        setText("pump_since", d.pump_since);

        // ---- Soil condition + irrigation advice ----
        setText("soil_cond", d.soil_condition);
        setText("soil_cond_pct", d.local_soil_percent);
        document.getElementById("advice_text").innerText = d.irrigation_advice || "--";
        document.getElementById("advice").className = "advice " + (d.irrigation_level || "");

        const pev = d.pump_events || [];
        document.getElementById("pump_events").innerHTML = pev.length === 0
            ? '<tr><td colspan="6">No pump events yet...</td></tr>'
            : pev.map(e => `<tr><td>${esc(e.time)}</td>` +
                `<td><span class="pill ${e.state === "ON" ? "on" : "off"}">${esc(e.state)}</span></td>` +
                `<td>${e.soil === null ? "--" : e.soil}</td><td class="left">${esc(e.reason)}</td>` +
                `<td>${esc(e.source)}</td><td>${e.duration === null ? "--" : e.duration}</td></tr>`).join("");

        const rh = d.reading_history || [];
        document.getElementById("reading_history").innerHTML = rh.length === 0
            ? '<tr><td colspan="6">Waiting for data...</td></tr>'
            : rh.map(r => `<tr><td>${esc(r.time)}</td>` +
                `<td>${r.soil === null ? "--" : r.soil}</td>` +
                `<td><span class="pill ${esc(r.level)}">${esc(r.condition)}</span></td>` +
                `<td><span class="pill ${r.pump === "ON" ? "on" : r.pump === "OFF" ? "off" : ""}">${esc(r.pump)}</span></td>` +
                `<td class="left">${esc(r.advice)}</td><td>${esc(r.crop || "--")}</td></tr>`).join("");
        setText("xl_file", d.excel_file);
        setText("xl_rows", d.excel_rows);

        // ---- Crop recommendation (ML model) ----
        const sel = document.getElementById("soil_select");
        if (sel.options.length === 0 && d.soil_types) {
            sel.innerHTML = d.soil_types.map(t => `<option value="${esc(t)}">${esc(t)}</option>`).join("");
        }
        if (document.activeElement !== sel && d.soil_type) sel.value = d.soil_type;
        document.getElementById("model_info").innerText = "Model: " + (d.model_info || "--");

        const crops = d.crop_recommendations || [];
        if (crops.length === 0) {
            document.getElementById("crop_best_text").innerText =
                d.received_ts > 0 ? "No recommendation available (see model status above)" : "Waiting for data...";
            document.getElementById("crop_cards").innerHTML = "";
        } else {
            document.getElementById("crop_best_text").innerText =
                "Recommended crop: " + crops[0].crop + " (" + crops[0].score + "% confidence)";
            const b = d.crop_basis || {};
            document.getElementById("crop_basis").innerText =
                "Inputs: humidity " + (b.humidity ?? "--") + " %, temp " + (b.temperature ?? "--") +
                " °C, soil " + (b.soil_type ?? "--") + ", pH " + (b.ph ?? "--") +
                ", N " + (b.n ?? "--") + ", P " + (b.p ?? "--") + ", K " + (b.k ?? "--") +
                ", land cover from LoRa payload  (pH/N/P/K are simulated)";
            document.getElementById("crop_cards").innerHTML = crops.map((c, i) =>
                `<div class="card land${i === 0 ? " top" : ""}">` +
                `<div class="card-title">#${i + 1} ${esc(c.crop)}</div>` +
                `<div class="value">${c.score}<span class="unit">% confidence</span></div>` +
                `<div class="bar"><div style="width:${c.score}%"></div></div></div>`
            ).join("");
        }

        setText("npk_ph", d.ph);
        setText("npk_n",  d.n);
        setText("npk_p",  d.p);
        setText("npk_k",  d.k);

        const hist = d.npk_history || [];
        document.getElementById("npk_history").innerHTML = hist.length === 0
            ? '<tr><td colspan="5">Waiting for data...</td></tr>'
            : hist.map(h => `<tr><td>${esc(h.time)}</td><td>${h.ph}</td>` +
                            `<td>${h.n}</td><td>${h.p}</td><td>${h.k}</td></tr>`).join("");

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
    page = (HTML.replace("__DRY__", str(SOIL_DRY_THRESHOLD))
                .replace("__WET__", str(SOIL_WET_THRESHOLD)))
    return render_template_string(page)


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    load_crop_model()
    latest_data["model_info"] = model_status_text()
    ip = get_local_ip()

    print()
    print("=" * 60)
    print(" ESP32 LoRa PYTHON FLASK SERVER")
    print("=" * 60)
    print()
    print(" PC LAN IP   : %s" % ip)
    print(" Listening   : 0.0.0.0:5000  (all interfaces)")
    print()
    print(" ESP32 URL   : http://%s:5000/api/esp32" % ip)
    print(" Pump URL    : http://%s:5000/api/pump"  % ip)
    print(" Ping URL    : http://%s:5000/api/ping"  % ip)
    print(" Excel log   : %s" % EXCEL_FILE)
    print(" Dashboard   : http://%s:5000/"          % ip)
    print()
    print(" ^^^  Put this URL in the ESP32 sketch:  ^^^")
    print("      const char* SERVER_URL = \"http://%s:5000/api/esp32\";" % ip)
    print()
    print(" Waiting for ESP32...")
    print("=" * 60)
    print()

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
