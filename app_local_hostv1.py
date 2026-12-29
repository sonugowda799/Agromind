from flask import Flask, request, jsonify, render_template_string
from datetime import datetime
import threading
import time
import socket
import random
from collections import deque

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

            # ---- Random pH / N / P / K for every received packet ----
            stamp = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
            latest_data["ph"] = round(random.uniform(5.5, 7.5), 1)
            latest_data["n"]  = random.randint(20, 140)     # mg/kg
            latest_data["p"]  = random.randint(10, 60)      # mg/kg
            latest_data["k"]  = random.randint(80, 250)     # mg/kg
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

        print("=" * 60)
        return jsonify({"status": "success", "fields": len(fields)})

    except Exception as e:
        print("Error:", e)
        return jsonify({"status": "error", "message": str(e)}), 500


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
    return render_template_string(HTML)


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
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
