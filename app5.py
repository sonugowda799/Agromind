#!/usr/bin/env python3
"""
=============================================================
 raspi_CUbe sat  —  OpenCV DNN edition (NO onnxruntime)
=============================================================
 LAND COVER + DHT11 (adafruit_dht / CircuitPython)
  • Upload mode   → serial sent ONCE per uploaded image
  • Camera mode   → serial sent EVERY 10 SECONDS (averaged)
  • DHT11 sensor  → adafruit_dht on board.D3
                    (or Arduino serial "T:25.5,H:60.0")
  • Inference     → cv2.dnn.readNetFromONNX on best.onnx

 Install:
     pip install flask opencv-python pyserial numpy
     pip install adafruit-circuitpython-dht adafruit-blinka

 Export note:
     Export ONNX with opset=12 and simplify for max compatibility:
         yolo export model=best.pt format=onnx opset=12 simplify=True
=============================================================
"""

import base64
import re
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request

# ─────────────────────────── SERIAL (optional) ────────────────────────────
try:
    import serial
    from serial.tools import list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

# ────────── CircuitPython DHT11 via adafruit_dht (board.D3) ───────────────
try:
    import board
    import adafruit_dht
    DHT_LIB_AVAILABLE = True
except ImportError:
    board = None
    adafruit_dht = None
    DHT_LIB_AVAILABLE = False

# ═══════════════════════════ CONFIGURATION ═══════════════════════════════
APP_TITLE     = "raspi_CUbe sat"

MODEL_PATH    = "best.onnx"
IMGSZ         = 640
SERIAL_PORT   = "COM3"
BAUD_RATE     = 9600
CONF_THRES    = 0.25
IOU_THRES     = 0.45
CAMERA_INDEX  = 0
FRAME_W       = 1280
FRAME_H       = 720

CAMERA_SEND_INTERVAL = 10.0
DHT_READ_INTERVAL    = 2.0
DHT_SERIAL_STALE     = 30.0

SENSOR_RE = re.compile(
    r"(?:[Tt][:=]\s*(-?\d+(?:\.\d+)?))|(?:[Hh][:=]\s*(-?\d+(?:\.\d+)?))"
)

FALLBACK_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "Sealake", "background",
]

# ═══════════════════════════ ONNX DETECTOR (OpenCV DNN) ══════════════════
class ONNXDetector:
    """YOLOv8/v11 ONNX inference using ONLY OpenCV DNN."""

    def __init__(self, model_path, conf_thres=0.25, iou_thres=0.45,
                 imgsz=640, class_names=None):
        self.imgsz      = imgsz
        self.conf_thres = conf_thres
        self.iou_thres  = iou_thres

        print(f"[{APP_TITLE}] [CV-DNN] loading {model_path}")
        try:
            self.net = cv2.dnn.readNetFromONNX(model_path)
        except cv2.error as e:
            raise RuntimeError(
                f"OpenCV could not parse {model_path}.\n"
                f"→ Re-export with: yolo export model=best.pt "
                f"format=onnx opset=12 simplify=True\n"
                f"Original error: {e}"
            )

        # ── SAFE backend selection ─────────────────────────────────
        # On Raspberry Pi the pip-installed opencv-python has NO OpenVINO,
        # NO CUDA, NO Vulkan. Passing those IDs "succeeds" silently but
        # blows up inside net.forward() with "Unknown backend identifier".
        # So we ONLY use the plain OpenCV CPU backend here.
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print(f"[{APP_TITLE}] [CV-DNN] using plain OpenCV CPU backend")

        self.class_names = list(class_names) if class_names else list(FALLBACK_CLASSES)
        print(f"[{APP_TITLE}] [CV-DNN] classes ({len(self.class_names)}): "
              f"{self.class_names}")

    @staticmethod
    def _letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
        h, w = img.shape[:2]
        r = min(new_shape[0] / h, new_shape[1] / w)
        new_unpad = (int(round(w * r)), int(round(h * r)))
        dw = (new_shape[1] - new_unpad[0]) / 2
        dh = (new_shape[0] - new_unpad[1]) / 2
        if (w, h) != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=color)
        return img, r, (left, top)

    def _preprocess(self, img_bgr):
        lb, ratio, pad = self._letterbox(img_bgr, (self.imgsz, self.imgsz))
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))           # HWC → CHW  (3, 640, 640)
        x = np.expand_dims(x, 0)                 # CHW → NCHW (1, 3, 640, 640)
        return np.ascontiguousarray(x), ratio, pad

    def _postprocess(self, raw, ratio, pad, orig_shape):
        preds = raw[0]
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T
        boxes_xywh = preds[:, :4]
        scores     = preds[:, 4:]

        class_ids   = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]

        keep = confidences > self.conf_thres
        boxes_xywh  = boxes_xywh[keep]
        confidences = confidences[keep]
        class_ids   = class_ids[keep]

        if len(boxes_xywh) == 0:
            return (np.empty((0, 4), np.float32),
                    np.empty((0,), np.float32),
                    np.empty((0,), np.int32))

        xyxy = np.empty_like(boxes_xywh)
        xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        dw, dh = pad
        xyxy[:, [0, 2]] -= dw
        xyxy[:, [1, 3]] -= dh
        xyxy /= ratio

        h, w = orig_shape
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w)
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h)

        wh = xyxy.copy()
        wh[:, 2] = xyxy[:, 2] - xyxy[:, 0]
        wh[:, 3] = xyxy[:, 3] - xyxy[:, 1]

        idx = cv2.dnn.NMSBoxes(wh.tolist(), confidences.tolist(),
                               self.conf_thres, self.iou_thres)
        if len(idx) == 0:
            return (np.empty((0, 4), np.float32),
                    np.empty((0,), np.float32),
                    np.empty((0,), np.int32))
        idx = np.array(idx).flatten()
        return xyxy[idx], confidences[idx], class_ids[idx].astype(np.int32)

    def __call__(self, img_bgr):
        x, ratio, pad = self._preprocess(img_bgr)
        self.net.setInput(x)                    # NCHW (1, 3, 640, 640)
        out = self.net.forward()
        return self._postprocess(out, ratio, pad, img_bgr.shape[:2])


detector = ONNXDetector(
    MODEL_PATH,
    conf_thres=CONF_THRES,
    iou_thres=IOU_THRES,
    imgsz=IMGSZ,
    class_names=FALLBACK_CLASSES,
)
model = detector
print(f"[{APP_TITLE}] Serial percentage order:", detector.class_names)

app = Flask(__name__)

# ═══════════════════════════ SERIAL MANAGER ══════════════════════════════
class SerialManager:
    def __init__(self):
        self.ser = None
        self.lock = threading.Lock()
        self.port = None

    def connect(self, port, baud=BAUD_RATE):
        if not SERIAL_AVAILABLE:
            return False, "pyserial is not installed"
        with self.lock:
            try:
                if self.ser and self.ser.is_open:
                    self.ser.close()
                self.ser = serial.Serial(port, baud, timeout=0.2)
                self.port = port
                time.sleep(2)
                return True, f"Connected to {port}"
            except Exception as e:
                self.ser = None
                return False, str(e)

    def disconnect(self):
        with self.lock:
            if self.ser:
                try: self.ser.close()
                except Exception: pass
            self.ser = None
            self.port = None

    def is_connected(self):
        return bool(self.ser and self.ser.is_open)

    def send(self, msg: str):
        print(f"[{APP_TITLE}] [SERIAL OUT] {msg}")
        with self.lock:
            if self.ser and self.ser.is_open:
                try:
                    self.ser.write((msg + "\n").encode("ascii"))
                    return True
                except Exception as e:
                    print(f"[{APP_TITLE}] [SERIAL ERROR]", e)
        return False

serial_mgr = SerialManager()

# ═══════════════════════════ DHT11 SENSOR READER ═════════════════════════
class SensorReader:
    def __init__(self):
        self.temp = None
        self.hum  = None
        self.last_update = None
        self.source = "none"
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.dht_device = None
        self._init_dht()

    def _init_dht(self):
        if not DHT_LIB_AVAILABLE:
            print(f"[{APP_TITLE}] [DHT] adafruit_dht / board not available → "
                  "expecting DHT11 via Arduino serial.")
            return
        try:
            self.dht_device = adafruit_dht.DHT11(board.D3, use_pulseio=False)
            self.source = "dht-gpio"
            print(f"[{APP_TITLE}] [DHT] adafruit_dht.DHT11 initialized on board.D3")
        except Exception as e:
            self.dht_device = None
            print(f"[{APP_TITLE}] [DHT] Init error:", e)

    def start(self):
        if self.running: return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.dht_device:
            try: self.dht_device.exit()
            except Exception: pass

    def snapshot(self):
        with self.lock:
            stale = (self.last_update is None
                     or (time.time() - self.last_update) > DHT_SERIAL_STALE)
            return {
                "temperature": self.temp,
                "humidity":    self.hum,
                "last_update": self.last_update,
                "age_sec":     (round(time.time() - self.last_update, 1)
                                if self.last_update else None),
                "stale":       stale,
                "source":      self.source,
                "dht_available": DHT_LIB_AVAILABLE,
                "pin":         "D3" if DHT_LIB_AVAILABLE else None,
            }

    def _set(self, t, h, source):
        with self.lock:
            self.temp = t
            self.hum  = h
            self.last_update = time.time()
            self.source = source

    def _loop(self):
        last_dht_read = 0.0
        while self.running:
            if self.dht_device and (time.time() - last_dht_read) > DHT_READ_INTERVAL:
                last_dht_read = time.time()
                try:
                    t = self.dht_device.temperature
                    h = self.dht_device.humidity
                    if t is not None and h is not None:
                        self._set(round(float(t), 1), round(float(h), 1),
                                  "dht-gpio-D3")
                        print(f"[{APP_TITLE}] [DHT] {t:.1f}°C  {h:.1f}%  (GPIO D3)")
                except RuntimeError as err:
                    print(f"[{APP_TITLE}] [DHT] Reading error: {err}")
                except Exception as e:
                    print(f"[{APP_TITLE}] [DHT] Error:", e)

            ser = serial_mgr.ser
            if ser and ser.is_open and self.dht_device is None:
                try:
                    while ser.in_waiting:
                        raw = ser.readline().decode("ascii",
                                                    errors="ignore").strip()
                        if not raw: continue
                        t, h = self._parse_sensor_line(raw)
                        if t is not None and h is not None:
                            self._set(t, h, "arduino-serial")
                            print(f"[{APP_TITLE}] [DHT] {t:.1f}°C  {h:.1f}%  (serial)")
                except Exception:
                    pass
            time.sleep(0.2)

    @staticmethod
    def _parse_sensor_line(line: str):
        t = h = None
        for m in SENSOR_RE.finditer(line):
            if m.group(1) is not None and t is None: t = float(m.group(1))
            if m.group(2) is not None and h is None: h = float(m.group(2))
        return t, h

sensor_reader = SensorReader()

# ═══════════════════════════ CAMERA MANAGER ══════════════════════════════
class CameraManager:
    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.latest_jpeg = None
        self.latest_info = {
            "percentages": [], "dominant": "None",
            "coverage": 0.0, "detections": 0, "serial_cmd": "",
        }
        self.window_start = None
        self.accumulator = {}
        self.sample_count = 0

    def start(self):
        with self.lock:
            if self.running: return True, "Camera already running"
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            if not self.cap.isOpened():
                self.cap = None
                return False, f"Cannot open camera index {CAMERA_INDEX}"
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            self.running = True
            self.window_start = time.time()
            self.accumulator = {}
            self.sample_count = 0
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            return True, "Camera started"

    def stop(self):
        with self.lock:
            self.running = False
        if self.thread:
            self.thread.join(timeout=2)
            self.thread = None
        if self.cap:
            try: self.cap.release()
            except Exception: pass
            self.cap = None
        return True, "Camera stopped"

    def is_running(self):
        return self.running

    def _average_percentages(self):
        if not self.accumulator:
            return {c: 0.0 for c in model.class_names}
        return {
            c: (sum(self.accumulator[c]) / len(self.accumulator[c]))
               if self.accumulator.get(c) else 0.0
            for c in model.class_names
        }

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.05); continue
            try:
                out = run_inference(frame)
                self.latest_jpeg = base64.b64decode(out["image"])

                pct_map = out["pct_map"]
                for c in model.class_names:
                    self.accumulator.setdefault(c, []).append(pct_map.get(c, 0.0))
                self.sample_count += 1

                self.latest_info = {
                    "percentages":  out["percentages"],
                    "dominant":     out["dominant"],
                    "coverage":     out["coverage"],
                    "detections":   out["detections"],
                    "serial_cmd":   self.latest_info.get("serial_cmd", ""),
                    "samples":      self.sample_count,
                    "seconds_left": max(
                        0, int(CAMERA_SEND_INTERVAL -
                               (time.time() - self.window_start))
                    ),
                }

                if time.time() - self.window_start >= CAMERA_SEND_INTERVAL:
                    avg = self._average_percentages()
                    cmd = build_serial_command(avg)
                    serial_mgr.send(cmd)
                    self.latest_info["serial_cmd"] = cmd
                    self.window_start = time.time()
                    self.accumulator = {}
                    self.sample_count = 0
            except Exception as e:
                print(f"[{APP_TITLE}] [CAMERA INFER ERROR]", e)
                ok2, buf = cv2.imencode(".jpg", frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok2:
                    self.latest_jpeg = buf.tobytes()
            time.sleep(0.01)

camera_mgr = CameraManager()

# ═══════════════════════════ HELPERS ═════════════════════════════════════
def build_serial_command(percent_dict):
    return ",".join(
        str(int(round(percent_dict.get(n, 0.0)))) for n in model.class_names
    )

_PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
    (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
    (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255),
]

def _draw_detections(img, boxes, confs, cls_ids, class_names):
    out = img.copy()
    for (x1, y1, x2, y2), conf, cid in zip(boxes, confs, cls_ids):
        cid = int(cid)
        color = _PALETTE[cid % len(_PALETTE)]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        name = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6),
                      (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out

def run_inference(img_bgr):
    h, w = img_bgr.shape[:2]
    img_area = float(h * w)

    boxes, confs, cls_ids = detector(img_bgr)

    areas, counts, confs_per_class = {}, {}, {}
    for (x1, y1, x2, y2), cf, cid in zip(boxes, confs, cls_ids):
        name = detector.class_names[int(cid)]
        a = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        areas[name]  = areas.get(name, 0.0) + a
        counts[name] = counts.get(name, 0) + 1
        confs_per_class[name] = max(confs_per_class.get(name, 0.0), float(cf))

    total_detected = sum(areas.values())
    percentages = []
    if total_detected > 0:
        for name, a in areas.items():
            percentages.append((name, a / total_detected * 100.0))
        percentages.sort(key=lambda x: x[1], reverse=True)

    coverage = (total_detected / img_area * 100.0) if img_area else 0.0

    annotated = _draw_detections(img_bgr, boxes, confs, cls_ids,
                                 detector.class_names)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    return {
        "percentages": [{"class": n, "percent": round(p, 2),
                         "count": counts.get(n, 0),
                         "max_conf": round(confs_per_class.get(n, 0.0), 3)}
                        for n, p in percentages],
        "pct_map":    {n: p for n, p in percentages},
        "dominant":   percentages[0][0] if percentages else "None",
        "coverage":   round(coverage, 2),
        "detections": int(sum(counts.values())),
        "image":      img_b64,
    }

def dataurl_to_bgr(data_url: str):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return cv2.imdecode(np.frombuffer(base64.b64decode(data_url),
                                      dtype=np.uint8),
                        cv2.IMREAD_COLOR)

# ═══════════════════════════ ROUTES ══════════════════════════════════════
@app.route("/")
def index():
    return render_template_string(HTML_PAGE, app_title=APP_TITLE)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            data_url = payload.get("image", "")
            img = dataurl_to_bgr(data_url) if data_url else None
        else:
            f = request.files.get("image")
            if f is None:
                return jsonify({"ok": False, "error": "no image"}), 400
            img = cv2.imdecode(np.frombuffer(f.read(), np.uint8),
                               cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"ok": False, "error": "cannot decode image"}), 400

        out = run_inference(img)
        cmd = build_serial_command(out["pct_map"])
        serial_mgr.send(cmd)
        out["serial_cmd"] = cmd
        out["ok"] = True
        out["serial_connected"] = serial_mgr.is_connected()
        return jsonify(out)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route("/camera/start", methods=["POST"])
def camera_start():
    ok, msg = camera_mgr.start()
    return jsonify({"ok": ok, "message": msg})

@app.route("/camera/stop", methods=["POST"])
def camera_stop():
    ok, msg = camera_mgr.stop()
    return jsonify({"ok": ok, "message": msg})

@app.route("/camera/status")
def camera_status():
    return jsonify({
        "running": camera_mgr.is_running(),
        **camera_mgr.latest_info,
        "serial_connected": serial_mgr.is_connected(),
    })

def mjpeg_generator():
    while True:
        frame = camera_mgr.latest_jpeg
        if frame is None:
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(blank, f"{APP_TITLE} - camera off", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            ok, buf = cv2.imencode(".jpg", blank)
            frame = buf.tobytes() if ok else b""
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.03)

@app.route("/camera/stream")
def camera_stream():
    return Response(mjpeg_generator(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/sensor")
def sensor():
    return jsonify(sensor_reader.snapshot())

@app.route("/serial/ports")
def serial_ports():
    if not SERIAL_AVAILABLE:
        return jsonify({"available": False, "ports": []})
    ports = [p.device for p in list_ports.comports()]
    return jsonify({"available": True, "ports": ports,
                    "connected": serial_mgr.is_connected(),
                    "current": serial_mgr.port})

@app.route("/serial/connect", methods=["POST"])
def serial_connect():
    port = (request.get_json(silent=True) or {}).get("port", SERIAL_PORT)
    ok, msg = serial_mgr.connect(port)
    return jsonify({"ok": ok, "message": msg})

@app.route("/serial/disconnect", methods=["POST"])
def serial_disconnect():
    serial_mgr.disconnect()
    return jsonify({"ok": True})

# ═══════════════════════════ HTML PAGE ═══════════════════════════════════
HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{{ app_title }}</title>
<style>
  :root{
    --bg:#0f172a;--panel:#1e293b;--panel2:#243044;
    --accent:#38bdf8;--accent2:#22c55e;--text:#e2e8f0;--muted:#94a3b8;
    --temp:#fb923c;--hum:#60a5fa;
  }
  *{box-sizing:border-box}
  body{margin:0;font-family:"Segoe UI",Roboto,Arial,sans-serif;
       background:var(--bg);color:var(--text);padding:24px}
  h1{font-size:22px;margin:0 0 4px}
  .sub{color:var(--muted);font-size:13px;margin-bottom:20px}
  .wrap{display:grid;grid-template-columns:1fr 1fr;gap:20px;max-width:1400px;margin:auto}
  @media(max-width:980px){.wrap{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid #334155;border-radius:14px;padding:18px}
  .card h2{font-size:15px;margin:0 0 14px;color:var(--accent);letter-spacing:.5px}
  .tabs{display:flex;gap:8px;margin-bottom:14px}
  .tab{flex:1;padding:10px;border-radius:10px;border:1px solid #334155;
       background:var(--panel2);color:var(--text);cursor:pointer;font-size:14px}
  .tab.active{background:var(--accent);color:#04263a;border-color:var(--accent);font-weight:600}
  .pane{display:none}.pane.active{display:block}
  img,#preview{width:100%;border-radius:12px;background:#000;display:block}
  #preview,#resultImg,#liveStream{max-height:420px;object-fit:contain}
  input[type=file]{width:100%;padding:10px;background:var(--panel2);
    border:1px dashed #475569;border-radius:10px;color:var(--muted);margin-bottom:10px}
  button.act{width:100%;padding:12px;border:none;border-radius:10px;cursor:pointer;
    background:var(--accent);color:#04263a;font-weight:700;font-size:14px;margin-top:10px}
  button.act:disabled{opacity:.5;cursor:not-allowed}
  button.ghost{background:var(--panel2);color:var(--text);border:1px solid #475569}
  table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}
  th,td{padding:8px 6px;text-align:left;border-bottom:1px solid #334155}
  th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase}
  .bar{height:8px;border-radius:4px;background:var(--accent);min-width:3px}
  .big{font-size:26px;font-weight:800;color:var(--accent2)}
  .cmd{font-family:Consolas,monospace;background:#04263a;color:#4ade80;
       padding:12px;border-radius:10px;font-size:16px;letter-spacing:1px;
       border:1px solid #166534;margin-top:8px;text-align:center;word-break:break-all}
  .row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
  select{flex:1;padding:10px;border-radius:10px;background:var(--panel2);
         color:var(--text);border:1px solid #475569;min-width:140px}
  .dot{width:10px;height:10px;border-radius:50%;background:#ef4444;
       display:inline-block;margin-right:6px}
  .dot.on{background:#22c55e}
  .muted{color:var(--muted);font-size:12px}
  .stat{display:flex;justify-content:space-between;font-size:13px;
        color:var(--muted);margin-top:6px}
  .countdown{font-family:Consolas,monospace;color:#facc15;font-weight:700}
  .sensor-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px}
  .sensor-box{background:var(--panel2);border-radius:12px;padding:16px;
              text-align:center;border:1px solid #334155}
  .sensor-box .label{font-size:12px;color:var(--muted);letter-spacing:.5px;
                     text-transform:uppercase;margin-bottom:6px}
  .sensor-box .value{font-size:32px;font-weight:800}
  .sensor-box .unit{font-size:16px;font-weight:600;color:var(--muted);margin-left:4px}
  .sensor-box.temp .value{color:var(--temp)}
  .sensor-box.hum  .value{color:var(--hum)}
  .sensor-badge{font-size:11px;color:var(--muted);margin-top:8px}
  .sensor-stale{opacity:.5}
</style>
</head>
<body>

<h1>🛰️ {{ app_title }}</h1>
<div class="sub">
  OpenCV DNN inference · Upload → serial once · Camera → serial every 10 s · DHT11 live from GPIO D3
</div>

<div class="wrap">

  <div class="card">
    <h2>🌡️ DHT11 SENSOR (live, board.D3)</h2>
    <div class="sensor-grid" id="sensorGrid">
      <div class="sensor-box temp">
        <div class="label">Temperature</div>
        <div class="value"><span id="tempVal">—</span><span class="unit">°C</span></div>
      </div>
      <div class="sensor-box hum">
        <div class="label">Humidity</div>
        <div class="value"><span id="humVal">—</span><span class="unit">%</span></div>
      </div>
    </div>
    <div class="sensor-badge" id="sensorBadge">Waiting for sensor data…</div>

    <hr style="border-color:#334155;margin:18px 0"/>

    <h2>INPUT SOURCE</h2>
    <div class="tabs">
      <button class="tab active" data-tab="cam">📷 Laptop Camera</button>
      <button class="tab" data-tab="upload">📁 Upload</button>
    </div>

    <div class="pane active" id="pane-cam">
      <img id="liveStream" src="/camera/stream" alt="live"/>
      <div class="row" style="margin-top:10px">
        <button class="act" id="btnCamStart" style="margin:0">▶ START</button>
        <button class="act ghost" id="btnCamStop" style="margin:0">■ STOP</button>
      </div>
      <div class="muted" id="camMsg" style="margin-top:8px">
        Camera not started. Serial sends every 10 s.
      </div>
    </div>

    <div class="pane" id="pane-upload">
      <input type="file" id="fileInput" accept="image/*"/>
      <img id="preview" alt="preview"/>
      <button class="act" id="btnAnalyze" disabled>ANALYZE IMAGE</button>
      <div class="muted" style="margin-top:8px">
        Serial sent once per analyzed image.
      </div>
    </div>

    <hr style="border-color:#334155;margin:18px 0"/>

    <h2>SERIAL LINK</h2>
    <div class="row">
      <span id="serDot" class="dot"></span>
      <select id="portSelect"><option>--</option></select>
      <button class="act" id="btnConnect" style="width:auto;margin:0;padding:10px 16px">Connect</button>
    </div>
    <div class="muted" id="serMsg" style="margin-top:8px">
      Not connected — running in console-only mode.
    </div>
  </div>

  <div class="card">
    <h2>DETECTION RESULT</h2>
    <img id="resultImg" alt="result"/>
    <div class="stat">
      <span>Detections: <b id="detCount">0</b></span>
      <span>Coverage: <b id="coverage">0%</b></span>
    </div>
    <div class="stat">
      <span>Samples in window: <b id="samples">0</b></span>
      <span>Next send in: <b class="countdown" id="countdown">—</b> s</span>
    </div>

    <h2 style="margin-top:18px">DOMINANT CLASS</h2>
    <div class="big" id="dominant">—</div>

    <h2 style="margin-top:18px">LAST SERIAL STATUS SENT</h2>
    <div class="cmd" id="serialCmd">—</div>
    <div class="muted" style="text-align:center;margin-top:4px">
      percentages only (0 if not detected)
    </div>

    <h2 style="margin-top:18px">LAND PERCENTAGES (live)</h2>
    <table>
      <thead><tr><th>Class</th><th>%</th><th></th></tr></thead>
      <tbody id="tbody"><tr><td colspan="3" class="muted">No data yet…</td></tr></tbody>
    </table>
  </div>

</div>

<script>
let busy = false, currentDataURL = null, pollTimer = null;

document.querySelectorAll('.tab').forEach(t=>{
  t.onclick = ()=>{
    document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
    document.querySelectorAll('.pane').forEach(x=>x.classList.remove('active'));
    t.classList.add('active');
    document.getElementById('pane-'+t.dataset.tab).classList.add('active');
  };
});

const fileInput = document.getElementById('fileInput');
const preview   = document.getElementById('preview');
const btnAnalyze= document.getElementById('btnAnalyze');
fileInput.onchange = e=>{
  const f = e.target.files[0]; if(!f) return;
  const rd = new FileReader();
  rd.onload = ev=>{
    currentDataURL = ev.target.result;
    preview.src = currentDataURL;
    btnAnalyze.disabled = false;
  };
  rd.readAsDataURL(f);
};
btnAnalyze.onclick = ()=>{ if(currentDataURL) sendFrame(currentDataURL); };

document.getElementById('btnCamStart').onclick = async ()=>{
  const r = await fetch('/camera/start',{method:'POST'});
  const d = await r.json();
  document.getElementById('camMsg').textContent = d.message;
  if(d.ok && !pollTimer) pollTimer = setInterval(pollStatus, 1000);
};
document.getElementById('btnCamStop').onclick = async ()=>{
  await fetch('/camera/stop',{method:'POST'});
  document.getElementById('camMsg').textContent = 'Camera stopped.';
  if(pollTimer){ clearInterval(pollTimer); pollTimer=null; }
  document.getElementById('countdown').textContent = '—';
};

async function pollStatus(){
  try{
    const r = await fetch('/camera/status');
    const d = await r.json();
    if(d.running){
      render(d);
      document.getElementById('samples').textContent   = d.samples || 0;
      document.getElementById('countdown').textContent = d.seconds_left ?? '—';
    }
  }catch(e){}
}

async function sendFrame(dataURL){
  if(busy) return;
  busy = true;
  try{
    const res = await fetch('/predict',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({image:dataURL})
    });
    const data = await res.json();
    if(!data.ok){ console.error(data.error); return; }
    render(data);
    if(data.image) document.getElementById('resultImg').src =
        'data:image/jpeg;base64,' + data.image;
    document.getElementById('samples').textContent = '1';
    document.getElementById('countdown').textContent = '—';
  }catch(e){ console.error(e); }
  finally{ busy = false; }
}

function render(d){
  document.getElementById('dominant').textContent = d.dominant || '—';
  document.getElementById('detCount').textContent = d.detections || 0;
  document.getElementById('coverage').textContent = (d.coverage || 0) + '%';
  if(d.serial_cmd) document.getElementById('serialCmd').textContent = d.serial_cmd;

  const tb = document.getElementById('tbody');
  tb.innerHTML = '';
  const list = d.percentages || [];
  if(!list.length){
    tb.innerHTML = '<tr><td colspan="3" class="muted">Nothing detected</td></tr>';
    return;
  }
  list.forEach(p=>{
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${p.class}</td>
      <td><b>${p.percent.toFixed(1)}%</b></td>
      <td style="width:90px"><div class="bar" style="width:${Math.max(3,p.percent)}%"></div></td>`;
    tb.appendChild(tr);
  });
}

async function pollSensor(){
  try{
    const r = await fetch('/sensor');
    const d = await r.json();
    const tEl = document.getElementById('tempVal');
    const hEl = document.getElementById('humVal');
    const badge = document.getElementById('sensorBadge');
    const grid  = document.getElementById('sensorGrid');

    if(d.temperature === null && d.humidity === null){
      tEl.textContent = '—';
      hEl.textContent = '—';
      grid.classList.add('sensor-stale');
      badge.textContent = d.dht_available
        ? `Waiting for DHT11 on board.${d.pin || 'D3'}…`
        : 'adafruit_dht not installed — sensor offline.';
    } else {
      tEl.textContent = d.temperature.toFixed(1);
      hEl.textContent = d.humidity.toFixed(1);
      grid.classList.toggle('sensor-stale', d.stale);
      badge.textContent =
        `source: ${d.source}  •  updated ${d.age_sec}s ago` +
        (d.stale ? '  (STALE)' : '');
    }
  }catch(e){}
}
setInterval(pollSensor, 2000);
pollSensor();

async function loadPorts(){
  const r = await fetch('/serial/ports');
  const d = await r.json();
  const sel = document.getElementById('portSelect');
  sel.innerHTML = '';
  if(!d.available){ sel.innerHTML='<option>pyserial not installed</option>'; return; }
  if(!d.ports.length) sel.innerHTML = '<option>No ports found</option>';
  d.ports.forEach(p=>{
    const o=document.createElement('option'); o.value=p; o.textContent=p; sel.appendChild(o);
  });
  setSerialState(d.connected, d.current);
}
function setSerialState(on, port){
  const dot = document.getElementById('serDot');
  dot.classList.toggle('on', !!on);
  document.getElementById('serMsg').textContent = on
    ? `Connected to ${port} @ 9600 baud`
    : 'Not connected — running in console-only mode.';
}
document.getElementById('btnConnect').onclick = async ()=>{
  const port = document.getElementById('portSelect').value;
  const r = await fetch('/serial/connect',{
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({port})
  });
  const d = await r.json();
  setSerialState(d.ok, port);
  document.getElementById('serMsg').textContent = d.message;
};

loadPorts();
</script>
</body>
</html>
"""

# ═══════════════════════════ MAIN ════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print(f"  {APP_TITLE}  (OpenCV DNN — no onnxruntime)")
    print("=" * 60)
    print(f"[{APP_TITLE}] cv2 version: {cv2.__version__}")

    if SERIAL_AVAILABLE:
        print(f"[{APP_TITLE}] pyserial found. Available ports:",
              [p.device for p in list_ports.comports()])
    else:
        print(f"[{APP_TITLE}] [WARN] pyserial not installed → serial output disabled.")

    if DHT_LIB_AVAILABLE:
        print(f"[{APP_TITLE}] adafruit_dht available → DHT11 on board.D3.")
    else:
        print(f"[{APP_TITLE}] adafruit_dht not installed → "
              "install it or use Arduino-serial mode.")

    sensor_reader.start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
