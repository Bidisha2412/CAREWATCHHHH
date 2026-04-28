

import os
import time
import threading
import cv2
from flask import Flask, Response, render_template, jsonify, request
from flask_socketio import SocketIO, emit

from motion_detection import MotionDetector
from inactivity_monitor import InactivityMonitor
from fall_detection import FallDetector
from voice_ai import VoiceAI
from notifier import Notifier
from db import Database

# ------------------------------------------------------------------ #
# Configuration                                                        #
# ------------------------------------------------------------------ #
CAMERA_INDEX         = 0       # 0 = default webcam
INACTIVITY_THRESHOLD = 60      # changed from 30 -> 60 seconds
SENDER_EMAIL         = ""      # your Gmail address
SENDER_PASSWORD      = ""      # Gmail App Password
RECIPIENT_EMAIL      = ""      # caregiver email

# ------------------------------------------------------------------ #
# App bootstrap                                                        #
# ------------------------------------------------------------------ #
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = "serenecare-secret-2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

db                 = Database()
notifier           = Notifier(SENDER_EMAIL, SENDER_PASSWORD, RECIPIENT_EMAIL)
voice_ai           = VoiceAI(model_size="tiny")
motion_detector    = MotionDetector(sensitivity=25, min_area=500)
fall_detector      = FallDetector()
inactivity_monitor = InactivityMonitor(threshold_seconds=INACTIVITY_THRESHOLD)

_camera       = None
_camera_lock  = threading.Lock()
_latest_frame = None
_frame_lock   = threading.Lock()
_system_status = {
    "monitoring": False,
    "camera_ok":  False,
    "inactive_duration": 0,
    "motion": False,
    "fall":   False,
}



# Helper — fire alert to DB + all connected clients                   #

def _fire_alert(message: str, alert_type: str = "general"):
    row_id = db.insert_alert(message, alert_type)
    payload = {
        "id":        row_id,
        "type":      alert_type,
        "message":   message,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    socketio.emit("new_alert", payload)
    print(f"[ALERT] [{alert_type}] {message}")



# Inactivity callback — silent alert, no voice                        #

def _on_inactivity(duration):
    msg = f"No movement detected for {duration:.0f} seconds."
    _fire_alert(msg, "inactivity")
    notifier.send_inactivity_alert(duration)
    # No voice_ai.speak() — silent trigger only

inactivity_monitor.on_alert = _on_inactivity



# Fall callback — alert ONLY, voice announcement REMOVED              #

def _on_fall():
    msg = "Possible fall detected by the monitoring system."
    _fire_alert(msg, "fall")
    notifier.send_fall_alert()
    # voice_ai.speak() intentionally removed — no audio on fall

fall_detector.on_fall = _on_fall



# Background monitoring thread                                         #

def _monitoring_loop():
    global _camera, _latest_frame

    cap = cv2.VideoCapture(CAMERA_INDEX)
    with _camera_lock:
        _camera = cap

    if not cap.isOpened():
        _system_status["camera_ok"] = False
        print("[Monitor] Camera not available — demo mode.")
        _demo_loop()
        return

    _system_status["camera_ok"] = True
    _system_status["monitoring"] = True
    inactivity_monitor.start()

    while _system_status["monitoring"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
        frame, motion = motion_detector.detect(frame)
        frame, fall   = fall_detector.analyse(frame)
        if motion:
            inactivity_monitor.update_motion()
        _system_status["motion"]            = motion
        _system_status["fall"]              = fall
        _system_status["inactive_duration"] = inactivity_monitor.get_inactive_duration()
        with _frame_lock:
            _latest_frame = frame.copy()
        time.sleep(0.03)

    cap.release()


def _demo_loop():
    import numpy as np
    _system_status["monitoring"] = True
    inactivity_monitor.start()
    img = np.zeros((480, 640, 3), dtype="uint8")
    img[:] = (25, 35, 48)
    cv2.putText(img, "No Camera Found",      (140, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 180, 220), 2)
    cv2.putText(img, "Running in demo mode", (130, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 120, 140), 1)
    while _system_status["monitoring"]:
        _system_status["inactive_duration"] = inactivity_monitor.get_inactive_duration()
        with _frame_lock:
            _latest_frame = img.copy()
        time.sleep(1)


threading.Thread(target=_monitoring_loop, daemon=True).start()


# ------------------------------------------------------------------ #
# MJPEG generator                                                      #
# ------------------------------------------------------------------ #
def _generate_frames():
    while True:
        with _frame_lock:
            frame = _latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
        time.sleep(0.04)


# ------------------------------------------------------------------ #
# Routes                                                               #
# ------------------------------------------------------------------ #

@app.route("/")
def login():
    return render_template("login.html")


@app.route("/caregiver")
def caregiver_dashboard():
    return render_template("caregiver_dashboard.html")


@app.route("/patient")
def patient_dashboard():
    return render_template("patient_dashboard.html")


@app.route("/video")
def video_feed():
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/alerts")
def get_alerts():
    return jsonify(db.fetch_alerts(limit=50))


@app.route("/status")
def get_status():
    status = dict(_system_status)
    status["alert_count"] = db.count_alerts()
    return jsonify(status)


@app.route("/voice", methods=["POST"])
def trigger_voice():
    def _interact():
        text, response = voice_ai.interact()
        _fire_alert(f'Voice: "{text}" -> "{response}"', "voice")
    threading.Thread(target=_interact, daemon=True).start()
    return jsonify({"status": "listening"})


@app.route("/clear", methods=["POST"])
def clear_alerts():
    db.clear_alerts()
    socketio.emit("alerts_cleared", {})
    return jsonify({"status": "cleared"})


@app.route("/test_alert", methods=["POST"])
def test_alert():
    _fire_alert("Test alert triggered from dashboard.", "test")
    return jsonify({"status": "ok"})


@app.route("/send_message", methods=["POST"])
def send_message():
    data = request.get_json() or {}
    socketio.emit("caregiver_message", {
        "message":   data.get("message", ""),
        "sender":    data.get("sender",  "Caregiver"),
        "timestamp": time.strftime("%H:%M"),
    })
    return jsonify({"status": "sent"})


# ------------------------------------------------------------------ #
# SocketIO events                                                      #
# ------------------------------------------------------------------ #

@socketio.on("connect")
def on_connect():
    emit("alert_history", db.fetch_alerts(limit=50))
    emit("status_update",  dict(_system_status))


@socketio.on("caregiver_message")
def on_caregiver_message(data):
    socketio.emit("caregiver_message", data)


@socketio.on("sos_trigger")
def on_sos(data):
    patient = data.get("patient", "Patient")
    _fire_alert(f"SOS triggered by {patient}!", "sos")


# ------------------------------------------------------------------ #
# Periodic status broadcast every 3 seconds                           #
# ------------------------------------------------------------------ #
def _broadcast_status():
    while True:
        time.sleep(3)
        socketio.emit("status_update", dict(_system_status))

threading.Thread(target=_broadcast_status, daemon=True).start()


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    import webbrowser

    print("=" * 58)
    print("  SereneCare - Elderly Monitoring System")
    print("  Login Page     ->  http://127.0.0.1:5000/")
    print("  Caregiver View ->  http://127.0.0.1:5000/caregiver")
    print("  Patient View   ->  http://127.0.0.1:5000/patient")
    print("=" * 58)

    def _open_browser():
        time.sleep(2)
        webbrowser.open("http://127.0.0.1:5000/")

    threading.Thread(target=_open_browser, daemon=True).start()
    socketio.run(app, host="0.0.0.0", port=5000, debug=False)
