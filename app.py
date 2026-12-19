import csv
import io
import os
import time
from datetime import datetime, timedelta
import cv2
import threading
import atexit
import signal
from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from database.db_handler import DatabaseHandler
from detection.ocr_reader import clean_plate_text
from detection.plate_detector import PlateDetector

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "database", "vehicles.db")
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_indian_plate_number.xml")
CAPTURE_DIR = os.path.join(BASE_DIR, "captured_vehicles")
ASSET_DIR = os.path.join(BASE_DIR, "assets")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
UTILS_DIR = os.path.join(BASE_DIR, "utils")

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "gatepass-secret-key")
app.config["SESSION_PERMANENT"] = False

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

LOGIN_EXEMPT_PATHS = {"/login", "/logout"}

db = DatabaseHandler(DB_PATH)
detector = None
initialized = False
shutdown_handlers_registered = False

# In-memory alert queue for SSE push notifications
_alert_queue = []
_alert_lock = threading.Lock()

def push_alert(alert_dict):
    """Push a real-time alert to the SSE queue (keep last 30)."""
    with _alert_lock:
        _alert_queue.append(alert_dict)
        if len(_alert_queue) > 30:
            _alert_queue.pop(0)


def ensure_directories():
    for folder in [CAPTURE_DIR, ASSET_DIR, LOGS_DIR, UTILS_DIR]:
        os.makedirs(folder, exist_ok=True)


def init_app():
    global initialized
    if initialized:
        return
    ensure_directories()
    threading.Thread(target=_preload_ocr_in_background, daemon=True).start()
    start_detector()
    register_shutdown_handlers()
    initialized = True


def resolve_cascade_path():
    if os.path.exists(CASCADE_PATH):
        return CASCADE_PATH
    fallback = os.path.join(cv2.data.haarcascades, "haarcascade_russian_plate_number.xml")
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError("Haar cascade XML file not found.")


def on_plate_detected(plate_number, confidence, snapshot_filename):
    plate_number = clean_plate_text(plate_number)
    vehicle = db.get_vehicle_by_plate(plate_number)

    if detector and getattr(detector, "scan_registered_only", False) and not vehicle:
        if not (detector.target_plate and detector.target_plate == plate_number):
            return None

    if vehicle:
        permission_status = vehicle["permission_status"].lower()
        status = "GRANTED" if permission_status == "allowed" else "DENIED"
        owner_name = vehicle["owner_name"]
        vehicle_type = vehicle["vehicle_type"]
        message = (
            "Access granted for registered vehicle."
            if status == "GRANTED"
            else "Vehicle found but permission is denied."
        )
    else:
        status = "DENIED"
        owner_name = "Unknown"
        vehicle_type = "Unknown"
        message = "Unknown vehicle detected. Use manual visitor pass to record temporary access."

    db.add_entry_log(
        plate_number,
        owner_name,
        status,
        snapshot_filename,
        vehicle_type=vehicle_type,
    )

    # Push SSE alert
    push_alert({
        "plate": plate_number,
        "owner": owner_name,
        "status": status,
        "message": message,
        "vehicle_type": vehicle_type,
        "time": datetime.now().strftime("%H:%M:%S"),
    })

    return {
        "status": status,
        "owner_name": owner_name,
        "vehicle_type": vehicle_type,
        "message": message,
    }


def _preload_ocr_in_background():
    try:
        from detection import ocr_reader
        ocr_reader.init_reader()
    except Exception:
        pass


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("logged_in"):
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["logged_in"] = True
            session["username"] = username
            flash("Welcome back, Administrator.")
            return redirect(url_for("dashboard"))
        flash("Invalid credentials. Please try again.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Session terminated.")
    return redirect(url_for("login"))


def start_detector():
    global detector
    cascade_path = resolve_cascade_path()
    if detector is None:
        detector = PlateDetector(
            cascade_path,
            CAPTURE_DIR,
            event_callback=on_plate_detected,
            match_callback=db.get_vehicle_by_plate,
        )
    if not getattr(detector, "running", False):
        detector.start()
    detector.scan_registered_only = False
    detector.latest_status = {
        "vehicle_number": "-",
        "status": "RUNNING",
        "owner_name": "-",
        "vehicle_type": "-",
        "message": "Monitoring camera feed...",
        "confidence": 0.0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_path": None,
        "target_plate": detector.target_plate,
        "running": True,
    }


def stop_detector():
    global detector
    if detector is None:
        return
    if getattr(detector, "running", False):
        detector.stop()
    if detector.latest_status is None:
        detector.latest_status = {}
    detector.latest_status.update({
        "status": "PAUSED",
        "message": "Detection stopped.",
        "running": False,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_plate": detector.target_plate,
    })


def register_shutdown_handlers():
    global shutdown_handlers_registered
    if shutdown_handlers_registered:
        return
    shutdown_handlers_registered = True
    atexit.register(stop_detector)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda signum, frame: stop_detector())
        except Exception:
            pass


@app.before_request
def prepare_system():
    init_app()
    path = request.path
    if path in LOGIN_EXEMPT_PATHS or path.startswith("/static/"):
        return
    if not session.get("logged_in"):
        if path.startswith("/api/"):
            return jsonify({"error": "authentication_required"}), 401
        return redirect(url_for("login"))


# ── Frame streaming with watchdog reconnect ─────────────────────────────────
_FRAME_TIMEOUT = 5.0   # seconds before we declare stream stale

def gen_frames():
    """
    Yield MJPEG frames. If the detector stalls for more than _FRAME_TIMEOUT
    seconds we emit a synthetic "no signal" JPEG so the browser <img> tag
    never freezes.
    """
    no_signal_jpeg = _make_no_signal_frame()
    last_frame_time = time.monotonic()

    while True:
        frame = detector.get_frame() if detector else None

        if frame:
            last_frame_time = time.monotonic()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        else:
            elapsed = time.monotonic() - last_frame_time
            if elapsed > _FRAME_TIMEOUT:
                # Push a placeholder so the browser img tag refreshes
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + no_signal_jpeg + b"\r\n"
            time.sleep(0.08)
            continue

        time.sleep(0.033)   # ~30 fps cap


def _make_no_signal_frame() -> bytes:
    """Render a dark 640x360 'No Signal' placeholder as JPEG bytes."""
    import numpy as np
    h, w = 360, 640
    img = np.zeros((h, w, 3), dtype="uint8")
    img[:] = (18, 18, 28)          # near-black background
    cv2.putText(img, "NO CAMERA SIGNAL", (w // 2 - 195, h // 2 - 12),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (80, 80, 100), 2)
    cv2.putText(img, "Waiting for camera feed...", (w // 2 - 155, h // 2 + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 80), 1)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


@app.route("/")
def dashboard():
    latest = detector.latest_status if detector else {}
    stats = db.get_stats()
    vehicles = db.list_vehicles(limit=7)
    tracked_plate = detector.target_plate if detector else None
    analytics = db.get_daily_entry_counts(30)
    return render_template(
        "dashboard.html",
        latest=latest,
        stats=stats,
        vehicles=vehicles,
        tracked_plate=tracked_plate,
        analytics=analytics,
    )


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/latest_image")
def latest_image():
    if detector is None:
        return "", 503
    frame = detector.get_frame()
    if not frame:
        return "", 204
    return Response(frame, mimetype="image/jpeg")


@app.route("/register", methods=["GET", "POST"])
def vehicle_registration():
    vehicles = db.list_vehicles(limit=200)
    if request.method == "POST":
        vehicle_number = clean_plate_text(request.form.get("vehicle_number", ""))
        owner_name = request.form.get("owner_name", "").strip()
        vehicle_type = request.form.get("vehicle_type", "Car").strip()
        permission_status = request.form.get("permission_status", "allowed").strip().lower()
        if not vehicle_number or not owner_name:
            flash("Please provide vehicle number and owner name.")
            return redirect(url_for("vehicle_registration"))
        db.add_vehicle(vehicle_number, owner_name, vehicle_type, permission_status)
        flash(f"Vehicle {vehicle_number} registered successfully.")
        return redirect(url_for("vehicle_registration"))
    prefill_plate = request.args.get("vehicle_number", "")
    return render_template("vehicle_registration.html", prefill_plate=prefill_plate, vehicles=vehicles)


@app.route("/delete-vehicle/<int:vehicle_id>")
def delete_vehicle(vehicle_id):
    db.delete_vehicle(vehicle_id)
    flash("Vehicle removed from database.")
    return redirect(url_for("vehicle_registration"))


@app.route("/api/toggle-scan", methods=["POST"])
def toggle_scan():
    if detector is None:
        return jsonify({"ok": False, "error": "detector_unavailable"}), 503
    detector.scan_registered_only = not getattr(detector, "scan_registered_only", False)
    return jsonify({"ok": True, "scan_registered_only": detector.scan_registered_only})


@app.route("/manual-entry", methods=["GET", "POST"])
def manual_entry():
    if request.method == "POST":
        visitor_name = request.form.get("visitor_name", "").strip()
        phone = request.form.get("phone", "").strip()
        vehicle_number = clean_plate_text(request.form.get("vehicle_number", ""))
        id_type = request.form.get("id_type", "").strip()
        purpose = request.form.get("purpose", "").strip()
        if not visitor_name or not phone or not vehicle_number or not purpose:
            flash("Please fill all required fields for visitor pass.")
            return redirect(url_for("manual_entry"))
        db.add_visitor_pass(visitor_name, phone, vehicle_number, id_type, purpose)
        flash("Visitor pass created successfully.")
        return redirect(url_for("manual_entry"))
    recent_passes = db.list_visitor_passes(limit=10)
    return render_template("manual_entry.html", recent_passes=recent_passes)


@app.route("/logs")
def logs():
    search_query = request.args.get("search", "").strip()
    status_filter = request.args.get("status", "").strip()
    logs = db.list_logs(search=search_query if search_query else None, status=status_filter if status_filter else None)
    return render_template("logs.html", logs=logs)


@app.route("/captures/<path:filename>")
def captured_image(filename):
    return send_from_directory(CAPTURE_DIR, filename)


@app.route("/api/latest-status")
def latest_status():
    latest = detector.latest_status if detector else {
        "vehicle_number": "-",
        "owner_name": "-",
        "vehicle_type": "-",
        "status": "INITIALIZING",
        "message": "Starting the gate pass detection service.",
        "confidence": 0.0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_path": None,
        "target_plate": None,
        "running": False,
    }
    if detector:
        latest["target_plate"] = detector.target_plate
        latest["running"] = getattr(detector, "running", False)
    return jsonify(latest)


@app.route("/api/scan-status")
def scan_status():
    if detector is None:
        return jsonify({"scan_registered_only": False})
    return jsonify({"scan_registered_only": getattr(detector, "scan_registered_only", False)})


@app.route("/api/detector-control", methods=["POST"])
def detector_control():
    if detector is None:
        return jsonify({"ok": False, "error": "detector_unavailable"}), 503
    payload = request.get_json(silent=True) or {}
    action = payload.get("action", request.form.get("action", "")).strip().lower()
    if action == "start":
        start_detector()
        return jsonify({"ok": True, "running": True})
    if action == "stop":
        stop_detector()
        return jsonify({"ok": True, "running": False})
    return jsonify({"ok": False, "error": "invalid_action"}), 400


@app.route("/api/detector-status")
def detector_status():
    return jsonify({
        "running": getattr(detector, "running", False),
        "scan_registered_only": getattr(detector, "scan_registered_only", False),
    })


@app.route("/api/stats")
def api_stats():
    return jsonify(db.get_stats())


@app.route("/download-report")
def download_report():
    period = request.args.get("period", "today")
    today = time.strftime("%Y-%m-%d")
    if period == "5days":
        start_date = (datetime.strptime(today, "%Y-%m-%d") - timedelta(days=4)).strftime("%Y-%m-%d")
    elif period == "1month":
        start_date = (datetime.strptime(today, "%Y-%m-%d") - timedelta(days=29)).strftime("%Y-%m-%d")
    else:
        start_date = today
    rows = db.get_report_rows(start_date, today)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Entry Time", "Exit Time", "Plate", "Owner", "Type", "Status", "Image Path"])
    for row in rows:
        writer.writerow([
            row.get("entry_time", ""),
            row.get("exit_time", ""),
            row.get("vehicle_number", ""),
            row.get("owner_name", ""),
            row.get("vehicle_type", ""),
            row.get("status", ""),
            row.get("image_path", ""),
        ])
    csv_data = output.getvalue()
    output.close()
    filename = f"gatepass_report_{period}_{today}.csv"
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/delete-log/<int:log_id>")
def delete_log(log_id):
    db.delete_entry_log(log_id)
    flash("Entry log deleted.")
    return redirect(url_for("logs"))


@app.route("/track-plate", methods=["POST"])
def track_plate():
    target_plate = clean_plate_text(request.form.get("target_plate", ""))
    if target_plate and detector:
        detector.set_target_plate(target_plate)
        flash(f"Now tracking plate: {target_plate}")
    else:
        flash("Enter a valid plate number to track.")
    return redirect(url_for("dashboard"))


# ── Gate Control ─────────────────────────────────────────────────────────────
gate_status = {
    "status": "closed",
    "last_action": None,
    "last_action_time": None,
    "action_count": 0,
}


@app.route("/api/gate-control", methods=["POST"])
def api_gate_control():
    global gate_status
    try:
        data = request.get_json()
        action = data.get("action", "").lower()
        if action not in ["open", "close"]:
            return jsonify({"success": False, "message": "Invalid action."})
        gate_status["status"] = action
        gate_status["last_action"] = action.capitalize()
        gate_status["last_action_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        gate_status["action_count"] += 1
        db.add_entry_log(
            vehicle_number="GATE_CONTROL",
            owner_name="System",
            status=f"Gate {action.upper()} by Admin",
            image_path=None,
            vehicle_type="Gate",
        )
        return jsonify({
            "success": True,
            "message": f"Gate {action}ed successfully",
            "status": gate_status["status"],
            "timestamp": gate_status["last_action_time"],
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@app.route("/api/gate-status")
def api_gate_status():
    return jsonify(gate_status)


# ── Server-Sent Events: real-time alerts ─────────────────────────────────────
@app.route("/api/alerts-stream")
def alerts_stream():
    """SSE endpoint for live detection alerts."""
    def event_generator():
        sent_count = 0
        while True:
            with _alert_lock:
                current_len = len(_alert_queue)
            if current_len > sent_count:
                for alert in _alert_queue[sent_count:current_len]:
                    import json
                    yield f"data: {json.dumps(alert)}\n\n"
                sent_count = current_len
            else:
                yield ": heartbeat\n\n"
            time.sleep(1.5)
    return Response(event_generator(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    ensure_directories()
    start_detector()
    app.run(host="0.0.0.0", port=5000, debug=False)
