"""
Smart Checkout Detector - Flask Web Dashboard
Provides live video streaming, alert management, and stats API.
"""

import os
import time
import json
import logging
from flask import Flask, Response, render_template, jsonify, request

from detector import CheckoutDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ── Initialize detector ─────────────────────────────────────────────────────
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", 0))
MODEL_PATH   = os.environ.get("MODEL_PATH", "yolov8n.pt")
CONFIDENCE   = float(os.environ.get("CONFIDENCE", 0.45))

detector = CheckoutDetector(
    camera_index=CAMERA_INDEX,
    model_path=MODEL_PATH,
    confidence=CONFIDENCE
)

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


def generate_frames():
    """Generator for MJPEG video stream."""
    blank = _blank_jpeg()
    while True:
        frame = detector.get_jpeg_frame() or blank
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )
        time.sleep(0.033)


def _blank_jpeg():
    """Return a small black JPEG as placeholder."""
    import cv2
    import numpy as np
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(blank, "Starting camera...", (180, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
    _, enc = cv2.imencode(".jpg", blank)
    return enc.tobytes()


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/alerts")
def get_alerts():
    limit = int(request.args.get("limit", 20))
    return jsonify(detector.get_alerts(limit=limit))


@app.route("/api/alerts/acknowledge/<alert_id>", methods=["POST"])
def acknowledge_alert(alert_id):
    success = detector.acknowledge_alert(alert_id)
    return jsonify({"success": success})


@app.route("/api/stats")
def get_stats():
    return jsonify(detector.get_stats())


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "running": detector.running})


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("🛒 Starting Smart Checkout Detector...")
    detector.start()

    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        detector.stop()
        logger.info("Detector stopped.")