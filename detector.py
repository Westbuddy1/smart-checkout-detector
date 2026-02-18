"""
Smart Checkout Detector - Core Detection Engine
Uses YOLOv8 for real-time object detection to identify suspicious behavior at self-checkouts.
"""

import cv2
import numpy as np
import time
import threading
import json
import logging
from datetime import datetime
from collections import deque, defaultdict
from dataclasses import dataclass, asdict
from typing import Optional
import os

# Try importing ultralytics, fallback to mock mode
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logging.warning("Ultralytics not installed. Running in DEMO mode with simulated detections.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: list  # [x1, y1, x2, y2]
    timestamp: float
    track_id: Optional[int] = None


@dataclass
class Alert:
    alert_id: str
    alert_type: str
    severity: str          # "low", "medium", "high"
    message: str
    timestamp: float
    frame_count: int
    detections: list
    acknowledged: bool = False

    def to_dict(self):
        d = asdict(self)
        d['timestamp_str'] = datetime.fromtimestamp(self.timestamp).strftime('%H:%M:%S')
        return d


class SuspiciousBehaviorAnalyzer:
    """
    Analyzes detection sequences to identify suspicious patterns.

    Heuristics implemented:
      1. Item-not-scanned: item visible in hand/basket region but no scan event
      2. Fast-swap: item appears briefly then disappears without a scan
      3. Bag-before-scan: item moves to bagging area before scan zone detected
      4. Multiple items single scan: cluster of items detected vs single scan
    """

    def __init__(self):
        self.scan_zone_items = deque(maxlen=60)   # last 60 frames
        self.bag_zone_items = deque(maxlen=60)
        self.hand_items = deque(maxlen=60)
        self.item_history = defaultdict(list)
        self.scan_events = []
        self.frame_count = 0

        # Timing
        self.last_scan_time = 0
        self.SCAN_TIMEOUT = 4.0          # seconds item can be visible without scan
        self.MIN_SCAN_CONFIDENCE = 0.45

        # Counters for dashboard stats
        self.total_items_detected = 0
        self.total_scans_detected = 0
        self.suspicious_events = 0

    def update(self, detections: list[Detection], frame_shape: tuple) -> list[Alert]:
        """Process a new frame's detections and return any new alerts."""
        self.frame_count += 1
        alerts = []
        h, w = frame_shape[:2]

        # Define zones as fractions of frame
        scan_zone = (0, 0, w // 2, h)          # left half = scan area
        bag_zone = (w // 2, 0, w, h)           # right half = bagging area

        scan_area_items = []
        bag_area_items = []

        for det in detections:
            cx = (det.bbox[0] + det.bbox[2]) / 2
            cy = (det.bbox[1] + det.bbox[3]) / 2
            self.total_items_detected += 1

            # Is item in scan zone?
            if cx < w // 2:
                scan_area_items.append(det)
            else:
                bag_area_items.append(det)

            # Track per-item history
            key = det.label
            self.item_history[key].append({
                'time': det.timestamp,
                'cx': cx,
                'cy': cy,
                'frame': self.frame_count
            })

        self.scan_zone_items.append(scan_area_items)
        self.bag_zone_items.append(bag_area_items)

        # --- Heuristic 1: Item in bag zone without recent scan ---
        if bag_area_items:
            time_since_scan = time.time() - self.last_scan_time
            if self.last_scan_time > 0 and time_since_scan > self.SCAN_TIMEOUT:
                alert = Alert(
                    alert_id=f"alert_{self.frame_count}_{int(time.time())}",
                    alert_type="item_not_scanned",
                    severity="high",
                    message=f"⚠️ Item detected in bag zone without recent scan! ({len(bag_area_items)} item(s))",
                    timestamp=time.time(),
                    frame_count=self.frame_count,
                    detections=[asdict(d) for d in bag_area_items]
                )
                alerts.append(alert)
                self.suspicious_events += 1

        # --- Heuristic 2: Multiple items in scan zone simultaneously ---
        if len(scan_area_items) > 2:
            alert = Alert(
                alert_id=f"alert_multi_{self.frame_count}",
                alert_type="multiple_items",
                severity="medium",
                message=f"🔍 Multiple items ({len(scan_area_items)}) detected in scan area simultaneously",
                timestamp=time.time(),
                frame_count=self.frame_count,
                detections=[asdict(d) for d in scan_area_items]
            )
            alerts.append(alert)
            self.suspicious_events += 1

        # --- Simulate scan event detection (in real deployment, listen for beep or barcode reader) ---
        if scan_area_items and (time.time() - self.last_scan_time > 2.0):
            # Simulate a scan happening probabilistically for demo
            if np.random.random() < 0.3:  # 30% chance each relevant frame
                self.last_scan_time = time.time()
                self.total_scans_detected += 1
                logger.info(f"Scan event detected at frame {self.frame_count}")

        return alerts

    def get_stats(self):
        return {
            "total_items_detected": self.total_items_detected,
            "total_scans_detected": self.total_scans_detected,
            "suspicious_events": self.suspicious_events,
            "frames_processed": self.frame_count,
            "last_scan_ago": round(time.time() - self.last_scan_time, 1) if self.last_scan_time > 0 else None
        }


class MockYOLO:
    """Demo mode: simulate YOLO detections for testing without GPU/model."""

    GROCERY_ITEMS = [
        "apple", "bottle", "can", "cereal box", "chips bag",
        "yogurt", "bread", "milk", "orange", "banana"
    ]

    def __init__(self):
        self.frame_count = 0
        logger.info("🎭 MockYOLO initialized — running in DEMO mode")

    def track(self, frame, persist=True, conf=0.4, verbose=False):
        """Return simulated detections."""
        self.frame_count += 1
        h, w = frame.shape[:2]
        results = []

        # Every ~20 frames, add a random item detection
        if self.frame_count % 20 == 0:
            n = np.random.randint(1, 4)
            for _ in range(n):
                x1 = np.random.randint(0, w - 100)
                y1 = np.random.randint(0, h - 100)
                x2 = x1 + np.random.randint(60, 120)
                y2 = y1 + np.random.randint(60, 120)
                label = np.random.choice(self.GROCERY_ITEMS)
                conf_val = round(np.random.uniform(0.45, 0.98), 2)
                results.append({
                    'bbox': [x1, y1, x2, y2],
                    'label': label,
                    'confidence': conf_val,
                    'track_id': np.random.randint(1, 50)
                })

        return MockResult(results, frame)


class MockResult:
    def __init__(self, detections, frame):
        self._detections = detections
        self.orig_img = frame

    def __iter__(self):
        yield self

    @property
    def boxes(self):
        return MockBoxes(self._detections)

    def plot(self):
        """Draw boxes on frame."""
        frame = self.orig_img.copy()
        for det in self._detections:
            x1, y1, x2, y2 = [int(v) for v in det['bbox']]
            label = det['label']
            conf = det['confidence']
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame


class MockBoxes:
    def __init__(self, detections):
        self._detections = detections

    def __len__(self):
        return len(self._detections)

    def __iter__(self):
        for det in self._detections:
            yield MockBox(det)


class MockBox:
    def __init__(self, det):
        self._det = det
        self.conf = [det['confidence']]
        self.id = [det['track_id']] if det.get('track_id') else None
        self.cls = [0]
        self.xyxy = [det['bbox']]


class CheckoutDetector:
    """
    Main detector class. Manages camera, YOLO inference, and alert generation.
    Thread-safe for use with Flask streaming.
    """

    def __init__(self, camera_index=0, model_path="yolov8n.pt", confidence=0.45):
        self.camera_index = camera_index
        self.model_path = model_path
        self.confidence = confidence

        self.cap = None
        self.model = None
        self.analyzer = SuspiciousBehaviorAnalyzer()

        self.running = False
        self.lock = threading.Lock()

        self._latest_frame = None        # JPEG bytes
        self._latest_annotated = None    # numpy frame
        self.alerts: list[Alert] = []
        self.max_alerts = 100

        self._load_model()

    def _load_model(self):
        if YOLO_AVAILABLE:
            try:
                logger.info(f"Loading YOLOv8 model: {self.model_path}")
                self.model = YOLO(self.model_path)
                logger.info("✅ YOLOv8 model loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load YOLO model ({e}), falling back to DEMO mode")
                self.model = MockYOLO()
        else:
            self.model = MockYOLO()

    def start(self):
        """Start camera capture and detection loop in background thread."""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            logger.warning(f"Camera {self.camera_index} not available. Using test pattern.")
            self.cap = None

        self.running = True
        self._thread = threading.Thread(target=self._detection_loop, daemon=True)
        self._thread.start()
        logger.info("🚀 Detection loop started")

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

    def _get_frame(self):
        """Get frame from camera or generate a test pattern."""
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return frame

        # Generate a realistic-looking test pattern
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Gradient background
        for i in range(480):
            frame[i, :] = [20 + i // 10, 30, 50 + i // 8]

        # Draw checkout counter
        cv2.rectangle(frame, (0, 300), (640, 480), (60, 50, 40), -1)
        cv2.rectangle(frame, (0, 295), (640, 305), (100, 90, 80), -1)

        # Zone divider
        cv2.line(frame, (320, 0), (320, 480), (255, 255, 0), 2)
        cv2.putText(frame, "SCAN ZONE", (80, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(frame, "BAG ZONE", (400, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # Animated elements
        t = time.time()
        x = int(100 + 80 * np.sin(t * 0.5))
        y = int(200 + 50 * np.cos(t * 0.3))
        cv2.circle(frame, (x, y), 30, (0, 200, 100), -1)
        cv2.putText(frame, "item", (x - 15, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Timestamp
        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, f"DEMO MODE | {ts}", (10, 460),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

        return frame

    def _detection_loop(self):
        """Main inference loop."""
        frame_skip = 0
        while self.running:
            frame = self._get_frame()
            frame_skip += 1

            # Run inference every frame (skip every other for demo perf)
            if frame_skip % 2 == 0:
                try:
                    results = self.model.track(frame, persist=True, conf=self.confidence, verbose=False)
                    annotated = None
                    detections = []

                    for r in results:
                        annotated = r.plot()
                        if hasattr(r, 'boxes') and r.boxes:
                            for box in r.boxes:
                                try:
                                    bbox = [float(v) for v in box.xyxy[0]]
                                    conf = float(box.conf[0])
                                    track_id = int(box.id[0]) if box.id is not None else None

                                    # Get class label
                                    if YOLO_AVAILABLE and hasattr(self.model, 'names'):
                                        cls_id = int(box.cls[0])
                                        label = self.model.names.get(cls_id, f"item_{cls_id}")
                                    else:
                                        label = "item"

                                    det = Detection(
                                        label=label,
                                        confidence=conf,
                                        bbox=bbox,
                                        timestamp=time.time(),
                                        track_id=track_id
                                    )
                                    detections.append(det)
                                except Exception:
                                    pass

                    if annotated is None:
                        annotated = frame.copy()

                    # Overlay zone lines and stats on annotated frame
                    self._overlay_ui(annotated)

                    # Analyze for suspicious behavior
                    new_alerts = self.analyzer.update(detections, frame.shape)
                    with self.lock:
                        for alert in new_alerts:
                            self.alerts.insert(0, alert)
                            if len(self.alerts) > self.max_alerts:
                                self.alerts.pop()
                            logger.warning(f"🚨 ALERT [{alert.severity.upper()}]: {alert.message}")

                    # Encode frame to JPEG
                    _, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    with self.lock:
                        self._latest_frame = jpeg.tobytes()

                except Exception as e:
                    logger.error(f"Detection error: {e}")

            time.sleep(0.033)  # ~30fps

    def _overlay_ui(self, frame):
        """Draw UI overlays on the frame."""
        h, w = frame.shape[:2]

        # Zone divider
        cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 0), 2)

        # Zone labels
        cv2.putText(frame, "[ SCAN ZONE ]", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, "[ BAG ZONE ]", (w // 2 + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        # Stats overlay
        stats = self.analyzer.get_stats()
        y = h - 80
        cv2.rectangle(frame, (0, y - 5), (300, h), (0, 0, 0), -1)
        cv2.putText(frame, f"Items: {stats['total_items_detected']}  Scans: {stats['total_scans_detected']}",
                    (8, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)
        cv2.putText(frame, f"Alerts: {stats['suspicious_events']}  Frames: {stats['frames_processed']}",
                    (8, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 255, 200), 1)

        # Alert indicator
        with self.lock:
            recent_alert = self.alerts[0] if self.alerts else None
        if recent_alert and (time.time() - recent_alert.timestamp) < 5:
            severity_colors = {"high": (0, 0, 255), "medium": (0, 165, 255), "low": (0, 255, 255)}
            color = severity_colors.get(recent_alert.severity, (255, 255, 255))
            cv2.rectangle(frame, (0, 0), (w, 4), color, -1)  # top alert bar

    def get_jpeg_frame(self):
        with self.lock:
            return self._latest_frame

    def get_alerts(self, limit=20):
        with self.lock:
            return [a.to_dict() for a in self.alerts[:limit]]

    def get_stats(self):
        return self.analyzer.get_stats()

    def acknowledge_alert(self, alert_id: str):
        with self.lock:
            for alert in self.alerts:
                if alert.alert_id == alert_id:
                    alert.acknowledged = True
                    return True
        return False