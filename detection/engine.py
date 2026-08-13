"""
Real-time behaviour-detection engine.

Runs the full inference loop in a background thread:
    1. Capture a frame from the configured camera.
    2. Run YOLO11s (object detection + tracking) to find people and items.
    3. Run a dedicated YOLO11n "fighting" classifier on each frame.
    4. Run MediaPipe Pose to detect head-down / sleeping posture.
    5. Run MediaPipe FaceMesh + solvePnP to estimate head yaw → distracted.
    6. Fuse the four signals, render an annotated frame, log to CSV, fire alerts.

The most recent JPEG-encoded frame and a stats snapshot are published under
locks for the Flask layer to stream.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import threading
import time
import cv2
import numpy as np
from collections import deque, Counter
from datetime import datetime

logger = logging.getLogger("smart_classroom.engine")

import torch
from ultralytics import YOLO

from detection.behavior_logic import (
    find_nearest_person_id, find_persons_in_fight_box, get_center,
)
from detection.pose_detector  import PoseDetector
from detection.pose_behavior  import detect_pose_behavior
from detection.head_pose      import HeadPoseDetector
from utils.alert              import trigger_alert
from utils.camera             import start_camera
from simple_csv_logger        import init_csv, log_to_csv
import config

# ── Constants ────────────────────────────────────────────────────────────────
ALERT_TRIGGERS = config.ALERT_BEHAVIORS

# BGR colours used in the live overlay
CV2_COLORS = {
    "attentive":   (63,  185,  80),    # green
    "using_phone": (250, 152,  58),    # orange
    "distracted":  (52,  168, 224),    # amber/blue
    "sleeping":    (84,  96,  250),    # red
    "fighting":    (60,  60,  255),    # deep red
}

OBJECT_MODEL_PATH = "yolo11s.pt"
FIGHT_MODEL_PATH  = "models/fighting_model_yolo11n.pt"
FRAME_PROCESS_STRIDE = 2   # run heavy inference every Nth frame


def _make_placeholder(text: str = "Initialising models…") -> bytes:
    """Render a dark, centred message shown before the first real frame."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Subtle gradient backdrop
    for y in range(480):
        img[y, :] = (int(8 + y * 0.02),) * 3
    cv2.putText(
        img, text, (130, 240),
        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (160, 170, 190), 2, cv2.LINE_AA,
    )
    _, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes()


class DetectionEngine:
    """Owns the inference thread, the camera, and the shared state."""

    def __init__(self) -> None:
        self._lock           = threading.Lock()
        self._frame_jpeg: bytes | None = None
        self._stats: dict     = {
            "behavior_count":   {k: 0 for k in CV2_COLORS},
            "student_status":   [],
            "alerts":           [],
            "total_alerts":     0,
            "fps":              0,
            "session_elapsed":  0,
            "model_loaded":     False,
        }
        self._alert_log:        deque = deque(maxlen=100)
        self._last_logged:      dict[str, float] = {}
        self._behavior_history: deque = deque(maxlen=30)
        self._behavior_smoothing: dict[int, deque] = {}
        self._last_phone_seen:      dict[int, float] = {}
        self._phone_to_ear_streak:  dict[int, int]   = {}
        self._last_snapshot:    float = 0.0
        self._running:          bool  = False

        self.tracker_to_student: dict[int, str] = {}
        self.next_student_num:   int = 1
        self.behavior_count      = {k: 0 for k in CV2_COLORS}
        self.total_alerts        = 0
        self.start_time          = time.time()
        self.fps_last            = time.time()
        self.fps_frames          = 0
        self.fps                 = 0
        self.frame_count         = 0
        self.device              = "cuda:0" if torch.cuda.is_available() else "cpu"

        # Pre-publish a placeholder so the browser has something to display.
        self._frame_jpeg = _make_placeholder("Initialising models…")
        init_csv()
        logger.info("Detection engine constructed (device=%s)", self.device)

    # ── Public lifecycle ───────────────────────────────────────────────────
    def start(self) -> None:
        """Spawn the worker thread that loads models and runs inference."""
        t = threading.Thread(target=self._load_and_run, daemon=True, name="detect")
        t.start()

    def stop(self) -> None:
        """Signal the worker to exit and release the camera."""
        self._running = False
        if hasattr(self, "cap") and self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass

    # ── Public read API (called from Flask threads) ───────────────────────
    def get_frame_jpeg(self) -> bytes:
        with self._lock:
            return self._frame_jpeg or _make_placeholder()

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def get_behavior_history(self) -> list:
        with self._lock:
            return list(self._behavior_history)

    # ── Internal ───────────────────────────────────────────────────────────
    def _load_and_run(self) -> None:
        try:
            logger.info("Loading object model  : %s", OBJECT_MODEL_PATH)
            self.object_model       = YOLO(OBJECT_MODEL_PATH).to(self.device)

            logger.info("Loading fighting model: %s", FIGHT_MODEL_PATH)
            self.fighting_model     = YOLO(FIGHT_MODEL_PATH).to(self.device)

            logger.info("Loading pose + head-pose detectors…")
            self.pose_detector      = PoseDetector()
            self.head_pose_detector = HeadPoseDetector()

            logger.info("Opening camera index %d…", config.CAMERA_INDEX)
            self.cap = start_camera(config.CAMERA_INDEX)

            with self._lock:
                self._stats["model_loaded"] = True
            self._running = True
            logger.info("Engine ready. Starting inference loop.")
            self._run()
        except Exception as e:
            logger.exception("Fatal error in engine thread: %s", e)
            self._frame_jpeg = _make_placeholder("Engine failed to start")

    def _smoothed_behavior(self, tid: int, raw_behavior: str) -> str:
        """
        Vote over the last ``BEHAVIOR_SMOOTHING_FRAMES`` processed frames for
        this tracked person, so a single noisy frame can't flip their
        displayed/logged behaviour on its own.
        """
        hist = self._behavior_smoothing.setdefault(
            tid, deque(maxlen=config.BEHAVIOR_SMOOTHING_FRAMES)
        )
        hist.append(raw_behavior)
        return Counter(hist).most_common(1)[0][0]

    def _log_alert(self, behavior: str, student_label: str, confidence: float = 0.9) -> None:
        now  = time.time()
        key  = f"{student_label}_{behavior}"
        if now - self._last_logged.get(key, 0) < config.ALERT_LOG_COOLDOWN_SECONDS:
            return
        self._last_logged[key] = now
        self.total_alerts += 1
        log_to_csv(behavior, confidence, student_label)
        self._alert_log.append({
            "time":     datetime.now().strftime("%H:%M:%S"),
            "student":  student_label,
            "behavior": behavior,
        })

    def _run(self) -> None:
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            self.frame_count += 1
            if self.frame_count % FRAME_PROCESS_STRIDE != 0:
                self._publish(frame, student_status=None)
                time.sleep(0.005)
                continue

            # ── YOLO tracking ──────────────────────────────────────────────
            results = self.object_model.track(frame, persist=True, verbose=False)
            tracked_persons: dict[int, dict] = {}
            other_objects:   list[tuple]      = []

            for r in results:
                for box in r.boxes:
                    cls   = int(box.cls[0])
                    conf  = float(box.conf[0])
                    label = self.object_model.names[cls]
                    if conf < config.OBJECT_CONF_OVERRIDES.get(label, config.CONFIDENCE_THRESHOLD):
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    if label == "person":
                        if (y2 - y1) < config.MIN_PERSON_BOX_HEIGHT:
                            continue
                        tid = int(box.id[0]) if box.id is not None else None
                        if tid is None:
                            continue
                        if tid not in self.tracker_to_student:
                            self.tracker_to_student[tid] = f"Student {self.next_student_num}"
                            self.next_student_num += 1
                        tracked_persons[tid] = {
                            "box":      (x1, y1, x2, y2),
                            "center":   ((x1 + x2) // 2, (y1 + y2) // 2),
                            "behavior": "attentive",
                        }
                    else:
                        other_objects.append((label, (x1, y1, x2, y2), conf))

            # ── Map objects → nearest person ──────────────────────────────
            now = time.time()
            for label, box, conf in other_objects:
                nearest_id = find_nearest_person_id(
                    get_center(box), tracked_persons, max_dist=config.OBJECT_ASSOC_MAX_DIST
                )
                if nearest_id is None:
                    continue
                if label == "cell phone":
                    tracked_persons[nearest_id]["behavior"] = "using_phone"
                    self._last_phone_seen[nearest_id] = now
                elif label == "laptop":
                    tracked_persons[nearest_id]["behavior"] = "distracted"

            # ── Pose → phone-to-ear ─────────────────────────────────────────
            # Catches phone calls the object detector misses because the
            # phone itself is occluded by the hand/head in that posture.
            # Trusted via EITHER a recent actual phone sighting (fast path)
            # OR the pose being sustained for PHONE_TO_EAR_SUSTAIN_FRAMES
            # (slow path) — the object detector often never sees the phone
            # at all in this pose, so the fast path alone under-detects.
            pose_results = self.pose_detector.detect_pose(frame)
            self.pose_detector.draw_pose(frame, pose_results)
            nose_px  = self.pose_detector.get_nose_pixel(pose_results, frame.shape)
            head_pos = self.pose_detector.get_head_position(pose_results)

            pose_person_id = (
                find_nearest_person_id(nose_px, tracked_persons, max_dist=300) if nose_px else None
            )
            if pose_person_id is not None:
                if self.pose_detector.is_phone_to_ear(pose_results):
                    streak = self._phone_to_ear_streak.get(pose_person_id, 0) + 1
                    self._phone_to_ear_streak[pose_person_id] = streak
                    last_seen    = self._last_phone_seen.get(pose_person_id, 0.0)
                    corroborated = now - last_seen <= config.PHONE_CORROBORATION_WINDOW_SECONDS
                    sustained    = streak >= config.PHONE_TO_EAR_SUSTAIN_FRAMES
                    if corroborated or sustained:
                        tracked_persons[pose_person_id]["behavior"] = "using_phone"
                else:
                    self._phone_to_ear_streak[pose_person_id] = 0

            # ── Pose → sleeping ────────────────────────────────────────────
            if head_pos and nose_px:
                nose_y, shoulder_y = head_pos
                if detect_pose_behavior(nose_y, shoulder_y, margin=config.SLEEP_MARGIN) == "sleeping":
                    nearest_id = find_nearest_person_id(nose_px, tracked_persons, max_dist=300)
                    if nearest_id is not None and tracked_persons[nearest_id]["behavior"] != "using_phone":
                        tracked_persons[nearest_id]["behavior"] = "sleeping"

            # ── Head pose → distracted ─────────────────────────────────────
            for face_center, yaw, is_distracted in self.head_pose_detector.detect(frame):
                if is_distracted:
                    nearest_id = find_nearest_person_id(face_center, tracked_persons, max_dist=200)
                    if nearest_id is not None and tracked_persons[nearest_id]["behavior"] == "attentive":
                        tracked_persons[nearest_id]["behavior"] = "distracted"
                direction = f"{'R' if yaw > 0 else 'L'} {abs(yaw):.0f}°"
                cv2.putText(
                    frame, direction, (face_center[0] - 20, face_center[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 140, 255) if is_distracted else (180, 180, 180), 1, cv2.LINE_AA,
                )

            # ── Fighting detection ─────────────────────────────────────────
            for r in self.fighting_model(frame, verbose=False):
                for box in r.boxes:
                    cls  = int(box.cls[0])
                    conf = float(box.conf[0])
                    if conf < config.FIGHT_CONF_THRESHOLD:
                        continue
                    label = self.fighting_model.names[cls]
                    if label == "fighting" and len(tracked_persons) >= 2:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        fight_pids = find_persons_in_fight_box((x1, y1, x2, y2), tracked_persons)
                        heights = [
                            tracked_persons[pid]["box"][3] - tracked_persons[pid]["box"][1]
                            for pid in fight_pids if pid in tracked_persons
                        ]
                        if len(heights) >= 2 and max(heights) > 1.5 * min(heights):
                            continue
                        for pid in fight_pids:
                            if pid in tracked_persons:
                                tracked_persons[pid]["behavior"] = "fighting"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
                        cv2.putText(
                            frame, f"FIGHTING {conf:.2f}",
                            (x1, max(y1 - 10, 25)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA,
                        )

            # ── Draw boxes, accumulate counts, fire alerts ────────────────
            for stale_tid in set(self._behavior_smoothing) - set(tracked_persons):
                del self._behavior_smoothing[stale_tid]
            for stale_tid in set(self._last_phone_seen) - set(tracked_persons):
                del self._last_phone_seen[stale_tid]
            for stale_tid in set(self._phone_to_ear_streak) - set(tracked_persons):
                del self._phone_to_ear_streak[stale_tid]

            student_status = []
            for tid, pdata in tracked_persons.items():
                x1, y1, x2, y2 = pdata["box"]
                behavior       = self._smoothed_behavior(tid, pdata["behavior"])
                student_label  = self.tracker_to_student.get(tid, f"S{tid}")
                color          = CV2_COLORS.get(behavior, (180, 180, 180))

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, f"{student_label}: {behavior.replace('_', ' ')}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
                )

                self.behavior_count[behavior] = self.behavior_count.get(behavior, 0) + 1

                if behavior in ALERT_TRIGGERS:
                    self._log_alert(behavior, student_label, confidence=0.9)
                    trigger_alert()

                student_status.append({"label": student_label, "behavior": behavior})

            # ── FPS ────────────────────────────────────────────────────────
            self.fps_frames += 1
            now = time.time()
            if now - self.fps_last >= 1.0:
                self.fps = self.fps_frames
                self.fps_frames = 0
                self.fps_last = now

            # ── Behavior history snapshot (every 5 s) ──────────────────────
            if now - self._last_snapshot >= 5.0:
                self._last_snapshot = now
                snapshot = {
                    "t": datetime.now().strftime("%H:%M:%S"),
                    **{k: sum(1 for s in student_status if s["behavior"] == k)
                       for k in CV2_COLORS},
                }
                self._behavior_history.append(snapshot)

            self._publish(frame, student_status=student_status)

    def _publish(self, frame, student_status: list | None = None) -> None:
        """Encode ``frame`` and update the shared state snapshot.

        ``student_status`` may be None when called from the lightweight
        "skip-frame" path (no detection was run this iteration); the
        previously published list is kept in that case.
        """
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        with self._lock:
            self._frame_jpeg = jpeg.tobytes()
            self._stats = {
                "behavior_count":   dict(self.behavior_count),
                "student_status":   student_status if student_status is not None else self._stats.get("student_status", []),
                "alerts":           list(self._alert_log),
                "total_alerts":     self.total_alerts,
                "fps":              self.fps,
                "session_elapsed":  int(time.time() - self.start_time),
                "model_loaded":     self._stats.get("model_loaded", True),
            }
