from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
from flask import Flask, Response, jsonify, render_template, request

from yoga_inference import YogaPoseClassifier, alignment_feedback, display_name


app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

classifier = YogaPoseClassifier(
    model_path=BASE_DIR / "model.h5",
    scaler_path=BASE_DIR / "scaler.pkl",
    label_encoder_path=BASE_DIR / "label_encoder.pkl",
)


SUGGESTIONS = {
    "back": {
        "pose": "Bridge Pose",
        "desc": "Bridge Pose supports gentle spinal extension, glute engagement, and hip opening for back-focused practice.",
    },
    "neck": {
        "pose": "Cat Pose",
        "desc": "Cat Pose encourages slow spinal movement and upper-back awareness that can reduce neck and shoulder tension.",
    },
    "knee": {
        "pose": "Tree Pose",
        "desc": "Tree Pose builds controlled balance and leg stability without fast knee movement.",
    },
    "stress": {
        "pose": "Child Pose",
        "desc": "Child Pose is a calming recovery posture that pairs well with slow breathing and low physical strain.",
    },
    "hip": {
        "pose": "Goddess Pose",
        "desc": "Goddess Pose opens the hips while strengthening the legs and improving pelvis control.",
    },
}


class CameraStream:
    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self.capture: cv2.VideoCapture | None = None
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.running = False
        self.latest_frame: bytes | None = None
        self.last_error: str | None = None
        self.telemetry: dict[str, Any] = {
            "pose": "None",
            "accuracy": 0,
            "confidence": 0.0,
            "status": "Waiting",
            "feedback": "Camera not started.",
            "target_pose": None,
        }

        import mediapipe as mp

        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

    def start(self, target_pose: str | None = None) -> None:
        with self.lock:
            self.telemetry["target_pose"] = display_name(target_pose) if target_pose else None
            if self.running:
                return
            self.running = True
            self.latest_frame = None
            self.last_error = None

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        with self.lock:
            self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        with self.lock:
            self.latest_frame = None
            self.telemetry.update(
                {
                    "pose": "None",
                    "accuracy": 0,
                    "confidence": 0.0,
                    "status": "Waiting",
                    "feedback": "Camera stopped.",
                }
            )

    def get_frame(self) -> bytes | None:
        with self.lock:
            return self.latest_frame

    def get_telemetry(self) -> dict[str, Any]:
        with self.lock:
            data = dict(self.telemetry)
        if self.last_error:
            data["error"] = self.last_error
        return data

    def _run(self) -> None:
        self.capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            self.capture = cv2.VideoCapture(self.camera_index)
        if not self.capture.isOpened():
            with self.lock:
                self.running = False
                self.last_error = "Unable to open webcam."
                self.telemetry["feedback"] = self.last_error
            return

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv2.CAP_PROP_FPS, 30)

        with self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                with self.lock:
                    if not self.running:
                        break
                    target_pose = self.telemetry.get("target_pose")

                ok, frame = self.capture.read()
                if not ok:
                    self._set_error("Unable to read webcam frame.")
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = pose.process(rgb)
                rgb.flags.writeable = True

                if results.pose_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        self.mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=self.mp_styles.get_default_pose_landmarks_style(),
                    )
                    try:
                        prediction = classifier.predict(results.pose_landmarks.landmark)
                        confidence = classifier.target_confidence(prediction, target_pose)
                        status, feedback = alignment_feedback(prediction["pose"], confidence, target_pose)
                        self._set_telemetry(
                            {
                                "pose": prediction["pose"],
                                "accuracy": round(confidence * 100),
                                "confidence": confidence,
                                "status": status,
                                "feedback": feedback,
                                "target_pose": target_pose,
                            }
                        )
                    except Exception as exc:  # Keep stream alive and expose the error in JSON.
                        self._set_error(str(exc))
                else:
                    self._set_telemetry(
                        {
                            "pose": "None",
                            "accuracy": 0,
                            "confidence": 0.0,
                            "status": "Waiting",
                            "feedback": "No body landmarks detected.",
                            "target_pose": target_pose,
                        }
                    )

                self._draw_overlay(frame)
                ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    with self.lock:
                        self.latest_frame = buffer.tobytes()

        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _draw_overlay(self, frame: Any) -> None:
        data = self.get_telemetry()
        text = f"{data.get('pose', 'None')} | {data.get('accuracy', 0)}% | {data.get('status', 'Waiting')}"
        cv2.rectangle(frame, (18, 18), (min(frame.shape[1] - 18, 690), 78), (5, 20, 28), -1)
        cv2.putText(frame, text, (34, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (45, 212, 191), 2, cv2.LINE_AA)

    def _set_telemetry(self, data: dict[str, Any]) -> None:
        with self.lock:
            self.last_error = None
            self.telemetry.update(data)

    def _set_error(self, message: str) -> None:
        with self.lock:
            self.last_error = message
            self.telemetry.update({"status": "Error", "feedback": message})


camera: CameraStream | None = None


def get_camera() -> CameraStream:
    global camera
    if camera is None:
        camera = CameraStream()
    return camera


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/practice")
def practice() -> str:
    target_pose = request.args.get("pose", "").strip() or None
    return render_template("practice.html", target_pose=display_name(target_pose) if target_pose else None)


@app.route("/video_feed")
def video_feed() -> Response:
    target_pose = request.args.get("pose", "").strip() or None
    get_camera().start(target_pose=target_pose)
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


def generate_frames():
    stream = get_camera()
    while True:
        frame = stream.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"


@app.route("/get_data")
def get_data() -> Response:
    return jsonify(get_camera().get_telemetry())


@app.route("/stop_camera", methods=["GET", "POST"])
def stop_camera() -> Response:
    get_camera().stop()
    return jsonify({"ok": True})


@app.route("/suggest", methods=["POST"])
def suggest() -> Response:
    payload = request.get_json(silent=True) or {}
    pain = str(payload.get("pain", "")).strip().lower()
    suggestion = SUGGESTIONS.get(
        pain,
        {
            "pose": "Tree Pose",
            "desc": "Tree Pose is a balanced beginner-friendly recommendation for focus, posture awareness, and controlled alignment.",
        },
    )
    return jsonify(suggestion)


@app.route("/health")
def health() -> Response:
    return jsonify({"ok": True, "model_loaded": classifier.is_loaded})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)
