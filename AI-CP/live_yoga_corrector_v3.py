from __future__ import annotations

import argparse
import time

import cv2
import mediapipe as mp

from yoga_inference import YogaPoseClassifier, alignment_feedback, display_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Desktop real-time yoga posture detector.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--target", default=None, help="Optional target pose, e.g. Tree_Pose or Tree Pose.")
    parser.add_argument("--model", default="model.h5", help="Path to Keras model.h5.")
    parser.add_argument("--scaler", default="scaler.pkl", help="Path to fitted StandardScaler pickle.")
    parser.add_argument("--labels", default="label_encoder.pkl", help="Path to fitted LabelEncoder pickle.")
    return parser.parse_args()


def draw_panel(frame, pose_name: str, accuracy: int, status: str, feedback: str, fps: float) -> None:
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (12, 12), (width - 12, 126), (8, 20, 28), -1)
    cv2.putText(frame, f"Pose: {pose_name}", (28, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (45, 212, 191), 2)
    cv2.putText(frame, f"Confidence: {accuracy}%  Status: {status}", (28, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (width - 150, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(frame, feedback[:96], (28, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (214, 226, 236), 1)


def main() -> None:
    args = parse_args()
    classifier = YogaPoseClassifier(args.model, args.scaler, args.labels)
    classifier.load()

    target_pose = display_name(args.target) if args.target else None
    capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera}.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    capture.set(cv2.CAP_PROP_FPS, 30)

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    pose_name = "None"
    accuracy = 0
    status = "Waiting"
    feedback = "Step fully into frame."
    last_tick = time.perf_counter()
    fps = 0.0

    print("VirtualAsana desktop corrector is running. Press q or Esc to quit.")
    if target_pose:
        print(f"Target pose: {target_pose}")

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ok, frame = capture.read()
                if not ok:
                    print("Unable to read frame from camera.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = pose.process(rgb)
                rgb.flags.writeable = True

                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
                    )
                    prediction = classifier.predict(results.pose_landmarks.landmark)
                    confidence = classifier.target_confidence(prediction, target_pose)
                    pose_name = prediction["pose"]
                    accuracy = round(confidence * 100)
                    status, feedback = alignment_feedback(pose_name, confidence, target_pose)
                else:
                    pose_name = "None"
                    accuracy = 0
                    status = "Waiting"
                    feedback = "No body landmarks detected."

                now = time.perf_counter()
                fps = 1.0 / max(now - last_tick, 1e-6)
                last_tick = now

                draw_panel(frame, pose_name, accuracy, status, feedback, fps)
                cv2.imshow("VirtualAsana Live Yoga Corrector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
