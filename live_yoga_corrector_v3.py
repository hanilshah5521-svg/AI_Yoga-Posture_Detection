"""
🧘 Real-Time Yoga Pose Detector
--------------------------------
Requirements:
    pip install mediapipe tensorflow opencv-python scikit-learn numpy

Usage:
    1. Place yoga_pose_model.keras, scaler.pkl, label_encoder.pkl
       in the SAME folder as this script.
    2. Run:  python yoga_pose_detector.py
    3. Press Q to quit.
"""

import os
import sys
import cv2
import pickle
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# ── 1. Load MediaPipe ──────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    pose_module = mp.solutions.pose
    mp_drawing  = mp.solutions.drawing_utils
    print(f"✅ MediaPipe {mp.__version__}")
except Exception as e:
    print(f"❌ MediaPipe import failed: {e}")
    print("   Run:  pip install mediapipe")
    sys.exit(1)

# ── 2. Load TensorFlow ─────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras import layers
    print(f"✅ TensorFlow {tf.__version__}")
except Exception as e:
    print(f"❌ TensorFlow import failed: {e}")
    print("   Run:  pip install tensorflow")
    sys.exit(1)

# ── 3. Load model files ────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(SCRIPT_DIR, "yoga_pose_model.keras")
SCALER_PATH = os.path.join(SCRIPT_DIR, "scaler.pkl")
LE_PATH     = os.path.join(SCRIPT_DIR, "label_encoder.pkl")

for path in [MODEL_PATH, SCALER_PATH, LE_PATH]:
    if not os.path.exists(path):
        print(f"❌ File not found: {path}")
        print("   Make sure all 3 files are in the same folder as this script.")
        sys.exit(1)

scaler = pickle.load(open(SCALER_PATH, "rb"))
le     = pickle.load(open(LE_PATH,     "rb"))

NUM_CLASSES = len(le.classes_)
INPUT_DIM   = 105  # 33 landmarks × 3 coords + 6 angles

# Rebuild model architecture to avoid Keras version mismatch
def build_model(input_dim, num_classes):
    model = tf.keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

print("🔄 Loading model weights...")
try:
    model = build_model(INPUT_DIM, NUM_CLASSES)
    model.load_weights(MODEL_PATH)
    print("✅ Model weights loaded successfully!")
except Exception as e:
    print(f"❌ Failed to load model weights: {e}")
    sys.exit(1)

# Shorten long pose names for display
def short_name(name):
    parts = name.replace("_", " ").split(" or ")
    return parts[0].strip().replace("_", " ")

CLASS_NAMES = [short_name(c) for c in le.classes_]
print(f"✅ {NUM_CLASSES} poses: {CLASS_NAMES}")

# ── 4. Feature extraction helpers ─────────────────────────────────────────────
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    angle = np.abs(
        np.arctan2(c[1]-b[1], c[0]-b[0]) -
        np.arctan2(a[1]-b[1], a[0]-b[0])
    ) * 180.0 / np.pi
    return 360 - angle if angle > 180 else angle

def extract_features(landmarks):
    lm     = landmarks.landmark
    coords = np.array([[l.x, l.y, l.z] for l in lm], dtype=np.float32).flatten()
    angles = np.array([
        calculate_angle([lm[11].x,lm[11].y],[lm[13].x,lm[13].y],[lm[15].x,lm[15].y]),
        calculate_angle([lm[12].x,lm[12].y],[lm[14].x,lm[14].y],[lm[16].x,lm[16].y]),
        calculate_angle([lm[23].x,lm[23].y],[lm[25].x,lm[25].y],[lm[27].x,lm[27].y]),
        calculate_angle([lm[24].x,lm[24].y],[lm[26].x,lm[26].y],[lm[28].x,lm[28].y]),
        calculate_angle([lm[13].x,lm[13].y],[lm[11].x,lm[11].y],[lm[23].x,lm[23].y]),
        calculate_angle([lm[14].x,lm[14].y],[lm[12].x,lm[12].y],[lm[24].x,lm[24].y]),
    ], dtype=np.float32)
    return np.concatenate([coords, angles])

# ── 5. Drawing helpers ─────────────────────────────────────────────────────────
COLORS = [
    (255, 100,  50),
    ( 50, 200, 100),
    ( 50, 150, 255),
    (200,  50, 200),
    (255, 200,  50),
]

def draw_prediction_bar(frame, probs, h, w):
    bar_w   = 180
    bar_x   = w - bar_w - 10
    bar_h   = 30
    gap     = 10
    start_y = h - (NUM_CLASSES * (bar_h + gap)) - 10

    for i, (name, prob) in enumerate(zip(CLASS_NAMES, probs)):
        y      = start_y + i * (bar_h + gap)
        color  = COLORS[i % len(COLORS)]
        fill_w = int(prob * (bar_w - 60))

        cv2.rectangle(frame, (bar_x, y), (bar_x + bar_w, y + bar_h), (40, 40, 40), -1)
        cv2.rectangle(frame, (bar_x, y), (bar_x + fill_w, y + bar_h), color, -1)
        cv2.rectangle(frame, (bar_x, y), (bar_x + bar_w, y + bar_h), (200, 200, 200), 1)
        label = f"{name[:14]}  {prob*100:.0f}%"
        cv2.putText(frame, label, (bar_x + 4, y + bar_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

def draw_top_prediction(frame, pose_name, confidence, w):
    color = (0, 200, 80) if confidence > 0.75 else (0, 165, 255) if confidence > 0.5 else (0, 60, 200)
    cv2.rectangle(frame, (0, 0), (w, 60), (20, 20, 20), -1)
    cv2.putText(frame, pose_name, (15, 40),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{confidence*100:.1f}%", (w - 110, 40),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)

def draw_status(frame, text, h):
    cv2.putText(frame, text, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

# ── 6. Main loop ───────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam. Check that your camera is connected.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n🎥 Webcam started.  Press Q to quit.\n")

    SMOOTH_N    = 8
    prob_buffer = []

    with pose_module.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Failed to grab frame.")
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    pose_module.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 200), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(0, 180, 255), thickness=2),
                )

                try:
                    features    = extract_features(results.pose_landmarks)
                    features_sc = scaler.transform([features])
                    probs       = model.predict(features_sc, verbose=0)[0]

                    prob_buffer.append(probs)
                    if len(prob_buffer) > SMOOTH_N:
                        prob_buffer.pop(0)
                    smoothed = np.mean(prob_buffer, axis=0)

                    top_idx  = int(np.argmax(smoothed))
                    top_conf = float(smoothed[top_idx])
                    top_name = CLASS_NAMES[top_idx]

                    draw_top_prediction(frame, top_name, top_conf, w)
                    draw_prediction_bar(frame, smoothed, h, w)
                    draw_status(frame, "Pose detected  |  Q = quit", h)

                except Exception as e:
                    draw_status(frame, f"Prediction error: {e}", h)

            else:
                prob_buffer.clear()
                cv2.rectangle(frame, (0, 0), (w, 60), (20, 20, 20), -1)
                cv2.putText(frame, "No pose detected — stand back or improve lighting",
                            (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (100, 100, 255), 2, cv2.LINE_AA)
                draw_status(frame, "Waiting for pose...  |  Q = quit", h)

            cv2.imshow("Yoga Pose Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("👋 Exiting.")
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()