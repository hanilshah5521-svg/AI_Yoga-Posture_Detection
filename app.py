import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
import tensorflow as tf
import threading
import time
from flask import Flask, render_template, Response, request, jsonify
from tensorflow.keras import layers

app = Flask(__name__)

# --- Configuration & Model Loading ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "yoga_pose_model.keras")
SCALER_PATH = os.path.join(SCRIPT_DIR, "scaler.pkl")
LE_PATH = os.path.join(SCRIPT_DIR, "label_encoder.pkl")

scaler = pickle.load(open(SCALER_PATH, "rb"))
le = pickle.load(open(LE_PATH, "rb"))
NUM_CLASSES = len(le.classes_)
INPUT_DIM = 105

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
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_model(INPUT_DIM, NUM_CLASSES)
model.load_weights(MODEL_PATH)

def short_name(name):
    return name.replace("_", " ").split(" or ")[0].strip()

CLASS_NAMES = [short_name(c) for c in le.classes_]

# --- MediaPipe Setup (Optimized) ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
# model_complexity=0 is fastest for real-time web
pose_detector = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0, 
    min_detection_confidence=0.5, 
    min_tracking_confidence=0.5
)

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    angle = np.abs(np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])) * 180.0 / np.pi
    return 360 - angle if angle > 180 else angle

def extract_features(landmarks):
    lm = landmarks.landmark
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

# --- Threaded Camera Class to Reduce Lag ---
class VideoCamera(object):
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        # Reduce resolution for faster processing
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        (self.grabbed, self.frame) = self.video.read()
        self.latest_data = {"pose": "None", "accuracy": 0}
        self.latest_landmarks = None # Persistent landmarks for smooth drawing
        self.prob_buffer = []
        self.stopped = False
        self.last_access_time = time.time()

    def __del__(self):
        if self.video.isOpened():
            self.video.release()

    def start(self):
        self.stopped = False
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def stop(self):
        self.stopped = True
        if self.video.isOpened():
            self.video.release()

    def update(self):
        frame_count = 0
        while not self.stopped:
            (self.grabbed, frame) = self.video.read()
            if not self.grabbed:
                continue
            
            frame = cv2.flip(frame, 1)
            frame_count += 1

            # Process AI every 2nd frame to reduce CPU load
            if frame_count % 2 == 0:
                # Resize for faster AI processing
                small_frame = cv2.resize(frame, (320, 240))
                rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                results = pose_detector.process(rgb)

                accuracy = 0
                pose_name = "None"

                if results.pose_landmarks:
                    self.latest_landmarks = results.pose_landmarks # Store for persistent drawing
                    try:
                        features = extract_features(results.pose_landmarks)
                        features_sc = scaler.transform([features])
                        # Faster inference using __call__ instead of predict
                        probs = model(features_sc, training=False).numpy()[0]
                        
                        self.prob_buffer.append(probs)
                        if len(self.prob_buffer) > 3: # Shorter buffer for responsiveness
                            self.prob_buffer.pop(0)
                        smoothed = np.mean(self.prob_buffer, axis=0)

                        top_idx = int(np.argmax(smoothed))
                        accuracy = float(smoothed[top_idx])
                        pose_name = CLASS_NAMES[top_idx]
                    except Exception as e:
                        pass
                else:
                    self.latest_landmarks = None # Clear if no landmarks detected

                self.latest_data["pose"] = pose_name
                self.latest_data["accuracy"] = int(accuracy * 100)

            # Draw landmarks on EVERY frame if they exist
            if self.latest_landmarks:
                mp_drawing.draw_landmarks(
                    frame, self.latest_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(167, 201, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1)
                )

            # Overlay (optimized drawing)
            pose_name = self.latest_data["pose"]
            cv2.rectangle(frame, (15, 15), (320, 85), (30, 28, 2), -1)
            cv2.putText(frame, f"{pose_name}", (25, 45), cv2.FONT_HERSHEY_DUPLEX, 0.8, (167, 201, 0), 1)
            cv2.putText(frame, "AI ANALYZING...", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            self.frame = frame

    def get_frame(self):
        self.last_access_time = time.time()
        ret, jpeg = cv2.imencode('.jpg', self.frame)
        return jpeg.tobytes()

camera = None

def get_camera():
    global camera
    if camera is None or camera.stopped:
        camera = VideoCamera().start()
    return camera

# --- Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/practice')
def practice():
    target_pose = request.args.get('pose', None)
    return render_template('practice.html', target_pose=target_pose)

@app.route('/video_feed')
def video_feed():
    def gen():
        cam = get_camera()
        while not cam.stopped:
            # Auto-stop if no one has requested a frame for 5 seconds
            if time.time() - cam.last_access_time > 5:
                cam.stop()
                break
            frame = cam.get_frame()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03) # Limit to ~30fps
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_data')
def get_data():
    if camera:
        return jsonify(camera.latest_data)
    return jsonify({"pose": "None", "accuracy": 0})

@app.route('/stop_camera')
def stop_camera_route():
    global camera
    if camera:
        camera.stop()
    return jsonify({"status": "camera stopped"})

@app.route('/suggest', methods=['POST'])
def suggest():
    data = request.json
    pain_type = data.get('pain', '').lower()
    
    suggestions = {
        "back": {
            "pose": "Warrior II", 
            "desc": "Focuses on spinal extension and core stability. It opens the chest and shoulders while strengthening the back muscles."
        },
        "knee": {
            "pose": "Tree Pose", 
            "desc": "Enhances proprioception and strengthens the stabilizing muscles around the patella for improved joint health."
        },
        "neck": {
            "pose": "Extended Revolved Triangle Pose", 
            "desc": "A therapeutic twist that releases tension in the cervical spine and improves overall shoulder mobility."
        },
        "stress": {
            "pose": "Boat Pose", 
            "desc": "Encourages deep focus and abdominal engagement, helping to ground the mind and reduce cortisol levels."
        },
        "hip": {
            "pose": "Half Moon Pose", 
            "desc": "A dynamic balance pose that emphasizes hip abduction and pelvic stability, perfect for counteracting long periods of sitting."
        },
        "general": {
            "pose": "Tree Pose", 
            "desc": "The foundational pose for balance and mental clarity. Perfect for establishing a daily mindfulness routine."
        }
    }
    
    result = suggestions.get(pain_type, suggestions["general"])
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=False, threaded=True, port=5000)
