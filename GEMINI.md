# Project: Yoga Posture Detection & Correction

## Purpose
This project provides a real-time AI-driven yoga assistant that bridges the gap between ancient wisdom and modern technology. It uses computer vision to track body alignment, providing instant feedback on posture accuracy to help practitioners avoid injury and improve their form without needing a physical instructor present.

## Current Status
- ✅ Real-time skeletal tracking and pose classification (Boat, Warrior II, Tree, Half Moon, Triangle).
- ✅ Web interface with "Glassmorphism" UI and focus-mode practice rooms.
- ✅ Manual Camera Control (Start/Stop toggle) for hardware privacy and performance.
- 🔧 Voice assistance and audio guidance implementation.
- ❌ Inconsistent results if the user is not fully visible within the frame.

## Tech Stack
- **Flask:** Web framework hosting the application and handling video streaming routes.
- **MediaPipe:** Provides the `Pose` solution for 33-point skeletal landmark detection.
- **TensorFlow/Keras:** Executes the deep learning model for classifying postures.
- **OpenCV:** Handles camera access, frame preprocessing, and visual overlays.
- **Scikit-learn:** Used via `StandardScaler` to normalize features before inference.
- **NumPy:** Manages feature vector concatenation and geometric angle calculations.

## Project Structure
- `app.py`: Main Flask entry point; manages threaded camera handling and web API.
- `live_yoga_corrector_v3.py`: Standalone CLI script for local desktop posture detection.
- `yoga_pose_model.keras`: The active, trained neural network model.
- `scaler.pkl`: Serialized StandardScaler used to normalize the 105-dimension feature vector.
- `label_encoder.pkl`: Maps model output indices back to human-readable pose names.
- `templates/`: HTML files for the Home (`index.html`) and Practice Room (`practice.html`).
- `static/css/style.css`: Custom CSS for the modern, dark-themed UI.
- `Yoga_pose_training_final.ipynb`: The primary notebook used for training the current `.keras` model.
- `Attempts+Doc/`: Legacy documentation and deprecated `.h5` models (do not use).

## Core Pipeline
1. **Frame Capture:** `VideoCamera` class captures 640x480 frames via OpenCV.
2. **Landmark Extraction:** MediaPipe processes the frame to identify 33 landmarks (x, y, z).
3. **Feature Engineering:** `extract_features()` flattens coordinates and appends 6 calculated angles (Elbows, Knees, Hips).
4. **Normalization:** The resulting 105-dimension vector is passed through `scaler.pkl`.
5. **Inference:** The `.keras` model predicts the pose; `label_encoder.pkl` decodes the result.
6. **Output:** The UI displays the pose name and an accuracy percentage (0-100%).

## Critical Conventions — DO NOT CHANGE WITHOUT ASKING
- **MediaPipe model_complexity is set to 0** — intentional for high-performance web streaming.
- **Feature vector is exactly 105 dimensions** (33 landmarks × 3 + 6 angles). Changing this breaks the trained model and scaler.
- **Angles are calculated as:** Left/Right Elbows (Shoulder-Elbow-Wrist), Left/Right Knees (Hip-Knee-Ankle), Left/Right Hips (Shoulder-Hip-Knee). Do NOT modify the triplets without retraining the model.
- **Frames are processed every 2nd frame in `app.py`** — intentional CPU optimization for web environments.
- **scaler.pkl and label_encoder.pkl** must always match the trained model. If the model is retrained, these must be regenerated together.
- **Active model format is .keras** (root directory). Legacy `.h5` files in `Attempts+Doc/` are deprecated — do not reference them.

## What NOT To Do
- Do NOT suggest switching MediaPipe `model_complexity` to 1 or 2 in `app.py`.
- Do NOT modify `extract_features()` without updating training data and retraining.
- Do NOT add new landmarks or angles without updating the full pipeline.
- Do NOT reference or restore any files from `Attempts+Doc/` unless I ask.
- Do NOT change the Flask threading model for camera handling without asking.

## Active Development Context
The most recent update implemented a **Manual Camera Toggle** on the practice page. This prevents the camera from starting automatically on page load, requiring the user to click "Start Practice". This was done to ensure the camera is ONLY accessed when actively practicing. Next steps likely include refining the AI Guru suggestions and adding voice feedback.

## How to Run
- **Web App:** `python app.py` (Navigate to http://127.0.0.1:5000)
- **Desktop CLI:** `python live_yoga_corrector_v3.py`
