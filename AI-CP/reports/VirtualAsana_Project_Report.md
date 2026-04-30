# VirtualAsana: AI-Driven Yoga Posture Detection and Correction System

## Project Report

**Project type:** AI course project  
**Application domain:** Computer vision, human pose analysis, real-time posture classification  
**Backend framework:** Flask  
**AI stack:** MediaPipe Pose, TensorFlow/Keras, scikit-learn, NumPy, OpenCV  
**Frontend stack:** HTML, CSS, Vanilla JavaScript, Jinja2 templates  
**Primary model artifacts:** `model.h5`, `scaler.pkl`, `label_encoder.pkl`  

---

## 1. Executive Summary

VirtualAsana is a real-time AI yoga assistant that uses a webcam to detect a user's body posture, classify the current yoga pose, and provide confidence-based alignment feedback. The system combines computer vision, pose landmark estimation, geometric feature engineering, machine learning preprocessing, deep neural network inference, temporal smoothing, and a browser-based user interface.

The project is designed around a live feedback loop:

1. The webcam captures frames through OpenCV.
2. MediaPipe Pose estimates 33 body landmarks from each frame.
3. The backend converts landmarks into a trained 105-dimensional feature vector.
4. A fitted `StandardScaler` normalizes the feature vector.
5. A TensorFlow/Keras neural network predicts one of 17 yoga pose classes.
6. A probability buffer smooths predictions to reduce jitter.
7. Flask streams annotated video to the browser and exposes JSON telemetry for the frontend.
8. The frontend displays pose name, confidence, and alignment status in real time.

The system supports both a web application and a standalone desktop CLI camera application.

---

## 2. Problem Statement

Yoga practitioners often perform poses alone without immediate form correction. Poor alignment can reduce the effectiveness of the practice and may increase injury risk. The goal of this project is to create an AI-driven virtual assistant that can:

- observe a user's posture through a webcam,
- classify the current yoga posture,
- display prediction confidence,
- provide alignment-style feedback,
- and run in real time with a simple user interface.

This project does not replace a medical professional or certified yoga instructor. It demonstrates an AI pipeline for body-pose classification and real-time feedback.

---

## 3. System Objectives

The project implements the following objectives:

- Real-time webcam capture.
- Human pose landmark extraction using MediaPipe Pose.
- Feature engineering from skeletal landmarks.
- Model-compatible preprocessing using the trained scaler.
- Neural-network-based yoga pose classification.
- Smoothing of model predictions to reduce unstable UI output.
- MJPEG video streaming from Flask to the browser.
- JSON telemetry polling for pose and confidence.
- Frontend visualization of detected pose, confidence, and alignment status.
- Deterministic pose recommendation based on user-selected body concern.
- Standalone desktop version for direct OpenCV use.

---

## 4. High-Level System Architecture

The system follows a client-server architecture with an AI inference pipeline inside the backend.

```mermaid
flowchart LR
    User["User in front of webcam"] --> Camera["OpenCV webcam capture"]
    Camera --> Frame["Video frame"]
    Frame --> MP["MediaPipe Pose landmark detector"]
    MP --> Landmarks["33 pose landmarks"]
    Landmarks --> Features["105D feature vector"]
    Features --> Scaler["StandardScaler scaler.pkl"]
    Scaler --> Model["Keras model.h5"]
    Model --> Softmax["Pose probabilities"]
    Softmax --> Smooth["Moving average smoothing"]
    Smooth --> Telemetry["Pose, confidence, feedback"]
    Frame --> Overlay["Annotated video overlay"]
    Overlay --> MJPEG["Flask /video_feed"]
    Telemetry --> JSON["Flask /get_data"]
    MJPEG --> Browser["Practice page video stream"]
    JSON --> Browser
```

### Main Layers

| Layer | Responsibility | Files |
|---|---|---|
| Frontend UI | Dashboard, practice page, live confidence display | `templates/index.html`, `templates/practice.html` |
| Flask backend | Routes, streaming, telemetry, recommendations | `app.py` |
| Camera worker | Threaded webcam capture and frame processing | `app.py` |
| AI inference | Feature extraction, scaling, prediction, smoothing | `yoga_inference.py` |
| Desktop version | Direct OpenCV window for local inference | `live_yoga_corrector_v3.py` |
| Trained artifacts | Model, scaler, class names | `model.h5`, `scaler.pkl`, `label_encoder.pkl` |

---

## 5. Project File Structure

```text
E:\AI-CP
|-- app.py
|-- yoga_inference.py
|-- live_yoga_corrector_v3.py
|-- model.h5
|-- scaler.pkl
|-- label_encoder.pkl
|-- requirements.txt
|-- README.md
|-- Final Model File.ipynb
|-- templates
|   |-- index.html
|   |-- practice.html
|-- reports
|   |-- VirtualAsana_Project_Report.md
|   |-- VirtualAsana_Project_Report.pdf
```

---

## 6. Technology Stack

### Backend

| Technology | Purpose | Implementation Reference |
|---|---|---|
| Python | Core backend and AI runtime | `app.py`, `yoga_inference.py`, `live_yoga_corrector_v3.py` |
| Flask | Web server, routing, JSON API, MJPEG streaming | `app.py` lines 9, 227-286 |
| OpenCV | Webcam access, image conversion, drawing overlays, JPEG encoding | `app.py` lines 8, 116-128, 149-152, 190-194 |
| Threading | Non-blocking camera loop | `app.py` lines 3, 48-82 |
| MediaPipe | Human pose landmark estimation | `app.py` lines 66-70, 130-136, 152-160 |

### AI and Machine Learning

| Technology | Purpose | Implementation Reference |
|---|---|---|
| MediaPipe Pose | 33-point pose landmark detection | `app.py` lines 130-160 |
| NumPy | Feature vector construction and probability operations | `yoga_inference.py` lines 12, 50-91, 140-150 |
| scikit-learn StandardScaler | Reuses trained scaler from `scaler.pkl` | `yoga_inference.py` lines 117-125, 140-142 |
| TensorFlow/Keras | Loads and runs neural network model | `yoga_inference.py` lines 209-227 |
| LabelEncoder artifact | Converts model output index into class names | `yoga_inference.py` lines 120-130, 151-158 |

### Frontend

| Technology | Purpose | Implementation Reference |
|---|---|---|
| HTML5/CSS3 | Dashboard and practice page structure/style | `templates/index.html`, `templates/practice.html` |
| Vanilla JavaScript | Start/stop camera, polling, UI updates | `templates/practice.html` lines 700-805 |
| Jinja2 | Backend-provided target pose and URL generation | `templates/practice.html` lines 603-608, 719 |

### Dependency Pins

The working dependency set is pinned in `requirements.txt`:

- Flask: `requirements.txt` line 1
- OpenCV: `requirements.txt` line 2
- MediaPipe: `requirements.txt` line 3
- TensorFlow: `requirements.txt` line 4
- Keras: `requirements.txt` line 5
- Protobuf: `requirements.txt` line 6
- ml-dtypes: `requirements.txt` line 7
- scikit-learn: `requirements.txt` line 8
- NumPy: `requirements.txt` line 9

---

## 7. Runtime Data Flow

### Stage 1: Browser Starts Practice

The practice page provides a button to start the live session. The frontend function `startCamera()` begins the stream and starts polling telemetry.

Implementation:

- Start button: `templates/practice.html` line 579
- `startCamera()` definition: `templates/practice.html` lines 700-727
- MJPEG source assignment: `templates/practice.html` line 719
- Telemetry polling interval: `templates/practice.html` line 726

### Stage 2: Flask Starts Camera Thread

The `/video_feed` route starts the camera worker and returns a streaming response.

Implementation:

- `/video_feed` route: `app.py` lines 238-242
- Camera start: `app.py` lines 72-82
- Background thread creation: `app.py` lines 81-82

### Stage 3: OpenCV Captures Frames

The backend opens the camera, configures resolution/FPS, and reads frames inside the worker loop.

Implementation:

- Camera object: `app.py` lines 51-52
- Open camera using DirectShow fallback: `app.py` lines 116-119
- Camera settings: `app.py` lines 126-128
- Frame read loop: `app.py` lines 137-147

### Stage 4: MediaPipe Detects Pose Landmarks

Each frame is converted to RGB and sent to MediaPipe Pose. MediaPipe outputs 33 skeletal landmarks.

Implementation:

- MediaPipe setup: `app.py` lines 66-70
- Pose model initialization: `app.py` lines 130-136
- BGR to RGB conversion: `app.py` lines 149-152
- Pose processing: `app.py` line 152
- Landmark check: `app.py` line 155
- Landmark drawing: `app.py` lines 156-160

### Stage 5: Feature Engineering

Landmarks are converted into a 105-dimensional model input. This contains:

- 33 landmarks multiplied by 3 coordinate values = 99 spatial features.
- 6 geometric joint-angle features.
- Total = 105 features.

Implementation:

- Landmark count and feature dimension constants: `yoga_inference.py` lines 15-16
- Landmark index definitions: `yoga_inference.py` lines 18-30
- Angle triplets: `yoga_inference.py` lines 32-39
- Landmark coordinate extraction: `yoga_inference.py` lines 50-54
- Feature extraction function: `yoga_inference.py` lines 69-91

Important note: The final inference code matches the actual Colab-trained artifact contract. The notebook trained with hip-centered `x/y`, raw MediaPipe `z`, and 2D joint angles. The backend therefore mirrors that behavior for compatibility with `scaler.pkl` and `model.h5`.

Implementation:

- Training-contract note: `yoga_inference.py` lines 69-75
- Hip-centered `x/y`: `yoga_inference.py` lines 77-81
- Raw `z` retained because only `x/y` are shifted: `yoga_inference.py` lines 80-81
- 2D angle computation: `yoga_inference.py` lines 83-85
- 105-dimensional vector check: `yoga_inference.py` lines 88-91

### Stage 6: Scaling and Neural Network Inference

The raw feature vector is transformed by the saved StandardScaler and sent to the Keras model.

Implementation:

- Load model, scaler, label encoder: `yoga_inference.py` lines 112-130
- Reshape feature vector: `yoga_inference.py` line 140
- StandardScaler transform: `yoga_inference.py` line 141
- Keras model prediction: `yoga_inference.py` line 142

### Stage 7: Prediction Smoothing

Single-frame predictions can be noisy. The backend stores recent softmax probability vectors and averages them.

Implementation:

- Probability buffer declaration: `yoga_inference.py` line 109
- Append current probability vector: `yoga_inference.py` line 149
- Moving average smoothing: `yoga_inference.py` line 150
- Select highest-probability class: `yoga_inference.py` lines 151-152

### Stage 8: Feedback Generation

The predicted pose and confidence are converted into status labels such as `Correct`, `Adjust`, `Searching`, and `Waiting`.

Implementation:

- Target pose confidence lookup: `yoga_inference.py` lines 161-170
- Alignment feedback function: `yoga_inference.py` lines 230-244
- Backend telemetry update: `app.py` lines 163-175

### Stage 9: Streaming and Telemetry

The backend returns two live outputs:

- MJPEG frames through `/video_feed`.
- JSON pose telemetry through `/get_data`.

Implementation:

- JPEG encoding: `app.py` lines 190-194
- MJPEG generator: `app.py` lines 245-252
- `/get_data` JSON route: `app.py` lines 255-257
- Frontend telemetry polling: `templates/practice.html` lines 797-805

---

## 8. AI Concepts Implemented

This section maps the AI concepts in the project to the exact files and code lines where they are implemented.

### 8.1 Computer Vision

Computer vision is used to capture and process video frames from the webcam. OpenCV provides the frame capture and image manipulation layer.

Implementation:

- OpenCV import: `app.py` line 8
- Webcam initialization: `app.py` lines 116-119
- Frame capture: `app.py` line 143
- Frame mirroring: `app.py` line 149
- Color conversion for MediaPipe: `app.py` line 150
- Overlay rendering: `app.py` lines 200-204
- JPEG encoding for streaming: `app.py` lines 190-194

Desktop version:

- OpenCV import: `live_yoga_corrector_v3.py` line 6
- Desktop camera open: `live_yoga_corrector_v3.py` lines 37-45
- Desktop frame capture: `live_yoga_corrector_v3.py` lines 70-80
- Desktop window display: `live_yoga_corrector_v3.py` lines 104-107

### 8.2 Human Pose Estimation

Human pose estimation detects body landmarks from image frames. The system uses MediaPipe Pose, which estimates 33 landmark points on the human body.

Implementation:

- MediaPipe import/setup in Flask camera class: `app.py` lines 66-70
- MediaPipe Pose initialization: `app.py` lines 130-136
- Frame inference with `pose.process`: `app.py` line 152
- Pose landmark availability check: `app.py` line 155
- Drawing pose landmarks and skeletal connections: `app.py` lines 156-160

Desktop version:

- MediaPipe import: `live_yoga_corrector_v3.py` line 7
- Pose setup: `live_yoga_corrector_v3.py` lines 47-49
- Pose model initialization: `live_yoga_corrector_v3.py` lines 63-69
- Pose processing: `live_yoga_corrector_v3.py` line 79
- Landmark drawing: `live_yoga_corrector_v3.py` lines 82-88

### 8.3 Landmark-Based Feature Engineering

Instead of sending raw images directly into the classifier, the system converts pose landmarks into numerical features. This reduces input complexity and focuses the classifier on body geometry.

Implementation:

- Feature dimension constant: `yoga_inference.py` line 15
- Landmark count constant: `yoga_inference.py` line 16
- Landmark coordinate extraction: `yoga_inference.py` lines 50-54
- Feature vector function: `yoga_inference.py` lines 69-91
- Flattened landmark coordinates: `yoga_inference.py` line 88

### 8.4 Spatial Normalization

Spatial normalization helps the model become less sensitive to the user's position in the frame. The inference code mirrors the actual training notebook: `x` and `y` coordinates are translated relative to the hip midpoint.

Implementation:

- Left and right hip indices: `yoga_inference.py` lines 25-26
- Hip-center calculation: `yoga_inference.py` line 78
- Coordinate normalization: `yoga_inference.py` lines 80-81

Important technical note: Although the original project brief described hip-centering all `x/y/z`, the Colab model artifacts were trained with hip-centered `x/y` and raw `z`. The backend follows the trained artifact contract to avoid prediction collapse.

### 8.5 Geometric Angle Features

The system calculates six joint angles to encode body geometry:

- left elbow,
- right elbow,
- left knee,
- right knee,
- left hip,
- right hip.

Implementation:

- Joint landmark constants: `yoga_inference.py` lines 19-30
- Angle triplet definitions: `yoga_inference.py` lines 32-39
- Dot-product angle calculation: `yoga_inference.py` lines 57-66
- Angle normalization by dividing by 180: `yoga_inference.py` lines 83-85

### 8.6 Feature Scaling

Feature scaling is a standard ML preprocessing step. The saved `StandardScaler` applies the same statistical transformation used during training.

Implementation:

- Scaler file path setup: `app.py` lines 17-20
- Scaler loading from `scaler.pkl`: `yoga_inference.py` lines 117-119
- Scaler feature dimension validation: `yoga_inference.py` lines 123-125
- Runtime feature scaling: `yoga_inference.py` line 141

### 8.7 Deep Neural Network Classification

The trained Keras model classifies the processed feature vector into one of 17 yoga classes. The model was trained separately in the Colab notebook and saved as `model.h5`.

Implementation:

- Model path setup: `app.py` lines 17-20
- Keras model loading: `yoga_inference.py` lines 209-227
- Prediction call: `yoga_inference.py` line 142
- Class count validation: `yoga_inference.py` lines 144-147

The output is a probability vector over all trained pose classes.

### 8.8 Softmax Probability Interpretation

The Keras model returns class probabilities. The backend selects the class with the highest smoothed probability.

Implementation:

- Prediction probabilities: `yoga_inference.py` line 142
- `argmax` class selection: `yoga_inference.py` line 151
- Label lookup: `yoga_inference.py` line 152
- Return pose and confidence: `yoga_inference.py` lines 154-158

### 8.9 Label Encoding and Decoding

During training, pose names were encoded as numeric labels. During inference, the backend decodes model output indices back into readable pose names using `label_encoder.pkl`.

Implementation:

- Label encoder loading: `yoga_inference.py` lines 120-121
- Classes extraction: `yoga_inference.py` lines 127-130
- Class lookup after prediction: `yoga_inference.py` lines 151-158

### 8.10 Temporal Smoothing

Real-time model predictions can fluctuate between neighboring classes. The system uses a moving average over recent softmax outputs to reduce UI jitter.

Implementation:

- Deque import: `yoga_inference.py` line 8
- Buffer size argument: `yoga_inference.py` line 100
- Buffer creation: `yoga_inference.py` line 109
- Append probabilities: `yoga_inference.py` line 149
- Mean probability vector: `yoga_inference.py` line 150

### 8.11 Rule-Based Feedback

The system converts confidence scores into user-facing alignment states. This is an AI-adjacent decision layer on top of the probabilistic classifier.

Implementation:

- Target pose matching: `yoga_inference.py` lines 161-170
- Feedback thresholds: `yoga_inference.py` lines 230-244
- Backend JSON fields for feedback: `app.py` lines 166-175
- Frontend confidence status thresholds: `templates/practice.html` lines 765-793

### 8.12 Recommendation Logic

The dashboard includes a deterministic recommendation system based on user-selected concerns such as back pain, neck tension, knee pain, stress, and hip mobility.

Implementation:

- Recommendation dictionary: `app.py` lines 24-45
- `/suggest` route: `app.py` lines 266-277
- Frontend recommendation request: `templates/index.html` lines 1105-1121

This part is rule-based rather than a trained ML model. It still supports the user workflow by connecting wellness goals to practice poses.

---

## 9. Model Classes

The downloaded model artifacts contain 17 trained pose classes:

1. Boat Pose
2. Bridge Pose
3. Camel Pose
4. Cat Pose
5. Chair Pose
6. Child Pose
7. Cobra
8. Downward Dog
9. Goddess Pose
10. Half Moon
11. Plank Pose
12. Seated Forward Bend
13. Tree Pose
14. Triangle Pose
15. Warrior I
16. Warrior II
17. Warrior III

The Colab notebook attempted to include Mountain Pose, but the dataset extraction produced zero Mountain Pose features. Therefore the saved model is a 17-class classifier.

---

## 10. Backend API Design

| Route | Method | Purpose | Implementation |
|---|---|---|---|
| `/` | GET | Render dashboard | `app.py` lines 227-229 |
| `/practice` | GET | Render practice page with optional target pose | `app.py` lines 232-235 |
| `/video_feed` | GET | Start camera and stream MJPEG frames | `app.py` lines 238-242 |
| `/get_data` | GET | Return current pose telemetry as JSON | `app.py` lines 255-257 |
| `/stop_camera` | GET/POST | Stop camera and release device | `app.py` lines 260-263 |
| `/suggest` | POST | Return pose suggestion for selected concern | `app.py` lines 266-277 |
| `/health` | GET | Return simple backend health state | `app.py` lines 280-282 |

---

## 11. Frontend Features

### Dashboard

The dashboard introduces the system, explains the AI pipeline, displays a searchable pose gallery, and provides a recommendation UI.

Implementation:

- Pose gallery section: `templates/index.html` lines 826-842
- Pipeline explanation data: `templates/index.html` lines 930-954
- Pose list data: `templates/index.html` lines 989-1007
- Pose rendering/filtering: `templates/index.html` lines 1066-1086
- Recommendation call: `templates/index.html` lines 1105-1121

### Practice Page

The practice page displays the live camera stream and confidence UI.

Implementation:

- Start button: `templates/practice.html` line 579
- Video feed element: `templates/practice.html` line 591
- HUD elements: `templates/practice.html` lines 593-595
- Target pose display: `templates/practice.html` lines 603-608
- Confidence panel: `templates/practice.html` lines 623-631
- Start camera function: `templates/practice.html` lines 700-727
- Stop camera function: `templates/practice.html` lines 730-762
- Confidence status logic: `templates/practice.html` lines 765-793
- Telemetry polling: `templates/practice.html` lines 797-805

---

## 12. Standalone Desktop CLI

The project includes a desktop version that does not require the browser. It opens an OpenCV window, runs MediaPipe and the classifier, and displays pose status directly on the video frame.

Implementation:

- CLI arguments: `live_yoga_corrector_v3.py` lines 12-19
- Model/scaler/label loading through shared classifier: `live_yoga_corrector_v3.py` lines 31-35
- Webcam setup: `live_yoga_corrector_v3.py` lines 37-45
- MediaPipe setup: `live_yoga_corrector_v3.py` lines 47-49
- Pose detection loop: `live_yoga_corrector_v3.py` lines 63-93
- Overlay panel: `live_yoga_corrector_v3.py` lines 22-28, 104
- Exit behavior: `live_yoga_corrector_v3.py` lines 105-111

This is useful for testing model behavior outside the Flask/browser stack.

---

## 13. Error Handling and Compatibility Fixes

During integration, two important compatibility issues were addressed.

### 13.1 Training and Inference Feature Contract

The original technical brief described centering all `x/y/z`, but the Colab notebook trained the artifacts with only `x/y` centered and raw `z`. The inference code follows the trained artifact contract.

Implementation:

- Contract explanation: `yoga_inference.py` lines 69-75
- `x/y` centering only: `yoga_inference.py` lines 77-81
- 2D angle features: `yoga_inference.py` lines 83-85

### 13.2 Keras H5 Compatibility

The saved `model.h5` contains config fields from a newer Keras format. The backend sanitizes a temporary copy of the H5 config so the current runtime can load it without modifying the original artifact.

Implementation:

- Config sanitization: `yoga_inference.py` lines 173-185
- Temporary sanitized H5 writer: `yoga_inference.py` lines 188-206
- Compatibility loader: `yoga_inference.py` lines 209-227

### 13.3 Webcam Ownership on Windows

Flask's debug reloader can spawn multiple processes, which may cause webcam ownership conflicts. The backend disables the reloader.

Implementation:

- Single-process Flask startup: `app.py` line 286

---

## 14. Performance and Real-Time Design

The system supports real-time use through:

- a dedicated background camera thread,
- MJPEG streaming,
- lightweight landmark-based feature input instead of full image classification,
- temporal smoothing over model probabilities,
- and frontend polling every 450 ms.

Implementation:

- Background camera thread: `app.py` lines 81-82
- Camera loop: `app.py` lines 137-194
- MJPEG stream: `app.py` lines 245-252
- Prediction smoothing: `yoga_inference.py` lines 149-150
- Frontend polling interval: `templates/practice.html` line 726

---

## 15. Testing and Verification

The following checks were performed during development:

- Python syntax compilation for `app.py`, `yoga_inference.py`, and `live_yoga_corrector_v3.py`.
- Dependency compatibility verification for OpenCV, MediaPipe Pose, TensorFlow, and scikit-learn.
- Model artifact loading verification for 17 classes.
- `/health` endpoint check.
- `/video_feed` MJPEG byte check, confirming HTTP 200 and JPEG frame bytes.

The verified stream response began with:

```text
--frame
Content-Type: image/jpeg

JFIF...
```

This confirms that the backend is now producing MJPEG frames for the browser.

---

## 16. Limitations

The current system has some limitations:

- It depends on webcam framing and lighting.
- MediaPipe may fail if the full body is not visible.
- The classifier was trained on extracted landmark data, so live webcam domain shift may affect predictions.
- The recommendation module is rule-based, not a trained recommendation model.
- The confidence thresholds are heuristic and not medical advice.
- The model has 17 classes because Mountain Pose had zero extracted training samples.

---

## 17. Future Improvements

Possible improvements include:

- Add a calibration step before inference.
- Add per-pose correction rules based on joint angles.
- Display which body joint needs adjustment.
- Add audio feedback.
- Train or fine-tune on live webcam-style data.
- Add class-balanced training or weighted loss.
- Store session metrics such as hold time, average confidence, and pose transitions.
- Export practice reports for users.

---

## 18. Conclusion

VirtualAsana demonstrates a complete applied AI pipeline for real-time yoga posture detection. It combines computer vision, pose estimation, engineered geometric features, scaling, neural network inference, temporal smoothing, and web-based feedback. The project is especially suitable for an AI course because it shows how multiple AI and software engineering concepts work together in an end-to-end deployable system.

The core AI contribution is not only the neural network classifier, but the full pipeline:

- landmark extraction,
- body-centered feature engineering,
- geometric angle representation,
- trained scaling,
- softmax classification,
- probability smoothing,
- and real-time feedback integration.

This makes the system a practical example of turning a trained model into an interactive AI application.
