# VirtualAsana: Easy-to-Understand Project Report

## AI-Driven Yoga Posture Detection and Correction System

This report explains the full working of the VirtualAsana project in a simple way. It is written for a non-technical reader, while still mentioning the important technologies, libraries, and AI ideas used in the system.

The system can be understood in five main parts:

1. Camera and live video capture
2. Body landmark detection
3. Pose understanding and AI prediction
4. Real-time feedback and correction display
5. User interface, recommendations, and complete system flow

---

## Part 1: Camera and Live Video Capture

### Important Feature: Starting a Live Yoga Practice Session

The first major feature of the project is the ability to start a live practice session using the user's webcam. When the user clicks the **Start Practice** button, the system activates the camera and begins reading video frames in real time.

This is the foundation of the whole project. The AI cannot detect posture unless it can first see the person clearly through the webcam.

### What Happens in This Part

When the user opens the practice page and starts the camera:

1. The browser asks the backend to begin the live video feed.
2. The backend opens the webcam.
3. The camera starts sending video frames.
4. These frames are processed one by one.
5. The processed video is sent back to the browser as a live stream.

The camera light turning on means the webcam has been accessed successfully. After that, the system must also process the frames and send them back to the webpage.

### Architecture Used in This Part

This part uses a simple client-server architecture.

The **frontend** is the webpage that the user sees. It contains the practice screen, the start button, the video area, and the confidence display.

The **backend** is the Python Flask application. It receives the browser request, opens the camera, processes frames, and sends the video stream back.

The flow is:

```text
User clicks Start Practice
        ↓
Browser requests live stream
        ↓
Flask backend starts camera
        ↓
OpenCV reads webcam frames
        ↓
Frames are processed and streamed back
        ↓
Browser displays live video
```

### Tools and Libraries Used

| Tool / Library | Simple Explanation |
|---|---|
| Flask | Runs the backend server and connects the webpage to the Python logic. |
| OpenCV | Opens the webcam, reads video frames, flips frames like a mirror, and prepares frames for processing. |
| HTML, CSS, JavaScript | Builds the webpage, buttons, video area, and live confidence display. |
| MJPEG Streaming | Sends a continuous stream of image frames from Flask to the browser, making it look like live video. |
| Python Threading | Lets the camera processing run separately so the website does not freeze while video is being processed. |

### Why This Part Is Important

Real-time posture detection needs a continuous video stream. If the system only captured one image, it would not be able to guide the user during a live yoga session. This part makes the application interactive and live.

---

## Part 2: Body Landmark Detection

### Important Feature: Detecting the Human Body Skeleton

The second major feature is body landmark detection. Instead of trying to understand the full camera image directly, the system first finds important body points such as shoulders, elbows, wrists, hips, knees, and ankles.

This makes the project much more efficient. The AI does not need to analyze the whole background, room, clothes, or lighting. It focuses mainly on the person's body structure.

### What Happens in This Part

After the camera captures a frame:

1. The frame is converted into a format suitable for pose detection.
2. MediaPipe Pose analyzes the frame.
3. MediaPipe finds body landmarks.
4. The system receives a digital skeleton of the user's body.
5. The skeleton is drawn on the video so the user can see that tracking is working.

MediaPipe Pose detects **33 body landmarks**. These landmarks represent important points on the body.

Examples include:

- nose,
- shoulders,
- elbows,
- wrists,
- hips,
- knees,
- ankles,
- heels,
- and feet.

### Architecture Used in This Part

This part belongs to the AI vision layer of the system.

The webcam gives normal video frames. MediaPipe converts those frames into body landmark data. This landmark data is then passed to the next AI stage.

The flow is:

```text
Camera frame
     ↓
OpenCV prepares image
     ↓
MediaPipe Pose analyzes body
     ↓
33 body landmarks are detected
     ↓
Skeleton is drawn on the video
     ↓
Landmark data is passed to the AI model
```

### Tools and Libraries Used

| Tool / Library | Simple Explanation |
|---|---|
| MediaPipe Pose | Detects the user's body landmarks from each camera frame. |
| BlazePose | The pose-estimation technology behind MediaPipe Pose. It helps estimate body joints quickly. |
| OpenCV | Prepares frames before MediaPipe processes them and draws visual overlays. |
| NumPy | Stores landmark numbers in a clean mathematical format for later processing. |

### AI Concept Used: Pose Estimation

Pose estimation is an AI computer vision concept where the system identifies the position of human body joints in an image or video.

In this project, pose estimation is used to convert a live camera image into a body skeleton. This skeleton becomes the base input for yoga pose classification.

### Why This Part Is Important

Yoga poses are mainly about body alignment. By detecting body landmarks, the system can understand posture through body geometry rather than through raw images. This makes the system faster, simpler, and more focused on the actual pose.

---

## Part 3: Pose Understanding and AI Prediction

### Important Feature: Classifying the Yoga Pose

The third major feature is the actual AI prediction. Once the system has body landmarks, it converts them into a set of numbers and sends them to a trained machine learning model.

The trained model predicts which yoga pose the user is performing.

The project currently supports 17 yoga pose classes:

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

### What Happens in This Part

The body landmarks are not sent directly to the neural network in a raw form. They are first transformed into a feature vector.

A **feature vector** is simply a list of numbers that describes the user's posture.

The system creates a **105-dimensional feature vector**:

- 99 values come from the 33 body landmarks.
- 6 values come from important joint angles.

The six joint angles are:

- left elbow,
- right elbow,
- left knee,
- right knee,
- left hip,
- right hip.

These angles help the model understand whether arms, legs, and hips are bent or straight.

### Architecture Used in This Part

This part is the machine learning inference layer.

The architecture is:

```text
33 body landmarks
       ↓
Feature engineering
       ↓
105-number posture description
       ↓
StandardScaler normalization
       ↓
Keras neural network model
       ↓
Pose probability scores
       ↓
Final predicted pose
```

### Tools and Libraries Used

| Tool / Library / File | Simple Explanation |
|---|---|
| NumPy | Performs mathematical operations on landmark coordinates and angles. |
| scikit-learn StandardScaler | Normalizes the feature values so they match the format used during model training. |
| TensorFlow / Keras | Runs the trained neural network model. |
| `model.h5` | The trained neural network file. It contains the learned pose-classification model. |
| `scaler.pkl` | The saved scaler used to normalize inputs before prediction. |
| `label_encoder.pkl` | Converts the model's numeric prediction into a readable pose name. |

### AI Concept Used: Feature Engineering

Feature engineering means converting raw data into a useful format for machine learning.

Here, the raw body landmarks are converted into:

- body position values,
- hip-centered coordinates,
- and joint angles.

This helps the model focus on the shape of the body instead of the user's location in the camera frame.

### AI Concept Used: Neural Network Classification

The system uses a trained deep learning model to classify the posture.

The neural network receives the 105-number input and produces probability scores for each yoga pose. The pose with the highest score is selected as the predicted pose.

### Why This Part Is Important

This is the main AI decision-making part of the project. It turns body movement into a recognized yoga pose. Without this part, the system would only show a skeleton but would not understand what pose the user is doing.

---

## Part 4: Real-Time Feedback and Correction Display

### Important Feature: Confidence-Based Alignment Feedback

The fourth major feature is real-time feedback. The system does not only predict a pose name; it also shows how confident the model is.

The confidence score helps the user understand whether the model strongly recognizes the pose or whether the posture may need adjustment.

The frontend displays statuses such as:

- Waiting,
- Incorrect,
- Adjust,
- Correct.

### What Happens in This Part

After the model predicts a pose:

1. The system receives probability scores from the model.
2. The most likely pose is selected.
3. The confidence value is converted into a percentage.
4. Recent predictions are smoothed to reduce sudden jumps.
5. The backend prepares feedback text.
6. The frontend displays pose name, confidence percentage, and status.

For example:

```text
Detected Pose: Tree Pose
Confidence: 86%
Status: Correct
```

If the confidence is lower, the system may show:

```text
Detected Pose: Tree Pose
Confidence: 55%
Status: Adjust
```

### Architecture Used in This Part

This part connects the AI backend to the user interface.

The video stream and the prediction data travel separately:

```text
Processed video frame
       ↓
/video_feed
       ↓
Browser video area

Pose name + confidence + status
       ↓
/get_data
       ↓
Frontend JavaScript
       ↓
Confidence panel updates
```

The reason for separating video and prediction data is that the video needs to stream continuously, while the statistics can be updated every few milliseconds.

### Tools and Libraries Used

| Tool / Library | Simple Explanation |
|---|---|
| Flask JSON API | Sends pose name, confidence, and feedback from backend to frontend. |
| JavaScript Fetch API | The browser repeatedly asks the backend for the latest prediction data. |
| Moving Average Smoothing | Averages recent model predictions so the output does not jump too much. |
| HTML/CSS | Displays the confidence meter, pose name, and status badge. |

### AI Concept Used: Probability Smoothing

AI models can sometimes change predictions quickly from frame to frame. This is called jitter.

To reduce jitter, the system stores recent probability results and averages them. This makes the displayed result more stable and easier for the user to understand.

### AI Concept Used: Confidence Interpretation

The model gives probabilities, not just a final answer. The system uses these probabilities to estimate how strongly the model recognizes the current pose.

This is useful because a pose classification is more helpful when the user also knows how confident the system is.

### Why This Part Is Important

A yoga assistant should not only detect poses but also communicate clearly with the user. This feedback layer makes the AI result understandable and useful during practice.

---

## Part 5: User Interface, Recommendations, and Complete System Flow

### Important Feature: Complete Practice Experience

The fifth major feature is the complete user experience. The project is not just a model running in the background. It has a dashboard, a pose gallery, a practice room, live confidence display, and a simple recommendation system.

This makes the project usable as a full application.

### Main User Features

The system includes:

- a home dashboard,
- an explanation of the AI pipeline,
- a searchable yoga pose gallery,
- a live practice page,
- camera start and stop controls,
- real-time pose confidence,
- alignment status,
- and a recommendation section based on user concern.

### Recommendation Feature

The recommendation feature lets the user choose a concern such as:

- back pain,
- neck tension,
- knee pain,
- stress relief,
- hip opening.

The system then suggests a suitable pose.

For example:

| User Concern | Suggested Pose |
|---|---|
| Back pain | Bridge Pose |
| Neck tension | Cat Pose |
| Knee pain | Tree Pose |
| Stress relief | Child Pose |
| Hip opening | Goddess Pose |

This recommendation feature is rule-based. That means it uses a fixed mapping created by the developer, not a separate trained AI recommendation model.

### Architecture Used in This Part

This is the full application architecture:

```text
Frontend Dashboard
       ↓
User selects practice or recommendation
       ↓
Flask backend handles request
       ↓
Camera and AI pipeline run when practice starts
       ↓
Model predicts pose
       ↓
Backend sends video + data
       ↓
Frontend updates the user interface
```

### Tools and Libraries Used

| Tool / Library / File | Simple Explanation |
|---|---|
| Flask | Connects all pages and backend routes. |
| Jinja2 | Allows Flask to send selected pose information into the practice page. |
| HTML | Creates the structure of the dashboard and practice page. |
| CSS | Creates the glassmorphism design, cards, layout, and responsive interface. |
| JavaScript | Controls camera start/stop, polling, and live UI updates. |
| `templates/index.html` | Main dashboard page. |
| `templates/practice.html` | Live practice page. |
| `app.py` | Main Flask backend that connects frontend, camera, AI model, and recommendation logic. |
| `yoga_inference.py` | Shared AI inference logic. |
| `live_yoga_corrector_v3.py` | Standalone desktop version for running the system outside the browser. |

### Complete System Summary

The complete system works like this:

1. The user opens the dashboard.
2. The user selects a pose or opens live practice.
3. The browser asks the Flask backend to start the video stream.
4. OpenCV opens the webcam.
5. MediaPipe detects body landmarks.
6. The system converts landmarks into a 105-value posture description.
7. The scaler normalizes the values.
8. The Keras model predicts the yoga pose.
9. The system smooths the prediction.
10. The backend sends live video and prediction data to the frontend.
11. The frontend shows the pose, confidence, and alignment status.

### Why This Part Is Important

This part turns the AI model into a real usable application. Many AI projects stop at model training, but this project goes further by connecting the trained model to a working frontend, backend, webcam stream, and real-time user interaction.

---

## Final Conclusion

VirtualAsana is a complete AI-based yoga posture detection system. It uses computer vision to see the user, pose estimation to understand body structure, feature engineering to prepare posture data, and a neural network to classify yoga poses.

The most important strength of the project is that it connects the full AI pipeline into a working application:

```text
Camera → Body Landmarks → Feature Vector → AI Model → Confidence → User Feedback
```

The system demonstrates several important AI course concepts:

- computer vision,
- human pose estimation,
- feature engineering,
- data normalization,
- deep learning classification,
- probability-based confidence,
- prediction smoothing,
- and real-time AI feedback.

At the same time, it includes practical software engineering concepts:

- Flask backend routing,
- live video streaming,
- frontend polling,
- camera threading,
- browser-based UI,
- and a standalone desktop version.

In simple terms, VirtualAsana acts like a basic virtual yoga assistant. It watches the user's body position through the webcam, identifies the yoga pose, and gives immediate confidence-based feedback through the web interface.
