# VirtualAsana Backend

This project connects the provided Flask templates to the trained yoga posture model artifacts:

- `model.h5`
- `scaler.pkl`
- `label_encoder.pkl`

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run The Web App

```powershell
python app.py
```

Open `http://127.0.0.1:5000`, choose a pose or go to Practice, then start the camera.

## Run The Desktop CLI

```powershell
python live_yoga_corrector_v3.py
python live_yoga_corrector_v3.py --target Tree_Pose
```

Press `q` or `Esc` to exit the desktop camera window.

## Feature Contract

The backend and desktop CLI both use `yoga_inference.py` for model input generation:

- 33 MediaPipe pose landmarks
- 99 spatial coordinates matching the Colab training notebook: hip-centered `x/y` and raw MediaPipe `z`
- 6 joint angles: left/right elbows, knees, and hips
- angles calculated from 2D `(x, y)` points, matching training
- angles normalized by `degrees / 180`
- final vector size: `105`
