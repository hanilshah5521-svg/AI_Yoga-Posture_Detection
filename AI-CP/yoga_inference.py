from __future__ import annotations

import math
import pickle
import json
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np


FEATURE_DIM = 105
LANDMARK_COUNT = 33

# MediaPipe Pose landmark indices.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

ANGLE_TRIPLETS = (
    (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
    (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
)


def display_name(label: Any) -> str:
    return str(label).replace("_", " ").strip()


def canonical_label(label: Any) -> str:
    return str(label).strip().lower().replace(" ", "_")


def _landmark_xyz(landmarks: Iterable[Any]) -> np.ndarray:
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    if coords.shape != (LANDMARK_COUNT, 3):
        raise ValueError(f"Expected {LANDMARK_COUNT} pose landmarks, got shape {coords.shape}.")
    return coords


def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the angle ABC in degrees using dot-product geometry."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom <= 1e-8:
        return 0.0
    cosine = float(np.dot(ba, bc) / denom)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def extract_feature_vector(landmarks: Iterable[Any]) -> np.ndarray:
    """Build the trained 105D feature vector.

    This intentionally mirrors `Final Model File.ipynb`: x/y are hip-centered,
    z is kept as MediaPipe's raw z value, and joint angles are calculated in 2D.
    The project brief says to center z too, but the downloaded scaler/model were
    fitted with raw z, so inference must preserve that training-time contract.
    """
    coords = _landmark_xyz(landmarks)
    hip_center_xy = (coords[LEFT_HIP, :2] + coords[RIGHT_HIP, :2]) / 2.0

    normalized_coords = coords.copy()
    normalized_coords[:, :2] -= hip_center_xy

    angles = [
        calculate_angle(coords[a, :2], coords[b, :2], coords[c, :2]) / 180.0
        for a, b, c in ANGLE_TRIPLETS
    ]

    features = np.concatenate([normalized_coords.reshape(-1), np.array(angles, dtype=np.float32)])
    if features.shape[0] != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} features, got {features.shape[0]}.")
    return features.astype(np.float32)


class YogaPoseClassifier:
    def __init__(
        self,
        model_path: str | Path = "model.h5",
        scaler_path: str | Path = "scaler.pkl",
        label_encoder_path: str | Path = "label_encoder.pkl",
        smoothing_window: int = 7,
    ) -> None:
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self.label_encoder_path = Path(label_encoder_path)
        self.smoothing_window = smoothing_window
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.probability_buffer: deque[np.ndarray] = deque(maxlen=smoothing_window)
        self.class_names: list[str] = []

    def load(self) -> None:
        missing = [str(path) for path in (self.model_path, self.scaler_path, self.label_encoder_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing required artifact(s): {', '.join(missing)}")

        self.model = load_keras_h5_compat(self.model_path)
        with self.scaler_path.open("rb") as file:
            self.scaler = pickle.load(file)
        with self.label_encoder_path.open("rb") as file:
            self.label_encoder = pickle.load(file)

        n_features = getattr(self.scaler, "n_features_in_", FEATURE_DIM)
        if int(n_features) != FEATURE_DIM:
            raise ValueError(f"Scaler expects {n_features} features, but this app produces {FEATURE_DIM}.")

        classes = getattr(self.label_encoder, "classes_", None)
        if classes is None:
            raise ValueError("label_encoder.pkl does not expose classes_.")
        self.class_names = [str(name) for name in classes]

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.scaler is not None and self.label_encoder is not None

    def predict(self, landmarks: Iterable[Any]) -> dict[str, Any]:
        if not self.is_loaded:
            self.load()

        features = extract_feature_vector(landmarks).reshape(1, -1)
        scaled_features = self.scaler.transform(features)
        probabilities = np.asarray(self.model.predict(scaled_features, verbose=0), dtype=np.float32)[0]

        if probabilities.shape[0] != len(self.class_names):
            raise ValueError(
                f"Model returned {probabilities.shape[0]} classes, label encoder has {len(self.class_names)}."
            )

        self.probability_buffer.append(probabilities)
        smoothed = np.mean(np.stack(self.probability_buffer), axis=0)
        top_index = int(np.argmax(smoothed))
        top_label = self.class_names[top_index]

        return {
            "pose": display_name(top_label),
            "label": top_label,
            "confidence": float(smoothed[top_index]),
            "probabilities": {display_name(label): float(smoothed[i]) for i, label in enumerate(self.class_names)},
        }

    def target_confidence(self, prediction: dict[str, Any], target_pose: str | None) -> float:
        if not target_pose:
            return float(prediction.get("confidence", 0.0))

        target_key = canonical_label(target_pose)
        probabilities = prediction.get("probabilities", {})
        for label, probability in probabilities.items():
            if canonical_label(label) == target_key:
                return float(probability)
        return 0.0


def _sanitize_keras_config(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get("class_name") == "DTypePolicy" and isinstance(value.get("config"), dict):
            return value["config"].get("name", "float32")
        sanitized = {key: _sanitize_keras_config(item) for key, item in value.items() if key not in {"quantization_config", "optional"}}
        if sanitized.get("class_name") == "InputLayer":
            config = sanitized.get("config")
            if isinstance(config, dict) and "batch_shape" in config and "batch_input_shape" not in config:
                config["batch_input_shape"] = config.pop("batch_shape")
        return sanitized
    if isinstance(value, list):
        return [_sanitize_keras_config(item) for item in value]
    return value


def _write_sanitized_h5(source_path: Path) -> Path:
    import h5py

    temp_file = tempfile.NamedTemporaryFile(prefix="virtualasana_model_", suffix=".h5", delete=False)
    temp_path = Path(temp_file.name)
    temp_file.close()
    shutil.copy2(source_path, temp_path)

    with h5py.File(temp_path, "r+") as h5_file:
        model_config = h5_file.attrs.get("model_config")
        if model_config is None:
            return temp_path
        if isinstance(model_config, bytes):
            model_config = model_config.decode("utf-8")
        config = json.loads(model_config)
        config = _sanitize_keras_config(config)
        h5_file.attrs.modify("model_config", json.dumps(config).encode("utf-8"))

    return temp_path


def load_keras_h5_compat(model_path: str | Path) -> Any:
    """Load legacy H5 models across minor Keras config-format differences."""
    from tensorflow.keras.models import load_model

    path = Path(model_path)
    try:
        return load_model(path, compile=False)
    except TypeError as exc:
        known_compat_error = any(
            token in str(exc)
            for token in ("quantization_config", "batch_shape", "optional")
        )
        if not known_compat_error:
            raise
        sanitized_path = _write_sanitized_h5(path)
        try:
            return load_model(sanitized_path, compile=False)
        finally:
            sanitized_path.unlink(missing_ok=True)


def alignment_feedback(detected_pose: str, confidence: float, target_pose: str | None = None) -> tuple[str, str]:
    percent = confidence * 100.0
    if percent <= 0:
        return "Waiting", "Step fully into frame so MediaPipe can find all body landmarks."

    if target_pose and canonical_label(detected_pose) != canonical_label(target_pose):
        if percent >= 50:
            return "Adjust", f"Model sees {detected_pose}; keep refining toward {display_name(target_pose)}."
        return "Searching", f"Hold {display_name(target_pose)} steadily while the model locks on."

    if percent >= 80:
        return "Correct", "Strong alignment signal. Hold steady and breathe normally."
    if percent >= 50:
        return "Adjust", "Recognition is improving. Slow down and make the full body visible."
    return "Searching", "Low confidence. Reframe the camera and settle into the posture."
