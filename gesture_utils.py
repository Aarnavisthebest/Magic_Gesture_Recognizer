# gesture_utils.py
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from PIL import Image
import streamlit as st

try:
    import tensorflow as tf
    # Dynamic patch to make Keras 3 ignore the legacy 'groups' parameter
    from tensorflow.keras.layers import DepthwiseConv2D
    class PatchedDepthwiseConv2D(DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop('groups', None)
            super().__init__(*args, **kwargs)

    # Dynamic patch for the Sequential/Functional multi-tensor crash
    from tensorflow.keras import Model
    original_model_call = Model.call
    def patched_model_call(self, inputs, *args, **kwargs):
        if isinstance(inputs, (tuple, list)) and len(inputs) > 1:
            if hasattr(self, 'input_names') and self.input_names:
                inputs = {self.input_names: inputs}
        elif isinstance(inputs, dict) and len(inputs) > 1:
            first_key = list(inputs.keys())
            inputs = {first_key: inputs[first_key]}
        return original_model_call(self, inputs, *args, **kwargs)
    
    Model.call = patched_model_call

except Exception:
    tf = None

TM_IMAGE_SIZE = (224, 224)


@st.cache_resource(show_spinner=False)
def load_local_teachable_machine_model(model_path: str, labels_path: str):
    if tf is None:
        raise ImportError("TensorFlow is not installed.")
    model_file, label_file = Path(model_path), Path(labels_path)
    if not model_file.exists() or not label_file.exists():
        raise FileNotFoundError("Model or Labels file missing.")
        
    with tf.keras.utils.custom_object_scope({'DepthwiseConv2D': PatchedDepthwiseConv2D}):
        model = tf.keras.models.load_model(model_file, compile=False)
        return model, load_labels(label_file)


def load_labels(labels_path: Path) -> List[str]:
    labels = []
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            cleaned = line.strip()
            if not cleaned:
                continue
            parts = cleaned.split(" ", 1)
            # FIX: Safely parse the first element string index to check for number markers
            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1].strip())
            else:
                labels.append(cleaned)
    return labels


def preprocess_image_for_model(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB").resize(TM_IMAGE_SIZE)).astype(np.float32)
    return np.expand_dims((arr / 127.5) - 1.0, axis=0)


def get_top_predictions(probabilities: np.ndarray, labels: List[str], top_k: int = 4) -> List[Dict[str, Any]]:
    # Flatten array to isolate continuous probabilities cleanly
    flat_probs = np.squeeze(probabilities).tolist()
    if isinstance(flat_probs, float):  
        flat_probs = [flat_probs]
        
    # FIX: Explicitly sort on x[1] so predictions rank by confidence percentages, not index IDs
    scored = sorted(enumerate(flat_probs), key=lambda x: x[1], reverse=True)
    return [{"label": labels[i] if i < len(labels) else f"Class {i}", "confidence": float(c)} for i, c in scored[:top_k]]


def predict_gesture_from_image(model, labels: List[str], image: Image.Image) -> Dict[str, Any]:
    processed_input = preprocess_image_for_model(image)
    raw_predictions = model(processed_input, training=False)
    raw = np.squeeze(raw_predictions.numpy())
    
    if raw.ndim == 0:
        raw = np.array([raw])
        
    best = int(np.argmax(raw))
    return {
        "label": labels[best] if best < len(labels) else f"Class {best}",
        "confidence": float(raw[best]),
        "top_predictions": get_top_predictions(raw, labels),
    }
