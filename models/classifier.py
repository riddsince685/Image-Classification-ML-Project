"""
Image Classification Module
============================
Provides image classification using MobileNetV2 (pretrained on ImageNet),
Grad-CAM heatmap generation for visual explanations, and model architecture
introspection utilities.

All models are lazy-loaded as singletons to conserve memory and speed up
subsequent requests.
"""

import io
import base64
import logging

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded singleton for TensorFlow (import is heavy)
# ---------------------------------------------------------------------------
_tf = None
_model = None
_gradcam_model = None


def _get_tf():
    """Return the TensorFlow module, importing it once on first call."""
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


def _get_model():
    """
    Return the MobileNetV2 model singleton, creating it on first call.

    Returns:
        tf.keras.Model: MobileNetV2 pretrained on ImageNet.
    """
    global _model
    if _model is None:
        tf = _get_tf()
        logger.info("Loading MobileNetV2 model (ImageNet weights)…")
        _model = tf.keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=True,
            input_shape=(224, 224, 3),
        )
        _model.trainable = False
        logger.info("MobileNetV2 loaded successfully.")
    return _model


def _get_gradcam_model():
    """
    Build and cache a secondary model that outputs both the last conv
    layer activations and the final predictions — used by Grad-CAM.

    Returns:
        tuple: (grad_model, last_conv_layer_name)
    """
    global _gradcam_model
    if _gradcam_model is None:
        tf = _get_tf()
        model = _get_model()

        # Find the last convolutional layer
        last_conv_layer_name = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break

        if last_conv_layer_name is None:
            raise RuntimeError("Could not locate a Conv2D layer in MobileNetV2.")

        grad_model = tf.keras.Model(
            inputs=model.input,
            outputs=[
                model.get_layer(last_conv_layer_name).output,
                model.output,
            ],
        )
        _gradcam_model = (grad_model, last_conv_layer_name)
    return _gradcam_model


# ---------------------------------------------------------------------------
# Image pre-processing helpers
# ---------------------------------------------------------------------------

def _preprocess_image(image_bytes: bytes) -> "np.ndarray":
    """
    Decode raw image bytes and preprocess for MobileNetV2.

    Args:
        image_bytes: Raw bytes of the uploaded image (JPEG, PNG, etc.).

    Returns:
        np.ndarray: Batch tensor of shape (1, 224, 224, 3) ready for inference.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)

    tf = _get_tf()
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_image(image_bytes: bytes) -> dict:
    """
    Classify an image using MobileNetV2.

    Args:
        image_bytes: Raw image bytes.

    Returns:
        dict with keys:
            predictions: list of dicts, each containing
                - class     (str): human-readable label
                - class_id  (str): ImageNet synset id
                - confidence (float): probability in [0, 1]
            top_class: str — the most likely class name
            inference_time: float — seconds taken for inference
    """
    import time
    tf = _get_tf()
    model = _get_model()

    tensor = _preprocess_image(image_bytes)
    t0 = time.perf_counter()
    preds = model.predict(tensor, verbose=0)
    inference_time = time.perf_counter() - t0
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=5)[0]

    predictions = [
        {
            "class_id": class_id,
            "class": class_name,
            "confidence": round(float(confidence), 5),
        }
        for class_id, class_name, confidence in decoded
    ]

    return {
        "predictions": predictions,
        "top_class": predictions[0]["class"] if predictions else None,
        "inference_time": round(inference_time, 4),
    }


def generate_gradcam(image_bytes: bytes, class_index: int = None) -> str:
    """
    Generate a Grad-CAM heatmap overlay for visual explanation.

    Uses ``tf.GradientTape`` to compute the gradient of the predicted (or
    specified) class score with respect to the feature maps of the last
    convolutional layer, producing a class-discriminative heatmap.

    Args:
        image_bytes: Raw image bytes.
        class_index: Optional ImageNet class index (0–999). If *None*, the
            top predicted class is used.

    Returns:
        str: Base64-encoded PNG image of the heatmap overlay.
    """
    tf = _get_tf()
    import cv2  # local import to keep module import lightweight

    grad_model, _ = _get_gradcam_model()
    tensor = _preprocess_image(image_bytes)
    tensor = tf.convert_to_tensor(tensor)

    # Forward pass under GradientTape
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        conv_outputs, predictions = grad_model(tensor)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_score = predictions[:, class_index]

    # Gradient of the class score w.r.t. conv layer output
    grads = tape.gradient(class_score, conv_outputs)

    # Global-average-pool the gradients to get per-filter weights
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weighted combination of feature maps
    cam = tf.reduce_sum(conv_outputs[0] * weights, axis=-1).numpy()

    # ReLU — keep only positive influence
    cam = np.maximum(cam, 0)

    # Normalise to [0, 1]
    if cam.max() != 0:
        cam = cam / cam.max()

    # Resize heatmap to match original image dimensions
    original_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    orig_w, orig_h = original_img.size
    heatmap = cv2.resize(cam, (orig_w, orig_h))
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend with original image
    original_arr = np.array(original_img, dtype=np.uint8)
    overlay = cv2.addWeighted(original_arr, 0.6, heatmap_colored, 0.4, 0)

    # Encode to base64 PNG
    overlay_img = Image.fromarray(overlay)
    buf = io.BytesIO()
    overlay_img.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def get_model_info() -> dict:
    """
    Return architectural metadata for every layer in MobileNetV2.

    Returns:
        dict with key ``layers`` — a list of dicts, each containing:
            - name (str)
            - type (str): class name of the layer
            - output_shape (list)
            - param_count (int): number of trainable + non-trainable params
            - trainable (bool)
    """
    model = _get_model()

    layers_info = []
    for layer in model.layers:
        try:
            output_shape = layer.output_shape
        except (AttributeError, RuntimeError):
            output_shape = None

        layers_info.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": output_shape,
                "params": int(layer.count_params()),
                "trainable": layer.trainable,
            }
        )

    return {
        "model_name": "MobileNetV2",
        "total_params": int(model.count_params()),
        "total_layers": len(model.layers),
        "input_shape": [None, 224, 224, 3],
        "layers": layers_info,
    }
