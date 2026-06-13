"""
AI-Powered Image Recognition Studio — Flask Backend
=====================================================
REST API that exposes MobileNetV2 classification, SSD MobileNet V2 object
detection, Grad-CAM explanations, feature-map extraction, and model
architecture introspection.

Run with::

    python app.py
"""

import os
import io
import base64
import logging
import traceback

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)

# 16 MB upload limit
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Ensure the uploads directory exists
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _success(data: dict, status: int = 200):
    """Return a standardised success JSON response."""
    return jsonify({"success": True, "data": data}), status


def _error(message: str, status: int = 400):
    """Return a standardised error JSON response."""
    return jsonify({"success": False, "error": message}), status


def _extract_image_bytes() -> bytes:
    """
    Extract image bytes from the current request.

    Supports two modes:
        1. **Multipart file upload** — field name ``image`` or ``file``.
        2. **JSON body** with a ``image`` key containing a base64 string
           (optionally prefixed with a data-URI header).

    Returns:
        bytes: Raw image bytes.

    Raises:
        ValueError: If no image could be found in the request.
    """
    # --- Multipart file upload -------------------------------------------
    for field in ("image", "file"):
        if field in request.files:
            f = request.files[field]
            if f.filename:
                return f.read()

    # --- JSON body with base64 -------------------------------------------
    if request.is_json:
        data = request.get_json(silent=True)
        if data and "image" in data:
            b64 = data["image"]
            # Strip optional data-URI prefix
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            return base64.b64decode(b64)

    raise ValueError(
        "No image provided. Send a file via multipart upload (field 'image' "
        "or 'file') or a base64 string in a JSON body ({\"image\": \"...\"})."
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the front-end single-page application."""
    try:
        return render_template("index.html")
    except Exception:
        return _success({
            "message": "AI-Powered Image Recognition Studio API",
            "version": "1.0.0",
            "endpoints": [
                "POST /api/classify",
                "POST /api/detect",
                "POST /api/gradcam",
                "GET  /api/model-info",
                "POST /api/feature-maps",
                "GET  /api/health",
            ],
        })


@app.route("/api/health", methods=["GET"])
def health():
    """Health-check endpoint."""
    return _success({"status": "healthy", "service": "image-recognition-studio"})


# ---- Classification ------------------------------------------------------

@app.route("/api/classify", methods=["POST"])
def classify():
    """
    Accept an image and return top-5 ImageNet classification predictions.

    Accepts:
        - Multipart file upload (field ``image`` or ``file``).
        - JSON body ``{"image": "<base64>"}``

    Returns:
        JSON ``{success, data: {predictions, top_class}}``
    """
    try:
        image_bytes = _extract_image_bytes()
    except ValueError as exc:
        return _error(str(exc), 400)

    try:
        from models.classifier import classify_image
        result = classify_image(image_bytes)
        return _success(result)
    except Exception as exc:
        logger.error("Classification failed: %s\n%s", exc, traceback.format_exc())
        return _error(f"Classification failed: {exc}", 500)


# ---- Object Detection ----------------------------------------------------

@app.route("/api/detect", methods=["POST"])
def detect():
    """
    Accept an image and return object detections with bounding boxes.

    Query params:
        threshold (float): Minimum confidence, default 0.4.

    Returns:
        JSON ``{success, data: {detections, detection_count, …}}``
    """
    try:
        image_bytes = _extract_image_bytes()
    except ValueError as exc:
        return _error(str(exc), 400)

    threshold = request.args.get("threshold", 0.4, type=float)

    # Also check JSON body for threshold
    if request.is_json:
        data = request.get_json(silent=True)
        if data and "threshold" in data:
            threshold = float(data["threshold"])

    try:
        from models.detector import detect_objects
        result = detect_objects(image_bytes, threshold=threshold)
        return _success(result)
    except RuntimeError as exc:
        # Typically a TF Hub loading failure
        logger.error("Detection failed: %s", exc)
        return _error(str(exc), 503)
    except Exception as exc:
        logger.error("Detection failed: %s\n%s", exc, traceback.format_exc())
        return _error(f"Detection failed: {exc}", 500)


# ---- Grad-CAM ------------------------------------------------------------

@app.route("/api/gradcam", methods=["POST"])
def gradcam():
    """
    Generate a Grad-CAM heatmap overlay for an image.

    Optional params (query string or JSON body):
        class_index (int): ImageNet class index (0–999).

    Returns:
        JSON ``{success, data: {heatmap, class_index}}``
    """
    try:
        image_bytes = _extract_image_bytes()
    except ValueError as exc:
        return _error(str(exc), 400)

    class_index = request.args.get("class_index", None, type=int)
    if request.is_json:
        data = request.get_json(silent=True)
        if data and "class_index" in data:
            class_index = int(data["class_index"])

    try:
        from models.classifier import generate_gradcam, classify_image
        heatmap_b64 = generate_gradcam(image_bytes, class_index=class_index)
        # Get predicted class name for display
        result = classify_image(image_bytes)
        predicted_class = result.get("top_class", "Unknown")
        return _success({
            "heatmap": heatmap_b64,
            "class_index": class_index,
            "predicted_class": predicted_class,
        })
    except Exception as exc:
        logger.error("Grad-CAM failed: %s\n%s", exc, traceback.format_exc())
        return _error(f"Grad-CAM generation failed: {exc}", 500)


# ---- Model Info -----------------------------------------------------------

@app.route("/api/model-info", methods=["GET"])
def model_info():
    """
    Return MobileNetV2 architecture metadata (layers, shapes, params).

    Returns:
        JSON ``{success, data: {model_name, total_params, layers, …}}``
    """
    try:
        from models.classifier import get_model_info
        info = get_model_info()
        return _success(info)
    except Exception as exc:
        logger.error("Model info failed: %s\n%s", exc, traceback.format_exc())
        return _error(f"Failed to retrieve model info: {exc}", 500)


# ---- Feature Maps ---------------------------------------------------------

@app.route("/api/feature-maps", methods=["GET", "POST"])
def feature_maps():
    """
    Extract and return intermediate feature-map thumbnails.

    Accepts image via POST multipart/base64 or GET with query param
    ``image`` (base64).  Optional ``layers`` param (comma-separated layer
    names).

    Returns:
        JSON ``{success, data: {feature_maps: [...]}}``
    """
    try:
        image_bytes = _extract_image_bytes()
    except ValueError as exc:
        return _error(str(exc), 400)

    # Parse optional layer names
    layer_names = None
    layers_param = request.args.get("layers", None)
    if layers_param:
        layer_names = [l.strip() for l in layers_param.split(",") if l.strip()]

    if request.is_json:
        data = request.get_json(silent=True)
        if data and "layers" in data:
            layer_names = data["layers"]

    try:
        from models.feature_extractor import get_feature_maps
        result = get_feature_maps(image_bytes, layer_names=layer_names)
        return _success(result)
    except Exception as exc:
        logger.error("Feature maps failed: %s\n%s", exc, traceback.format_exc())
        return _error(f"Feature map extraction failed: {exc}", 500)


# ---- Architecture Data (for NN Explorer) ----------------------------------

@app.route("/api/architecture", methods=["GET"])
def architecture():
    """
    Return structured layer data for the Neural Network Architecture
    Explorer UI component.

    Returns:
        JSON ``{success, data: {architecture: [...]}}``
    """
    try:
        from models.feature_extractor import get_architecture_data
        arch = get_architecture_data()
        return _success({"architecture": arch})
    except Exception as exc:
        logger.error("Architecture data failed: %s\n%s", exc, traceback.format_exc())
        return _error(f"Failed to retrieve architecture data: {exc}", 500)


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle uploads that exceed the 16 MB limit."""
    return _error("File too large. Maximum upload size is 16 MB.", 413)


@app.errorhandler(404)
def not_found(error):
    """Handle unknown routes."""
    return _error("Endpoint not found.", 404)


@app.errorhandler(405)
def method_not_allowed(error):
    """Handle unsupported HTTP methods."""
    return _error("Method not allowed.", 405)


@app.errorhandler(500)
def internal_server_error(error):
    """Handle uncaught exceptions."""
    return _error("Internal server error.", 500)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
