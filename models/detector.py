"""
Object Detection Module
========================
Provides object detection using SSD MobileNet V2 loaded from TensorFlow Hub.
Returns bounding boxes, class names (COCO labels), and confidence scores.

The detector model is lazy-loaded as a singleton. If TensorFlow Hub is
unreachable the module surfaces a clear error instead of crashing.
"""

import io
import logging

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# COCO label map — 91 classes (index 0 is background)
# ---------------------------------------------------------------------------
COCO_LABELS = {
    0: "background",
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 12: "___", 13: "stop sign", 14: "parking meter",
    15: "bench", 16: "bird", 17: "cat", 18: "dog", 19: "horse",
    20: "sheep", 21: "cow", 22: "elephant", 23: "bear", 24: "zebra",
    25: "giraffe", 26: "___", 27: "backpack", 28: "umbrella", 29: "___",
    30: "___", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee",
    35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite",
    39: "baseball bat", 40: "baseball glove", 41: "skateboard",
    42: "surfboard", 43: "tennis racket", 44: "bottle", 45: "___",
    46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon",
    51: "bowl", 52: "banana", 53: "apple", 54: "sandwich", 55: "orange",
    56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut",
    61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    66: "___", 67: "dining table", 68: "___", 69: "___", 70: "toilet",
    71: "___", 72: "tv", 73: "laptop", 74: "mouse", 75: "remote",
    76: "keyboard", 77: "cell phone", 78: "microwave", 79: "oven",
    80: "toaster", 81: "sink", 82: "refrigerator", 83: "___", 84: "book",
    85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush",
}

# ---------------------------------------------------------------------------
# Lazy-loaded singleton
# ---------------------------------------------------------------------------
_tf = None
_detector = None
_load_error = None  # cache any Hub loading failure


def _get_tf():
    """Return the TensorFlow module, importing it once on first call."""
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


def _get_detector():
    """
    Load and cache the SSD MobileNet V2 detector from TensorFlow Hub.

    Raises:
        RuntimeError: If the model cannot be downloaded / loaded.
    """
    global _detector, _load_error

    if _load_error is not None:
        raise RuntimeError(_load_error)

    if _detector is None:
        try:
            import tensorflow_hub as hub
            tf = _get_tf()

            logger.info("Loading SSD MobileNet V2 from TensorFlow Hub…")
            _detector = hub.load(
                "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
            )
            logger.info("SSD MobileNet V2 loaded successfully.")
        except Exception as exc:
            _load_error = (
                f"Failed to load SSD MobileNet V2 from TensorFlow Hub: {exc}. "
                "Please check your internet connection and try again."
            )
            logger.error(_load_error)
            raise RuntimeError(_load_error) from exc

    return _detector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _preprocess_image(image_bytes: bytes) -> "np.ndarray":
    """
    Decode raw image bytes into a uint8 tensor suitable for the SSD model.

    Args:
        image_bytes: Raw bytes of the uploaded image.

    Returns:
        np.ndarray of shape (1, H, W, 3), dtype uint8.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    return np.expand_dims(arr, axis=0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_objects(image_bytes: bytes, threshold: float = 0.4) -> dict:
    """
    Run object detection on an image.

    Args:
        image_bytes: Raw image bytes.
        threshold: Minimum confidence score to include a detection (0–1).

    Returns:
        dict with keys:
            detections: list of dicts, each with
                - class      (str)
                - class_id   (int)
                - confidence (float)
                - bbox       (list): [ymin, xmin, ymax, xmax] normalised [0,1]
            count (int): total number of detections above threshold
            inference_time (float): seconds
            image_size (dict): {width, height} of the original image
    """
    import time
    tf = _get_tf()
    detector = _get_detector()

    tensor = _preprocess_image(image_bytes)
    input_tensor = tf.convert_to_tensor(tensor)

    t0 = time.perf_counter()
    results = detector(input_tensor)
    inference_time = time.perf_counter() - t0

    # SSD MobileNet V2 output keys
    boxes = results["detection_boxes"].numpy()[0]       # (N, 4)
    classes = results["detection_classes"].numpy()[0]    # (N,)
    scores = results["detection_scores"].numpy()[0]      # (N,)

    # Get original image dimensions
    img = Image.open(io.BytesIO(image_bytes))
    img_w, img_h = img.size

    detections = []
    for i in range(len(scores)):
        if scores[i] < threshold:
            continue
        class_id = int(classes[i])
        detections.append(
            {
                "class_id": class_id,
                "class": COCO_LABELS.get(class_id, f"class_{class_id}"),
                "confidence": round(float(scores[i]), 5),
                "bbox": [
                    round(float(boxes[i][0]), 5),
                    round(float(boxes[i][1]), 5),
                    round(float(boxes[i][2]), 5),
                    round(float(boxes[i][3]), 5),
                ],
            }
        )

    # Sort by confidence descending
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    # Per-class statistics
    class_counts: dict[str, int] = {}
    for det in detections:
        name = det["class"]
        class_counts[name] = class_counts.get(name, 0) + 1

    return {
        "detections": detections,
        "count": len(detections),
        "class_counts": class_counts,
        "inference_time": round(inference_time, 4),
        "image_size": {"width": img_w, "height": img_h},
    }

