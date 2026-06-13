"""
Feature Extraction Module
==========================
Extracts intermediate feature maps from MobileNetV2 for visualisation and
provides structured layer metadata for the Neural Network Architecture
Explorer in the front-end.
"""

import io
import base64
import logging

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy imports / singletons
# ---------------------------------------------------------------------------
_tf = None


def _get_tf():
    """Return the TensorFlow module, importing it once on first call."""
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


def _get_base_model():
    """
    Return the shared MobileNetV2 model from the classifier module.

    This avoids loading the weights twice if the classifier has already
    been initialised.
    """
    from models.classifier import _get_model
    return _get_model()


def _preprocess_image(image_bytes: bytes) -> "np.ndarray":
    """
    Decode raw image bytes and preprocess for MobileNetV2.

    Args:
        image_bytes: Raw bytes of the uploaded image.

    Returns:
        np.ndarray of shape (1, 224, 224, 3).
    """
    tf = _get_tf()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# ---------------------------------------------------------------------------
# Feature-map cache keyed by requested layer names
# ---------------------------------------------------------------------------
_feature_models: dict[str, "tf.keras.Model"] = {}


def _build_feature_model(layer_names: list[str]):
    """
    Build a Keras model whose outputs are the activations of the
    specified layers.

    Args:
        layer_names: List of layer names whose outputs are required.

    Returns:
        tf.keras.Model
    """
    tf = _get_tf()
    key = tuple(sorted(layer_names))
    if key not in _feature_models:
        base = _get_base_model()
        outputs = []
        valid_names = []
        for name in layer_names:
            try:
                outputs.append(base.get_layer(name).output)
                valid_names.append(name)
            except ValueError:
                logger.warning("Layer '%s' not found in MobileNetV2 — skipped.", name)

        if not outputs:
            raise ValueError(
                "None of the requested layers were found in MobileNetV2."
            )

        _feature_models[key] = (
            tf.keras.Model(inputs=base.input, outputs=outputs),
            valid_names,
        )
    return _feature_models[key]


def _feature_map_to_base64(fmap: np.ndarray, max_channels: int = 16,
                           thumb_size: int = 64) -> list[str]:
    """
    Convert a single feature-map tensor to a list of base64-encoded PNG
    thumbnail images (one per channel, up to *max_channels*).

    Args:
        fmap: Array of shape (H, W, C) — a single sample, no batch dim.
        max_channels: Maximum number of channels to return.
        thumb_size: Width/height of each thumbnail in pixels.

    Returns:
        List of base64 PNG strings.
    """
    channels = min(fmap.shape[-1], max_channels)
    thumbnails: list[str] = []

    for c in range(channels):
        channel_data = fmap[:, :, c]

        # Normalise to [0, 255]
        cmin, cmax = channel_data.min(), channel_data.max()
        if cmax - cmin > 0:
            channel_data = (channel_data - cmin) / (cmax - cmin) * 255.0
        else:
            channel_data = np.zeros_like(channel_data)

        img = Image.fromarray(channel_data.astype(np.uint8), mode="L")
        img = img.resize((thumb_size, thumb_size), Image.NEAREST)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        thumbnails.append(base64.b64encode(buf.read()).decode("utf-8"))

    return thumbnails


# ---------------------------------------------------------------------------
# Default layers selected for visualisation
# ---------------------------------------------------------------------------
DEFAULT_VIS_LAYERS = [
    "Conv1",                          # first convolution
    "block_1_expand",                 # early expansion
    "block_3_expand",                 # mid-early
    "block_6_expand",                 # mid
    "block_10_expand",                # mid-deep
    "block_13_expand",                # deep
    "block_16_expand",                # very deep
    "Conv_1",                         # final 1×1 conv
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_feature_maps(image_bytes: bytes,
                     layer_names: list[str] | None = None) -> dict:
    """
    Extract intermediate feature-map thumbnails from MobileNetV2.

    Args:
        image_bytes: Raw image bytes.
        layer_names: Optional list of layer names. Defaults to a curated
            set spanning the depth of the network.

    Returns:
        dict with key ``feature_maps`` — a list of dicts, each containing:
            - layer_name  (str)
            - shape       (list): spatial + channel dims
            - thumbnails  (list[str]): base64-encoded PNG images
    """
    if layer_names is None:
        layer_names = DEFAULT_VIS_LAYERS

    feat_model, valid_names = _build_feature_model(layer_names)
    tensor = _preprocess_image(image_bytes)
    outputs = feat_model.predict(tensor, verbose=0)

    # When there is a single output, Keras returns a plain array
    if not isinstance(outputs, list):
        outputs = [outputs]

    result: list[dict] = []
    for name, fmap in zip(valid_names, outputs):
        fmap_squeezed = fmap[0]  # remove batch dim
        result.append(
            {
                "layer_name": name,
                "shape": list(fmap_squeezed.shape),
                "thumbnails": _feature_map_to_base64(fmap_squeezed),
            }
        )

    return {"feature_maps": result}


def get_architecture_data() -> list[dict]:
    """
    Return structured metadata for every layer in MobileNetV2, suitable
    for the Neural Network Architecture Explorer.

    Returns:
        list of dicts, each containing:
            - name         (str)
            - type         (str): Keras layer class name
            - kernel_size  (list | None)
            - filters      (int | None)
            - output_shape (tuple | None)
            - params       (int)
            - activation   (str | None)
    """
    model = _get_base_model()

    architecture: list[dict] = []
    for layer in model.layers:
        config = layer.get_config()

        # Extract kernel size if applicable
        kernel_size = None
        if "kernel_size" in config:
            kernel_size = list(config["kernel_size"])

        # Extract number of filters
        filters = config.get("filters", None)

        # Extract activation
        activation = None
        if "activation" in config:
            act = config["activation"]
            if isinstance(act, dict):
                activation = act.get("class_name", str(act))
            else:
                activation = str(act)

        try:
            output_shape = layer.output_shape
        except (AttributeError, RuntimeError):
            output_shape = None

        architecture.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "kernel_size": kernel_size,
                "filters": filters,
                "output_shape": output_shape,
                "params": int(layer.count_params()),
                "activation": activation,
            }
        )

    return architecture
