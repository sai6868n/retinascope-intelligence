"""Grad-CAM explainability for the APTOS EfficientNetB0 DR classifier.

TARGET LAYER — verified directly from best_stage2.keras's own saved
config.json (a Keras v3 archive: unzip it and read config.json — no
TensorFlow needed just to inspect the architecture), not assumed:

    fundus_image  (InputLayer,  224x224x3)
      -> fundus_augmentation  (Sequential: RandomFlip/Rotation/Zoom/
         Contrast — training-only, a no-op when the model is called
         with training=False, exactly as aptos_classifier.py already
         calls it via model.predict())
      -> efficientnetb0  (Functional backbone; its OWN output_layers
         entry in config.json is "top_activation", shape (None,7,7,1280)
         — confirmed from the file, not guessed. Internally it also has
         Rescaling/Normalization layers before the stem conv, which is
         why utils/preprocessing.py passes raw [0,255] pixels.)
      -> global_average_pooling  (GlobalAveragePooling2D)
      -> dropout  (no-op at inference)
      -> dr_prediction  (Dense(5, activation="softmax"))

Grad-CAM target = the "efficientnetb0" layer's output tensor
(top_activation): the last feature map that (a) retains spatial
dimensions and (b) sits upstream of pooling/classification — exactly
the standard Grad-CAM recipe, and the only convolutional feature map
available here (EfficientNetB0 is nested as a single sub-model layer,
not exploded into its 238 internal layers in the outer graph).

LOGITS — the Dense head bakes softmax into the layer itself
(activation="softmax"), so there's no separate pre-softmax tensor
already sitting in the graph to point Grad-CAM at. Rather than
rebuilding that layer with a different activation (which would mean
constructing a second copy of the classification head), this reads
the SAME trained kernel/bias with layer.get_weights() — a read-only
export of the already-trained numbers — and recomputes the linear
pre-activation score manually inside the gradient tape. This never
modifies, retrains, or duplicates the trained model; it is the
standard technique for logit-based Grad-CAM against a model whose
softmax is fused into the last layer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

CLASS_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

# All three verified in config.json — see module docstring.
BACKBONE_LAYER_NAME = "efficientnetb0"
GAP_LAYER_NAME = "global_average_pooling"
DENSE_LAYER_NAME = "dr_prediction"


@dataclass
class GradCAMResult:
    available: bool
    target_class: int | None = None
    target_label: str | None = None
    class_probability: float | None = None
    heatmap: np.ndarray | None = None  # normalized [0,1], resized to the model's own input size (224x224)
    heatmap_min: float | None = None
    heatmap_max: float | None = None
    heatmap_mean: float | None = None
    processing_time_ms: float | None = None
    error: str | None = None


class GradCAMGenerator:
    """Wraps ONE already-loaded Keras model instance (the same singleton
    DRClassifier uses for prediction — see services that construct this).
    Builds its internal gradient sub-model lazily, once, on first use.
    This never loads a second copy of the trained weights from disk;
    keras.Model(inputs=..., outputs=...) below just exposes two
    additional *tensors* from the graph that's already loaded in memory.
    """

    def __init__(self):
        self._grad_model = None
        self._dense_kernel = None
        self._dense_bias = None
        self._build_error = None
        self._built_for = None  # id() of the model instance this was built for

    def _ensure_built(self, model):
        if self._grad_model is not None and self._built_for == id(model):
            return
        try:
            from tensorflow import keras

            augmentation = model.get_layer("fundus_augmentation")
            backbone = model.get_layer(BACKBONE_LAYER_NAME)
            gap = model.get_layer(GAP_LAYER_NAME)
            dense = model.get_layer(DENSE_LAYER_NAME)

            kernel, bias = dense.get_weights()  # read-only export of trained weights
            self._dense_kernel = kernel
            self._dense_bias = bias

            # Rebuild a small model by calling the SAME trained layers (same
            # weights, nothing retrained) on a fresh symbolic input, rather
            # than slicing `.output` off the already-built nested graph.
            # Slicing breaks in Keras 3 when a Functional model
            # (efficientnetb0) is nested as a layer inside another
            # Functional model — the connectivity trace back to the outer
            # input can be lost through the intervening augmentation layer.
            # Re-calling the layers avoids that entirely.
            input_shape = model.inputs[0].shape[1:]  # (224, 224, 3)
            fresh_input = keras.Input(shape=input_shape, name="gradcam_input")
            x = augmentation(fresh_input, training=False)  # no-op at inference; matches real prediction path
            feature_map = backbone(x, training=False)
            pooled = gap(feature_map)

            self._grad_model = keras.Model(inputs=fresh_input, outputs=[feature_map, pooled])
            self._built_for = id(model)
            self._build_error = None
        except Exception as e:  # noqa: BLE001 — surfaced via GradCAMResult, never raised
            self._grad_model = None
            self._build_error = str(e)

    def explain(
        self,
        image_array: np.ndarray,
        model,
        predicted_class: int,
        probabilities: dict,
    ) -> GradCAMResult:
        """image_array must be the SAME (1, 224, 224, 3) float32 [0, 255]
        tensor already used for the APTOS prediction for this request —
        not reprocessed, not resized differently, so the explanation
        corresponds to exactly the input the model actually saw."""
        t0 = time.perf_counter()
        self._ensure_built(model)
        if self._grad_model is None:
            return GradCAMResult(
                available=False,
                error=f"Grad-CAM target layers not found on this model: {self._build_error}",
            )

        try:
            import cv2
            import tensorflow as tf

            x = tf.convert_to_tensor(image_array)
            with tf.GradientTape() as tape:
                feature_map, pooled = self._grad_model(x, training=False)
                tape.watch(feature_map)
                logits = tf.matmul(pooled, self._dense_kernel) + self._dense_bias
                class_score = logits[:, predicted_class]

            grads = tape.gradient(class_score, feature_map)
            if grads is None:
                return GradCAMResult(available=False, error="Gradient computation returned None (graph not connected as expected).")

            grads = grads.numpy()[0]              # (H, W, C)
            feature_map = feature_map.numpy()[0]  # (H, W, C)

            if not np.isfinite(grads).all():
                return GradCAMResult(available=False, error="Gradient computation produced non-finite values.")

            weights = grads.mean(axis=(0, 1))                              # (C,) — GAP'd gradients = channel weights
            cam = np.tensordot(feature_map, weights, axes=([2], [0]))      # (H, W)
            cam = np.maximum(cam, 0.0)                                      # ReLU

            cam_max = float(cam.max())
            if cam_max <= 0.0 or not np.isfinite(cam_max):
                return GradCAMResult(available=False, error="Activation map has no positive signal for this class (max <= 0).")

            cam = cam / cam_max  # normalize to [0, 1]

            # Resize to the model's own input size (224x224) — the image
            # this heatmap was actually computed against, not an arbitrary
            # display resolution, so alignment is exact and unambiguous.
            target_h, target_w = image_array.shape[1], image_array.shape[2]
            cam_resized = cv2.resize(cam.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            cam_resized = np.clip(cam_resized, 0.0, 1.0)

            elapsed_ms = (time.perf_counter() - t0) * 1000
            return GradCAMResult(
                available=True,
                target_class=predicted_class,
                target_label=CLASS_LABELS[predicted_class],
                class_probability=float(probabilities.get(str(predicted_class), 0.0)),
                heatmap=cam_resized,
                heatmap_min=float(cam_resized.min()),
                heatmap_max=float(cam_resized.max()),
                heatmap_mean=float(cam_resized.mean()),
                processing_time_ms=round(elapsed_ms, 1),
            )
        except Exception as e:  # noqa: BLE001 — Grad-CAM must never crash screening
            return GradCAMResult(available=False, error=f"Grad-CAM generation failed: {e}")


_gradcam_singleton: GradCAMGenerator | None = None


def get_gradcam_generator() -> GradCAMGenerator:
    global _gradcam_singleton
    if _gradcam_singleton is None:
        _gradcam_singleton = GradCAMGenerator()
    return _gradcam_singleton
