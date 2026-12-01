"""Turns raw (768,768) probability maps into base64 PNG overlays the
frontend can drop straight into an <img> tag. Inference logic never runs
in the frontend — this is the "visualization-ready" step happening
server-side, per the integration spec.

Overlays are composited on a resized copy of the ORIGINAL uploaded image
(not a placeholder), at DISPLAY_SIZE, so this only ever visualizes real
model output.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

DISPLAY_SIZE = (512, 512)  # smaller than the 768 model canvas, just for transmission/display

# Distinct, muted hues per class — flat single-color overlays, not a
# gradient, consistent with the rest of the app's clinical palette.
CHANNEL_COLORS = {
    "microaneurysms": (217, 164, 65),   # amber
    "haemorrhages": (193, 68, 58),      # red / rust
    "hardExudates": (232, 115, 74),     # coral
    "softExudates": (181, 86, 110),     # dusty rose
    "opticDisc": (79, 184, 196),        # cyan
}

VESSEL_COLOR = (94, 133, 214)  # muted cobalt blue -- distinct from every lesion/anatomy color above


def _to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_base_image(original_rgb: Image.Image) -> str:
    """The plain resized original, used as the 'Original' evidence layer."""
    resized = original_rgb.resize(DISPLAY_SIZE, resample=Image.BILINEAR)
    return _to_data_uri(resized)


def render_vessel_overlay(original_rgb: Image.Image, prob_map: np.ndarray, threshold: float) -> str:
    """Same flat-color, thresholded-binary style as render_channel_overlay,
    but its own function since vessels aren't one of the IDRiD CHANNEL_COLORS
    classes -- a distinct model, a distinct color, kept explicit rather than
    folding vessels into the IDRiD channel dict."""
    color = VESSEL_COLOR
    binary = (prob_map >= threshold).astype(np.uint8) * 255
    mask_img = Image.fromarray(binary, mode="L").resize(DISPLAY_SIZE, resample=Image.NEAREST)
    mask_arr = np.array(mask_img)

    base = original_rgb.resize(DISPLAY_SIZE, resample=Image.BILINEAR).convert("RGBA")
    overlay = np.zeros((*DISPLAY_SIZE[::-1], 4), dtype=np.uint8)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    overlay[..., 3] = (mask_arr > 0).astype(np.uint8) * 165

    composited = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    return _to_data_uri(composited)


def render_channel_overlay(original_rgb: Image.Image, prob_map: np.ndarray, channel: str, threshold: float) -> str:
    """Single-channel translucent overlay on top of the original image."""
    base = original_rgb.resize(DISPLAY_SIZE, resample=Image.BILINEAR).convert("RGBA")

    mask_img = Image.fromarray((prob_map >= threshold).astype(np.uint8) * 255, mode="L")
    mask_img = mask_img.resize(DISPLAY_SIZE, resample=Image.NEAREST)
    mask_arr = np.array(mask_img)

    color = CHANNEL_COLORS[channel]
    overlay = np.zeros((*DISPLAY_SIZE[::-1], 4), dtype=np.uint8)
    overlay[..., 0] = color[0]
    overlay[..., 1] = color[1]
    overlay[..., 2] = color[2]
    overlay[..., 3] = (mask_arr > 0).astype(np.uint8) * 165  # translucent

    composited = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    return _to_data_uri(composited)


def render_combined_overlay(original_rgb: Image.Image, probability_maps: dict, threshold: float) -> str:
    """All four lesion classes overlaid together, plus the optic disc as an
    outline only (filling it would obscure lesion evidence). Draw order:
    largest/most common lesion first, smallest/rarest last, so rare
    findings stay visible on top."""
    base = original_rgb.resize(DISPLAY_SIZE, resample=Image.BILINEAR).convert("RGBA")
    composited = base

    draw_order = ["hardExudates", "haemorrhages", "softExudates", "microaneurysms"]
    for channel in draw_order:
        mask_img = Image.fromarray((probability_maps[channel] >= threshold).astype(np.uint8) * 255, mode="L")
        mask_img = mask_img.resize(DISPLAY_SIZE, resample=Image.NEAREST)
        mask_arr = np.array(mask_img)
        if not mask_arr.any():
            continue
        color = CHANNEL_COLORS[channel]
        overlay = np.zeros((*DISPLAY_SIZE[::-1], 4), dtype=np.uint8)
        overlay[..., 0] = color[0]
        overlay[..., 1] = color[1]
        overlay[..., 2] = color[2]
        overlay[..., 3] = (mask_arr > 0).astype(np.uint8) * 150
        composited = Image.alpha_composite(composited, Image.fromarray(overlay, mode="RGBA"))

    # Optic disc as an outline (erode-and-subtract to get a ring, cheap edge approx)
    disc_binary = (probability_maps["opticDisc"] >= threshold).astype(np.uint8) * 255
    disc_img = Image.fromarray(disc_binary, mode="L").resize(DISPLAY_SIZE, resample=Image.NEAREST)
    disc_arr = np.array(disc_img) > 0
    if disc_arr.any():
        shifted = np.roll(np.roll(disc_arr, 2, axis=0), 2, axis=1)
        ring = disc_arr & ~shifted
        color = CHANNEL_COLORS["opticDisc"]
        overlay = np.zeros((*DISPLAY_SIZE[::-1], 4), dtype=np.uint8)
        overlay[..., 0] = color[0]
        overlay[..., 1] = color[1]
        overlay[..., 2] = color[2]
        overlay[..., 3] = ring.astype(np.uint8) * 255
        composited = Image.alpha_composite(composited, Image.fromarray(overlay, mode="RGBA"))

    return _to_data_uri(composited)


# ---------------------------------------------------------------------------
# Grad-CAM (continuous attention heatmap — distinct from the flat-color
# thresholded lesion overlays above, so it gets its own colormap-based
# rendering rather than reusing CHANNEL_COLORS).
# ---------------------------------------------------------------------------

_GRADCAM_CV2_COLORMAPS = {"JET": "COLORMAP_JET", "INFERNO": "COLORMAP_INFERNO", "TURBO": "COLORMAP_TURBO"}


def render_gradcam_heatmap(heatmap: np.ndarray, colormap: str, display_size: tuple) -> str:
    """The raw colorized heatmap alone (no original image underneath) —
    useful as its own evidence layer, separate from the overlay."""
    import cv2

    colormap_id = getattr(cv2, _GRADCAM_CV2_COLORMAPS.get(colormap, "COLORMAP_JET"))
    heat_u8 = (np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_u8, colormap_id)
    colored_rgb = colored_bgr[:, :, ::-1]
    img = Image.fromarray(colored_rgb, mode="RGB").resize(display_size, resample=Image.BILINEAR)
    return _to_data_uri(img)


def render_gradcam_overlay(original_rgb: Image.Image, heatmap: np.ndarray, alpha: float, colormap: str, display_size: tuple) -> str:
    """Original fundus + translucent Grad-CAM heatmap. `original_rgb` should
    already be the exact image the model saw (e.g. the 224x224 crop built
    from the same array used for prediction) so the overlay aligns with
    what actually drove the classifier's output — not a re-fetched/re-sized
    copy of the raw upload, which could subtly misalign.

    Low-activation regions fade toward transparent (alpha scaled by the
    heatmap value itself, capped at `alpha`) so the underlying retina stays
    visible everywhere except where attention is genuinely concentrated —
    per the "don't cover the retina" requirement.
    """
    import cv2

    base = original_rgb.resize(display_size, resample=Image.BILINEAR).convert("RGBA")

    heat_resized = cv2.resize(heatmap.astype(np.float32), display_size, interpolation=cv2.INTER_LINEAR)
    heat_resized = np.clip(heat_resized, 0.0, 1.0)

    colormap_id = getattr(cv2, _GRADCAM_CV2_COLORMAPS.get(colormap, "COLORMAP_JET"))
    heat_u8 = (heat_resized * 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_u8, colormap_id)
    colored_rgb = colored_bgr[:, :, ::-1]

    overlay = np.zeros((*display_size[::-1], 4), dtype=np.uint8)
    overlay[..., :3] = colored_rgb
    overlay[..., 3] = (heat_resized * alpha * 255).astype(np.uint8)  # per-pixel alpha, scaled by activation strength

    composited = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    return _to_data_uri(composited)
