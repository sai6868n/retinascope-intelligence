"""
Deterministic unit tests for the quality engine.

Written with stdlib unittest so they run with either `python -m unittest` or
`pytest`, with no extra dependency. Every fixture is generated from a fixed
seed, so results are reproducible and no dataset is required.
"""

from __future__ import annotations

import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from drishtix_iqa.scripts.synthetic import degrade, make_synthetic_fundus
from drishtix_iqa.services.artifacts import assess_artifacts
from drishtix_iqa.services.config_loader import (
    ConfigError, quality_config, reload_configs, validate_configs,
)
from drishtix_iqa.services.decision import PASS, RECAPTURE, REVIEW, decide
from drishtix_iqa.services.focus import assess_focus, estimate_noise_sigma
from drishtix_iqa.services.fov import detect_fov
from drishtix_iqa.services.illumination import assess_illumination
from drishtix_iqa.services.image_io import ImageLoadError, load_image
from drishtix_iqa.services.image_quality_service import assess_fundus_quality
from drishtix_iqa.services.scoring import (
    band_score, log_ramp_score, penalty, ramp_score, weighted_score,
)
from drishtix_iqa.services.visibility import assess_visibility


def encode(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


class TestConfig(unittest.TestCase):
    def test_configs_are_valid(self):
        reload_configs()
        validate_configs()

    def test_weights_sum_to_one(self):
        weights = quality_config()["weights"]
        total = sum(v for k, v in weights.items() if not k.startswith("_"))
        self.assertAlmostEqual(total, 1.0, places=6)


class TestScoringPrimitives(unittest.TestCase):
    def test_ramp_clamps_at_both_ends(self):
        self.assertEqual(ramp_score(0, 10, 100), 0.0)
        self.assertEqual(ramp_score(1000, 10, 100), 100.0)
        self.assertAlmostEqual(ramp_score(55, 10, 100), 50.0, places=4)

    def test_ramp_handles_inverted_anchors(self):
        # Lower is better: value at the "poor" end scores 0.
        self.assertEqual(ramp_score(1.0, 1.0, 0.1), 0.0)
        self.assertEqual(ramp_score(0.05, 1.0, 0.1), 100.0)

    def test_log_ramp_is_monotonic(self):
        values = [1, 10, 50, 200, 1000]
        scores = [log_ramp_score(v, 15, 180) for v in values]
        self.assertEqual(scores, sorted(scores))

    def test_band_score_penalises_both_directions(self):
        self.assertEqual(band_score(120, 85, 165, 40, 215), 100.0)
        self.assertEqual(band_score(40, 85, 165, 40, 215), 0.0)
        self.assertEqual(band_score(215, 85, 165, 40, 215), 0.0)

    def test_penalty_is_one_within_allowance(self):
        self.assertEqual(penalty(1.0, 5.0), 1.0)
        self.assertEqual(penalty(100.0, 5.0, zero_at=20.0), 0.0)

    def test_weighted_score_renormalises_missing_keys(self):
        result = weighted_score({"a": 100.0}, {"a": 0.5, "b": 0.5})
        self.assertAlmostEqual(result, 100.0, places=6)

    def test_scores_never_leave_range(self):
        for value in (-1e9, -1, 0, 1e9, float("nan"), float("inf")):
            self.assertGreaterEqual(ramp_score(value, 10, 100), 0.0)
            self.assertLessEqual(ramp_score(value, 10, 100), 100.0)


class TestFOVDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_synthetic_fundus(512, seed=1)
        cls.loaded = load_image(data=encode(cls.img))

    def test_detects_circular_fov(self):
        result = detect_fov(self.loaded.working_rgb)
        self.assertTrue(result.detected)
        self.assertGreater(result.coverage_percent, 50.0)
        self.assertLess(result.coverage_percent, 85.0)
        self.assertGreater(result.completeness, 0.9)

    def test_mask_excludes_background(self):
        result = detect_fov(self.loaded.working_rgb)
        corner = result.mask[0:8, 0:8]
        self.assertEqual(int(corner.sum()), 0)

    def test_eroded_mask_is_strictly_smaller(self):
        result = detect_fov(self.loaded.working_rgb)
        self.assertLess(
            np.count_nonzero(result.eroded_mask), np.count_nonzero(result.mask)
        )

    def test_truncated_fov_lowers_completeness(self):
        cropped = degrade(self.img, "cropped_fov")
        loaded = load_image(data=encode(cropped))
        result = detect_fov(loaded.working_rgb)
        self.assertLess(result.completeness, 0.8)

    def test_falls_back_on_uniform_image(self):
        flat = np.full((256, 256, 3), 140, np.uint8)
        loaded = load_image(data=encode(flat))
        result = detect_fov(loaded.working_rgb)
        # Whole frame becomes the ROI rather than crashing or returning nothing.
        self.assertGreater(result.coverage_percent, 95.0)


class TestFocus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_synthetic_fundus(512, seed=2)

    def _focus(self, image):
        loaded = load_image(data=encode(image))
        fov = detect_fov(loaded.working_rgb)
        return assess_focus(loaded.working_rgb, fov.eroded_mask)

    def test_blur_monotonically_reduces_focus_score(self):
        scores = [
            self._focus(degrade(self.img, c)).score
            for c in ("original", "mild_blur", "moderate_blur", "severe_blur")
        ]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_blur_reduces_both_raw_metrics(self):
        sharp = self._focus(self.img)
        blurred = self._focus(degrade(self.img, "severe_blur"))
        self.assertLess(blurred.laplacian_variance, sharp.laplacian_variance)
        self.assertLess(blurred.gradient_energy, sharp.gradient_energy)

    def test_noise_does_not_inflate_focus_above_clean(self):
        # The regression this guards: an unfiltered Laplacian variance made the
        # noisy image score higher than the clean one.
        clean = self._focus(self.img)
        noisy = self._focus(degrade(self.img, "noisy", rng_seed=3))
        self.assertLessEqual(noisy.score, clean.score)

    def test_noise_sigma_tracks_added_noise(self):
        loaded_clean = load_image(data=encode(self.img))
        fov = detect_fov(loaded_clean.working_rgb)
        mask = fov.eroded_mask > 0
        clean_sigma = estimate_noise_sigma(loaded_clean.working_rgb[:, :, 1], mask)

        noisy = degrade(self.img, "noisy", rng_seed=3)
        loaded_noisy = load_image(data=encode(noisy))
        noisy_sigma = estimate_noise_sigma(loaded_noisy.working_rgb[:, :, 1], mask)

        self.assertLess(clean_sigma, 5.0)
        self.assertGreater(noisy_sigma, 10.0)

    def test_empty_mask_returns_zero(self):
        loaded = load_image(data=encode(self.img))
        empty = np.zeros(loaded.working_rgb.shape[:2], np.uint8)
        self.assertEqual(assess_focus(loaded.working_rgb, empty).score, 0.0)


class TestIllumination(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_synthetic_fundus(512, seed=3)

    def _illum(self, image):
        loaded = load_image(data=encode(image))
        fov = detect_fov(loaded.working_rgb)
        return assess_illumination(loaded.working_rgb, fov.eroded_mask)

    def test_darkening_reduces_mean_and_score(self):
        base = self._illum(self.img)
        dark = self._illum(degrade(self.img, "darkened"))
        self.assertLess(dark.mean_intensity, base.mean_intensity)
        self.assertLess(dark.score, base.score)

    def test_overexposure_raises_mean_and_reduces_score(self):
        base = self._illum(self.img)
        bright = self._illum(degrade(self.img, "overexposed"))
        self.assertGreater(bright.mean_intensity, base.mean_intensity)
        self.assertLess(bright.score, base.score)

    def test_uneven_illumination_reduces_uniformity(self):
        base = self._illum(self.img)
        uneven = self._illum(degrade(self.img, "uneven_illumination"))
        self.assertLess(uneven.uniformity, base.uniformity)

    def test_background_excluded_from_mean(self):
        # If the black surround leaked in, the mean would be far lower.
        result = self._illum(self.img)
        self.assertGreater(result.mean_intensity, 50.0)


class TestVisibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_synthetic_fundus(512, seed=4)

    def _vis(self, image):
        loaded = load_image(data=encode(image))
        fov = detect_fov(loaded.working_rgb)
        return assess_visibility(loaded.working_rgb, fov.eroded_mask)

    def test_low_contrast_reduces_visibility(self):
        base = self._vis(self.img)
        flat = self._vis(degrade(self.img, "low_contrast"))
        self.assertLess(flat.score, base.score)
        self.assertLess(flat.global_contrast, base.global_contrast)
        self.assertLess(flat.entropy, base.entropy)

    def test_scores_within_range(self):
        result = self._vis(self.img)
        self.assertGreaterEqual(result.score, 0.0)
        self.assertLessEqual(result.score, 100.0)


class TestArtifacts(unittest.TestCase):
    def test_overexposure_raises_warning(self):
        img = degrade(make_synthetic_fundus(512, seed=5), "overexposed")
        loaded = load_image(data=encode(img))
        fov = detect_fov(loaded.working_rgb)
        result = assess_artifacts(loaded.working_rgb, fov.eroded_mask)
        self.assertTrue(any("overexposure" in w.lower() for w in result.warnings))

    def test_clean_image_has_few_warnings(self):
        img = make_synthetic_fundus(512, seed=5)
        loaded = load_image(data=encode(img))
        fov = detect_fov(loaded.working_rgb)
        result = assess_artifacts(loaded.working_rgb, fov.eroded_mask)
        self.assertLessEqual(len(result.warnings), 1)


class TestDecisionLayer(unittest.TestCase):
    GOOD_METRICS = {
        "fov": {"coverage_percent": 65.0, "completeness": 0.97, "detected": True},
        "illumination": {"mean_intensity": 120.0, "dark_pixel_percent": 2.0,
                         "bright_pixel_percent": 0.5, "uniformity": 0.9},
        "focus": {"noise_sigma": 0.5},
        "visibility": {"valid_pixel_percent": 98.0},
    }
    GOOD_SCORES = {"focus": 88.0, "illumination": 85.0, "fov": 95.0,
                   "retinal_visibility": 84.0}

    def test_good_image_passes(self):
        result = decide(self.GOOD_SCORES, 88.0, self.GOOD_METRICS)
        self.assertEqual(result.status, PASS)
        self.assertTrue(result.downstream_ready)
        self.assertEqual(result.critical_issues, [])

    def test_single_slightly_low_metric_does_not_reject(self):
        scores = dict(self.GOOD_SCORES, illumination=62.0)
        result = decide(scores, 80.0, self.GOOD_METRICS)
        self.assertNotEqual(result.status, RECAPTURE)

    def test_severe_blur_triggers_recapture(self):
        scores = dict(self.GOOD_SCORES, focus=12.0)
        result = decide(scores, 70.0, self.GOOD_METRICS)
        self.assertEqual(result.status, RECAPTURE)
        self.assertIn("SEVERE_BLUR", result.critical_issues)
        self.assertFalse(result.downstream_ready)

    def test_insufficient_fov_triggers_recapture(self):
        metrics = {**self.GOOD_METRICS,
                   "fov": {"coverage_percent": 6.0, "completeness": 0.9, "detected": True}}
        result = decide(self.GOOD_SCORES, 80.0, metrics)
        self.assertEqual(result.status, RECAPTURE)
        self.assertIn("INSUFFICIENT_FOV", result.critical_issues)

    def test_truncated_fov_triggers_recapture(self):
        metrics = {**self.GOOD_METRICS,
                   "fov": {"coverage_percent": 65.0, "completeness": 0.40, "detected": True}}
        result = decide(self.GOOD_SCORES, 80.0, metrics)
        self.assertEqual(result.status, RECAPTURE)
        self.assertIn("TRUNCATED_FOV", result.critical_issues)

    def test_severe_noise_triggers_recapture(self):
        metrics = {**self.GOOD_METRICS, "focus": {"noise_sigma": 40.0}}
        result = decide(self.GOOD_SCORES, 80.0, metrics)
        self.assertEqual(result.status, RECAPTURE)
        self.assertIn("EXCESSIVE_NOISE", result.critical_issues)

    def test_uneven_illumination_flags_review(self):
        metrics = {**self.GOOD_METRICS,
                   "illumination": {**self.GOOD_METRICS["illumination"], "uniformity": 0.3}}
        result = decide(self.GOOD_SCORES, 80.0, metrics)
        self.assertEqual(result.status, REVIEW)
        self.assertIn("UNEVEN_ILLUMINATION", result.review_flags)
        self.assertTrue(result.downstream_ready)

    def test_reasons_are_never_vague(self):
        scores = dict(self.GOOD_SCORES, focus=12.0)
        result = decide(scores, 40.0, self.GOOD_METRICS)
        self.assertTrue(result.reasons)
        for reason in result.reasons:
            self.assertNotEqual(reason.strip().lower(), "quality score too low.")
            self.assertGreater(len(reason), 20)

    def test_recapture_always_has_guidance(self):
        scores = dict(self.GOOD_SCORES, focus=5.0)
        result = decide(scores, 30.0, self.GOOD_METRICS)
        self.assertEqual(result.status, RECAPTURE)
        self.assertTrue(result.guidance)

    def test_pass_has_no_guidance(self):
        result = decide(self.GOOD_SCORES, 88.0, self.GOOD_METRICS)
        self.assertEqual(result.guidance, [])


class TestEndToEndQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_synthetic_fundus(768, seed=6)

    def test_clean_image_passes(self):
        result = assess_fundus_quality(image_bytes=encode(self.img))
        self.assertEqual(result.status, PASS)
        self.assertGreater(result.overall_score, 65.0)
        self.assertTrue(result.downstream_ready)

    def test_severe_blur_requires_recapture(self):
        result = assess_fundus_quality(
            image_bytes=encode(degrade(self.img, "severe_blur"))
        )
        self.assertEqual(result.status, RECAPTURE)
        self.assertFalse(result.downstream_ready)

    def test_darkened_requires_recapture(self):
        result = assess_fundus_quality(image_bytes=encode(degrade(self.img, "darkened")))
        self.assertEqual(result.status, RECAPTURE)

    def test_noisy_image_does_not_outscore_clean(self):
        clean = assess_fundus_quality(image_bytes=encode(self.img))
        noisy = assess_fundus_quality(
            image_bytes=encode(degrade(self.img, "noisy", rng_seed=11))
        )
        self.assertLessEqual(noisy.overall_score, clean.overall_score)
        self.assertEqual(noisy.status, RECAPTURE)

    def test_result_is_deterministic(self):
        data = encode(self.img)
        a = assess_fundus_quality(image_bytes=data)
        b = assess_fundus_quality(image_bytes=data)
        self.assertAlmostEqual(a.overall_score, b.overall_score, places=9)
        self.assertEqual(a.status, b.status)

    def test_original_array_is_not_modified(self):
        data = encode(self.img)
        result = assess_fundus_quality(image_bytes=data)
        reference = load_image(data=data)
        self.assertTrue(np.array_equal(result.image.rgb, reference.rgb))

    def test_serialised_payload_has_required_keys(self):
        payload = assess_fundus_quality(image_bytes=encode(self.img)).to_dict()
        self.assertIn("overallScore", payload["quality"])
        self.assertIn("status", payload["quality"])
        for dimension in ("focus", "illumination", "fov", "retinalVisibility", "artifacts"):
            self.assertIn(dimension, payload["quality"])
        self.assertIn("required", payload["recapture"])
        self.assertIn("processingTimeMs", payload)
        self.assertIn("downstreamReady", payload)

    def test_no_score_outside_range(self):
        for condition in ("original", "severe_blur", "darkened", "overexposed",
                          "low_contrast", "noisy", "cropped_fov"):
            result = assess_fundus_quality(
                image_bytes=encode(degrade(self.img, condition, rng_seed=2))
            )
            for name, score in result.dimension_scores.items():
                self.assertGreaterEqual(score, 0.0, f"{condition}/{name}")
                self.assertLessEqual(score, 100.0, f"{condition}/{name}")
            self.assertGreaterEqual(result.overall_score, 0.0)
            self.assertLessEqual(result.overall_score, 100.0)


class TestInvalidInput(unittest.TestCase):
    def test_missing_file(self):
        with self.assertRaises(ImageLoadError) as ctx:
            load_image(path="/nonexistent/path/to/image.png")
        self.assertEqual(ctx.exception.code, "MISSING_FILE")

    def test_empty_bytes(self):
        with self.assertRaises(ImageLoadError) as ctx:
            load_image(data=b"")
        self.assertEqual(ctx.exception.code, "EMPTY_FILE")

    def test_corrupt_bytes(self):
        with self.assertRaises(ImageLoadError):
            load_image(data=b"this is definitely not an image file")

    def test_truncated_png(self):
        data = encode(make_synthetic_fundus(256, seed=7))
        with self.assertRaises(ImageLoadError):
            load_image(data=data[: len(data) // 3])

    def test_tiny_image_rejected(self):
        tiny = np.full((16, 16, 3), 128, np.uint8)
        with self.assertRaises(ImageLoadError) as ctx:
            load_image(data=encode(tiny))
        self.assertEqual(ctx.exception.code, "IMAGE_TOO_SMALL")

    def test_extreme_aspect_ratio_rejected(self):
        strip = np.full((80, 900, 3), 128, np.uint8)
        with self.assertRaises(ImageLoadError) as ctx:
            load_image(data=encode(strip))
        self.assertEqual(ctx.exception.code, "UNUSUAL_ASPECT_RATIO")

    def test_grayscale_is_converted_to_rgb(self):
        gray = np.full((256, 256), 120, np.uint8)
        ok, buf = cv2.imencode(".png", gray)
        self.assertTrue(ok)
        loaded = load_image(data=buf.tobytes())
        self.assertEqual(loaded.channels, 3)

    def test_all_black_image_does_not_crash(self):
        black = np.zeros((256, 256, 3), np.uint8)
        result = assess_fundus_quality(image_bytes=encode(black))
        self.assertEqual(result.status, RECAPTURE)

    def test_all_white_image_does_not_crash(self):
        white = np.full((256, 256, 3), 255, np.uint8)
        result = assess_fundus_quality(image_bytes=encode(white))
        self.assertEqual(result.status, RECAPTURE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
