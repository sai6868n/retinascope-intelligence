"""ScreeningService.

Today's pipeline:
    image -> QualityService (deterministic CV gate)
          -> RECAPTURE_REQUIRED? stop, no model is run.
          -> PASS / REVIEW_RECOMMENDED
                 -> DRClassifier -> referral calculation
                 -> GradCAMService -> classifier attention for the predicted class
                 -> IDRiDSegmentationService -> lesion/optic-disc evidence
                 -> VesselSegmentationService -> vessel evidence (DRIVE)

The quality gate, the classifier, Grad-CAM and both segmentation services
are independent stages. A failure in any one of them never blocks the
others; none of their outputs change each other's. The enhanced image
produced by the quality/enhancement engine is for visualisation and
human review ONLY — the classifier, Grad-CAM, and both segmentation
models all continue to receive the untouched original image, exactly as
each was trained and validated. Grad-CAM explains the classifier's own
prediction and is never fed back into it or into any other model's
input.

Future pipeline (do not implement with fake data yet):
    ... -> AnatomyAnalyzer (fovea) -> EvidenceFuser -> Report

Each future stage has a stub interface in models/. When one is trained,
add a call to it here, guarded so its absence never blocks the paths
that already work.
"""
from __future__ import annotations

from models.aptos_classifier import (
    get_dr_classifier,
    MODEL_NAME,
    MODEL_VERSION,
    MODEL_STATUS,
)
from services.image_service import validate_and_preprocess, ImageValidationError
from services.idrid_segmentation_service import IDRiDSegmentationService
from services.vessel_segmentation_service import VesselSegmentationService
from services.quality_service import QualityService
from services.gradcam_service import GradCAMService
from models.idrid_segmentation import DEFAULT_THRESHOLD as SEGMENTATION_DEFAULT_THRESHOLD
from models.vessel_model import DEFAULT_THRESHOLD as VESSEL_DEFAULT_THRESHOLD


PENDING_MODULES = {
    "anatomy": {"status": "pending", "message": "Fovea localization not yet integrated. Optic disc is available via segmentation."},
    "evidenceFusion": {"status": "pending", "message": "Evidence fusion not yet implemented."},
}


class ScreeningService:
    def __init__(self):
        self.classifier = get_dr_classifier()
        self.segmentation_service = IDRiDSegmentationService()
        self.vessel_service = VesselSegmentationService()
        self.quality_service = QualityService()
        self.gradcam_service = GradCAMService()

    def run(
        self,
        file_bytes: bytes,
        content_type: str | None,
        segmentation_threshold: float = SEGMENTATION_DEFAULT_THRESHOLD,
        vessel_threshold: float = VESSEL_DEFAULT_THRESHOLD,
    ) -> dict:
        try:
            image_array = validate_and_preprocess(file_bytes, content_type)
        except ImageValidationError as e:
            return {"success": False, "error": str(e)}

        # --- Stage 1: quality gate -----------------------------------
        # Runs before any model. On RECAPTURE_REQUIRED, this is the entire
        # response: reasons + guidance, no grade, no lesion map, no
        # referral decision — deliberately, per the project's clinical
        # safety principle that an ungradable image must be a terminal
        # outcome, not a low-confidence prediction.
        quality_result = self.quality_service.run(file_bytes)

        if not quality_result.get("success"):
            # The quality engine itself failed unexpectedly (not a quality
            # verdict — an engineering error). Degrade the same way a
            # segmentation failure degrades: report it, don't fake it,
            # don't let it block the classifier that already works.
            quality_payload = None
            quality_error = quality_result.get("error", "Quality assessment failed.")
            recapture_required = False
        else:
            quality_payload = quality_result["quality"]
            quality_error = None
            recapture_required = quality_result["status"] == "RECAPTURE_REQUIRED"

        if recapture_required:
            return {
                "success": True,
                "quality": quality_payload,
                "downstreamReady": False,
                "prediction": None,
                "segmentation": None,
                "vessels": None,
                "model": {"name": MODEL_NAME, "version": MODEL_VERSION, "status": MODEL_STATUS},
                "pending": PENDING_MODULES,
                "note": "Image quality is below the threshold for reliable AI screening. "
                        "DR classification and segmentation were not run — see quality.recapture "
                        "for reasons and guidance, then recapture the image.",
            }

        # --- Stage 2: DR classification -------------------------------
        if not self.classifier.is_loaded:
            return {
                "success": False,
                "error": "DR classification model is not available. "
                         f"({self.classifier.load_error or 'not loaded'})",
            }

        try:
            result = self.classifier.predict(image_array)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": f"Inference failed: {e}"}

        response = {
            "success": True,
            "quality": quality_payload,
            "downstreamReady": True,
            "prediction": {
                "grade": result.grade,
                "label": result.label,
                "probabilities": result.probabilities,
                "referableProbability": result.referable_probability,
                "referable": result.referable,
                "threshold": result.threshold,
            },
            "model": {
                "name": MODEL_NAME,
                "version": MODEL_VERSION,
                "status": MODEL_STATUS,
            },
            "inferenceTimeMs": result.inference_time_ms,
            "pending": PENDING_MODULES,
        }
        if quality_error:
            response["qualityError"] = quality_error

        # --- Stage 2b: Grad-CAM explanation of the predicted class -------
        # Reuses the SAME image_array already used for prediction (no
        # reprocessing) and the SAME loaded model instance (no second copy
        # loaded from disk). Additive: a failure here never blocks the DR
        # result above, and is reported via gradcam.error rather than faked.
        try:
            gradcam_result = self.gradcam_service.run(
                image_array, self.classifier.get_model(), result.grade, result.probabilities
            )
        except Exception as e:  # noqa: BLE001
            gradcam_result = {"available": False, "error": f"Grad-CAM generation failed: {e}"}
        response["gradcam"] = gradcam_result

        # --- Stage 3: lesion/anatomy segmentation ----------------------
        # Runs on the original file bytes (its own preprocessing is
        # 768x768 / [0,1], entirely different from both the classifier's
        # and the quality engine's) and is additive — a failure here is
        # reported, never faked, and never blocks the DR result above.
        seg_result = self.segmentation_service.run(file_bytes, threshold=segmentation_threshold)
        if seg_result.get("success"):
            response["segmentation"] = seg_result["segmentation"]
            response["segmentationInferenceTimeMs"] = seg_result["segmentationInferenceTimeMs"]
        else:
            response["segmentation"] = None
            response["segmentationError"] = seg_result.get("error", "Segmentation failed.")

        # --- Stage 4: vessel segmentation --------------------------------
        # Its own preprocessing (512x512, raw [0,255] -- different from both
        # the classifier's and IDRiD's) and its own model. Additive — a
        # failure here is reported, never faked, and never blocks anything
        # computed above.
        vessel_result = self.vessel_service.run(file_bytes, threshold=vessel_threshold)
        if vessel_result.get("success"):
            response["vessels"] = vessel_result["vessels"]
            response["vesselsInferenceTimeMs"] = vessel_result["vesselsInferenceTimeMs"]
        else:
            response["vessels"] = None
            response["vesselsError"] = vessel_result.get("error", "Vessel segmentation failed.")

        return response
