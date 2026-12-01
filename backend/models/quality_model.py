"""Image quality assessment — INTEGRATED, but not through this class.

The real implementation is services/quality_service.py, which wraps the
standalone drishtix_iqa package (algorithmic computer vision — FOV,
focus, illumination, retinal-visibility scoring and a PASS / REVIEW /
RECAPTURE decision layer; no trained model). It is called from
ScreeningService as the first stage of the pipeline, before the
classifier.

This class is kept only as the adapter-contract placeholder it always
was, in case a future LEARNED quality model is trained and needs to
sit behind the same call shape as QualityAnalyzer.analyze() implied.
It is intentionally unused right now — do not wire it in without also
retiring or reconciling it with services/quality_service.py, to avoid
two competing quality verdicts for the same image.
"""


class QualityAnalyzer:
    def analyze(self, image_array):
        raise NotImplementedError(
            "No trained quality model exists. Algorithmic quality assessment "
            "is available via services/quality_service.py -> drishtix_iqa, "
            "not through this class. The APTOS EfficientNetB0 classifier is "
            "NOT an image-quality model and must not be used to claim "
            "focus/illumination/FOV assessment."
        )
