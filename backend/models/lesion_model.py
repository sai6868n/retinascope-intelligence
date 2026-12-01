"""Microaneurysm / hemorrhage / exudate detection — NOT YET TRAINED.
Interface stub for future IDRiD-trained models."""


class LesionAnalyzer:
    def analyze(self, image_array, lesion_type: str):
        raise NotImplementedError(f"{lesion_type} detection model not yet integrated.")
