"""Report generation — NOT YET IMPLEMENTED beyond returning the raw
screening result. A real "Screening Report" (per the original architecture
doc) needs clinical features, lesion evidence, and Grad-CAM, none of which
exist yet. Kept as a stub so screening_service has somewhere to hand off
to once those pieces land, instead of building report logic twice.
"""


class ReportService:
    def generate(self, screening_result: dict):
        raise NotImplementedError(
            "Full report generation requires clinical features, lesion "
            "evidence, and Grad-CAM, which are not yet integrated. Use the "
            "raw /api/screen response for now."
        )
