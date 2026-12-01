"""Evidence fusion — NOT YET IMPLEMENTED.

Will combine DR prediction + clinical features + lesion evidence +
Grad-CAM once those upstream modules exist. Do not synthesize a fusion
score from only the DR classifier — that would misrepresent single-model
output as multi-evidence reasoning.
"""


class EvidenceFuser:
    def fuse(self, dr_result, features=None, lesions=None, grad_cam=None):
        raise NotImplementedError("Evidence fusion not yet implemented — only DR classification is available.")
