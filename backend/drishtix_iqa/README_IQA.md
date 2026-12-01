# DrishtiX AI — Image Quality Assessment & Enhancement Module

**Phase 1 backend module. Standalone. Not yet wired into the DrishtiX UI.**

Algorithmic fundus image quality assessment and enhancement for AI-assisted
diabetic retinopathy screening.

> This is a **technical image-quality assessment**, not a clinically validated
> quality classifier. All thresholds are initial engineering values requiring
> further validation. The wider DrishtiX system remains an AI-assisted
> screening tool — **ophthalmologist confirmation is required.**

---

## 1. Purpose

Sit in front of the existing APTOS / IDRiD / DRIVE models as a gate:

```
FUNDUS IMAGE
     │
     ▼
QUALITY ENGINE ──── RECAPTURE_REQUIRED ──▶ reasons + guidance, stop
     │
     ▼ PASS / REVIEW_RECOMMENDED
ENHANCEMENT ENGINE
     │
     ├── ORIGINAL  ──▶ APTOS / IDRiD / DRIVE (own preprocessing)
     └── ENHANCED  ──▶ visualisation, human review
```

An ungradable image produces a *terminal* outcome. No grade, no lesion map, no
Grad-CAM, no referral decision. That gate is the most clinically defensible
thing in the system, and it is what separates DrishtiX from a classifier with a
UI bolted on.

Outputs are explainable by construction: never a bare `Quality = 82`, always the
four dimension scores, the raw metrics behind them, the thresholds they were
compared against, the specific reasons, and actionable recapture guidance.

---

## 2. Architecture

```
drishtix_iqa/
├── config/
│   ├── quality_config.json          all quality thresholds + weights
│   └── enhancement_config.json      all enhancement parameters
├── services/
│   ├── config_loader.py             cached config access + startup validation
│   ├── image_io.py                  safe decode, RGB normalisation, working copy
│   ├── scoring.py                   ramp / log-ramp / band / penalty primitives
│   ├── fov.py                       FOV detection + FOV score
│   ├── focus.py                     sharpness + noise estimation
│   ├── illumination.py              exposure, dynamic range, uniformity
│   ├── visibility.py                contrast, entropy, texture, valid pixels
│   ├── artifacts.py                 clipping / saturation warnings
│   ├── decision.py                  rule-based PASS / REVIEW / RECAPTURE
│   ├── image_quality_service.py     orchestrates the quality assessment
│   ├── image_enhancement_service.py CLAHE → illum. norm → denoise
│   ├── pipeline.py                  gated quality_then_enhance contract
│   ├── output_manager.py            request-scoped output files + URLs
│   └── debug_viz.py                 developer debug panels
├── routes/
│   ├── quality.py                   3 endpoints + config introspection
│   └── _common.py                   upload validation, structured errors
├── scripts/
│   ├── quality_pipeline.py          CLI
│   ├── calibrate_quality.py         focus threshold calibration
│   ├── stress_test_quality.py       synthetic degradation stress test
│   ├── compare_enhancement.py       per-stage technical metrics
│   └── synthetic.py                 phantom generation + degradations
├── tests/test_quality.py            54 deterministic tests
├── app.py                           standalone Swagger dev server
└── sample_data/                     3 synthetic fundus phantoms
```

Design rules held throughout:

- **No threshold outside `config/`.** Not one magic constant in the Python.
- **No learned model anywhere.** Deterministic CV only.
- **No fake precision.** Every number has a defined calculation. No random or
  placeholder scores exist in this module.
- **No model coupling.** This module never imports, calls or references APTOS,
  IDRiD, DRIVE, Grad-CAM or evidence fusion.
- **The original array is never mutated.** Every stage works on copies.

### Working resolution

Quality metrics run at a fixed working resolution (long side 1024). This
matters more than it looks: Laplacian variance scales with resolution, so
without a fixed working size the same retina photographed at 2048px and 4288px
would produce different focus scores and no threshold could be stable. The
original is preserved untouched at full resolution for downstream use.

---

## 3. Quality metrics

Four dimensions, each scored 0–100 and combined with configurable weights.

| Dimension | Weight | What it answers |
|---|---|---|
| Focus | 0.32 | Are fine structures resolvable? |
| Retinal visibility | 0.26 | Can structure be seen in the retina that is in frame? |
| Illumination | 0.24 | Is the retina correctly and evenly lit? |
| Field of view | 0.18 | Is enough of the retinal disc in frame? |

Focus and visibility carry the most weight because they most directly limit
whether lesions are resolvable at all.

All four are computed **inside the eroded FOV only**. Measuring over the black
surround produces numbers that look fine while describing nothing.

---

## 4. FOV detection

```
RGB → max across channels → Gaussian blur → Otsu threshold (clamped)
    → morphological open + close → connected components → largest region
    → hole filling → FOV mask → erosion → metric ROI
```

Choices worth explaining:

- **Max across channels**, not luminance. A strongly red-dominant retina stays
  bright in at least one channel; true background stays dark in all three.
- **Otsu, clamped into a plausible band** with a fixed fallback. Otsu adapts to
  exposure, but on a pre-cropped fundus with no dark surround it will happily
  split the retina itself. The clamp catches that.
- **Erosion before metrics.** The retinal rim is a near-step edge from black to
  bright. Left in, it dominates every derivative statistic and makes every
  image look perfectly sharp. This single step is the difference between a
  focus metric that works and one that does not.

Two metrics come out:

- `coverage_percent` = FOV pixels / total pixels × 100
- `completeness` = FOV area / area of minimum enclosing circle

Completeness is what detects a cropped or truncated field. A well-framed
fundus sits at ~0.99; a camera that truncates top and bottom sits around 0.91;
a badly cropped capture falls to ~0.53. Coverage alone cannot detect this —
cropping can *raise* coverage while destroying the field.

> The FOV mask is an **image-processing region of interest**, not a clinical or
> anatomical boundary.

---

## 5. Focus calculation

Green channel (highest vessel-to-background contrast in colour fundus
photography), inside the eroded FOV, at working resolution.

1. **Noise estimate first**, on the unfiltered channel — Immerkær fast
   estimator (convolution with a difference-of-Laplacians kernel that cancels
   locally linear content, leaving additive noise).
2. **3×3 median prefilter.**
3. **Variance of the Laplacian** (ksize=3).
4. **Tenengrad gradient energy** — mean of `sobelx² + sobely²`.
5. Both mapped to 0–100 through **log10 ramps** (they span orders of
   magnitude; a linear ramp would compress all useful discrimination into the
   bottom few percent), combined 0.6 / 0.4.
6. **Noise discount** applied: `score × retention`, where retention falls from
   1.0 at σ ≤ 4 to 0.35 at σ ≥ 22.

### Why the noise handling exists

The first stress run scored a noisy image **higher** than the clean original
(96 vs 92). Noise reads as detail to a second-derivative operator:

| Image | Laplacian variance |
|---|---|
| Clean synthetic fundus | 43 |
| Same image, σ=26 additive noise | 13,035 |
| Same noisy image, after median prefilter | 698 |

The median filter removes most of the inflation; the explicit noise discount
handles the rest and, more importantly, makes the score *fall* — a noisy image
genuinely is harder to grade, so it should not merely stop rising. The noise
estimator separates cleanly across the whole stress set: σ ≈ 0.36 clean,
σ ≈ 25.4 noisy, σ ≈ 0.1–0.4 for every other degradation.

A regression test pins this behaviour.

> There is no universal "Laplacian > 100 = sharp" threshold. See §13.

---

## 6. Illumination calculation

CIELAB L* rescaled to 0–255, inside the eroded FOV.

**Statistics:** mean, median, p5, p95, std, dynamic range (p95−p5), dark-pixel %,
bright-pixel %.

**Spatial uniformity:** 5×5 grid over the FOV; cells that are less than half
inside the FOV are *discarded*, not counted as dark. That distinction is what
makes this measure uneven illumination rather than measuring the shape of the
retinal disc. Uniformity = coefficient of variation of the surviving cell means.

**Centre-to-periphery ratio:** mean of the inner half-radius over the outer
annulus.

**Score** = weighted combination of:
- exposure (band score — too dark *and* too bright both fail)
- dynamic range (ramp)
- uniformity (ramp)

then multiplied by clipping penalties for excessive dark or blown-out area.
Clipping is destructive regardless of how good the averages look, so it applies
multiplicatively rather than as another averaged term.

---

## 7. Retinal visibility calculation

Deliberately separate from FOV: an image can show a full, well-centred retinal
disc and still be unusable through haze or media opacity. FOV asks *how much
retina is in frame*; visibility asks *how well structure can be seen in it*.

| Metric | Weight | Method |
|---|---|---|
| Local contrast | 0.26 | RMS of (green − Gaussian low-pass) |
| Global contrast | 0.22 | std of L* inside FOV |
| Edge strength | 0.20 | mean Sobel magnitude |
| Entropy | 0.18 | Shannon entropy, 256-bin histogram |
| Valid pixels | 0.14 | % neither crushed nor blown out |

Local contrast is weighted highest because it separates genuine fine structure
from overall brightness spread — a hazy image with a wide histogram should not
score as "detailed".

---

## 8. Overall score

```
overall = 0.32·focus + 0.26·visibility + 0.24·illumination + 0.18·fov
```

Weights live in `quality_config.json` and are validated to sum to 1.0 at
startup. `GET /api/quality-config` exposes the active thresholds so the UI can
show every measured value next to the threshold it was compared against.

---

## 9. Recapture logic

Rule-based, explicit, auditable — not learned. Three outcomes:

| Status | Meaning | `downstreamReady` |
|---|---|---|
| `PASS` | Suitable for AI screening | `true` |
| `REVIEW_RECOMMENDED` | Proceeds, reduced confidence | `true` |
| `RECAPTURE_REQUIRED` | Terminal; nothing runs downstream | `false` |

**Critical checks run off raw metrics, not the composite score.** A badly tuned
weight must not be able to mask an unusable image. Any one of these forces
recapture: severe blur, insufficient FOV, truncated FOV, severe under- or
over-exposure, excessive dark area, excessive clipping, severe noise, poor
visibility.

**A single slightly sub-ideal metric never rejects an image.** Rejection needs
either a critical failure or an accumulation of borderline flags (3+).

**Every reason names the specific problem.** `"Quality score too low"` is not an
acceptable output — the operator cannot act on it. Actual output:

```
"Image appears insufficiently focused; fine retinal structures are not resolvable."
"Retinal field-of-view is too limited; only 6.2% of the frame contains retinal content."
"Image noise is severe (estimated sigma 25.4); apparent sharpness is dominated by
 noise rather than retinal detail."
```

**Guidance is generic capture advice.** No device-specific instruction is ever
emitted — the capture device is unknown to this module.

`REVIEW_RECOMMENDED` proceeds downstream with the reduced confidence carried in
the payload rather than silently dropped. Evidence fusion should consume it: a
marginal-quality image reaching Level 2 deserves different treatment from a
clean one.

---

## 10. Enhancement pipeline

```
ORIGINAL → CLAHE → illumination normalisation → denoising → ENHANCED
```

Every intermediate is returned, so the UI can show the progression and a
reviewer can see exactly what each stage did.

**CLAHE** — on the CIELAB **L channel only**. Applying CLAHE independently per
RGB channel shifts the channels relative to one another and distorts fundus
colour, which matters because clinicians read colour cues (haemorrhage red vs
exudate yellow). Conservative `clip_limit` 2.0, `tile_grid_size` 8×8.

**Illumination normalisation** — large Gaussian blur estimates the smooth
illumination field; dividing it out removes vignetting and lateral shading
while leaving high-frequency structure untouched. Blended at `strength` 0.65
rather than applied fully: a complete division flattens genuine anatomical
brightness variation (the optic disc is legitimately bright) and can make the
macula look pathologically pale.

**Denoising** — bilateral filter, averaging only over pixels of similar
intensity, so vessel walls, microaneurysms and exudate boundaries survive while
flat-background noise is suppressed. `sigma_space` is a fraction of the image
diagonal, so behaviour does not change with input resolution. Non-local means
is available in config as an alternative.

Pixels outside the FOV are forced back to black after every stage so
enhancement does not amplify sensor noise in the surround. The enhanced image
carries **no labels, annotations or watermarks** — debug graphics are written to
separate files.

### Structure preservation safeguard

Mean Sobel edge magnitude inside the FOV, before vs after. Ratio must stay
within 0.70–3.50 or the result is flagged. A large drop means fine structure was
smoothed away; a large rise suggests noise amplification. Engineering safeguard,
not a clinical guarantee.

---

## 11. API endpoints

| Endpoint | Purpose |
|---|---|
| `POST /api/quality-check` | Quality assessment only |
| `POST /api/enhance` | Enhancement only (dev / re-render) |
| `POST /api/quality-enhance` | Gated combined pipeline |
| `GET /api/quality-config` | Active thresholds and weights |

All accept `multipart/form-data` with a `file` field and an optional `debug`
flag. None touches the existing screening endpoint.

`POST /api/quality-enhance` response shape:

```json
{
  "success": true,
  "requestId": "…",
  "engine": {
    "name": "Algorithmic fundus image quality assessment",
    "method": "deterministic computer vision (no learned model)",
    "configVersions": { "quality_config": "1.0.0", "enhancement_config": "1.0.0" },
    "disclaimer": "… not clinically validated."
  },
  "image": { "width": 3216, "height": 2136, "channels": 3, "format": "JPEG" },
  "quality": {
    "overallScore": 86.4,
    "status": "PASS",
    "dimensionScores": { "focus": 88.2, "illumination": 81.5, "fov": 94.2,
                         "retinal_visibility": 85.7 },
    "weights": { "focus": 0.32, "illumination": 0.24, "fov": 0.18,
                 "retinal_visibility": 0.26 },
    "focus": {
      "score": 88.2, "status": "GOOD",
      "laplacianVariance": 156.4, "gradientEnergy": 742.1, "noiseSigma": 1.83,
      "subscores": { "laplacian": 86.0, "gradient": 91.5 },
      "noiseAdjustment": { "scoreBeforeNoiseDiscount": 88.2, "retentionFactor": 1.0 }
    },
    "illumination": { "score": 81.5, "meanIntensity": 118.3, "dynamicRange": 96.2,
                      "uniformity": 0.78, "centerPeripheryRatio": 1.12, "status": "GOOD" },
    "fov": { "score": 94.2, "coveragePercent": 71.3, "completeness": 0.972,
             "borderContact": { "left": false, "right": false,
                                "top": true, "bottom": true }, "status": "GOOD" },
    "retinalVisibility": { "score": 85.7, "globalContrast": 31.2, "localContrast": 11.4,
                           "entropy": 6.91, "edgeStrength": 18.6, "status": "GOOD" },
    "artifacts": { "clippingPercent": 0.8, "saturationPercent": 1.2, "warnings": [] }
  },
  "recapture": { "required": false, "reasons": ["All quality dimensions are within the acceptable range."],
                 "guidance": [], "criticalIssues": [], "reviewFlags": [] },
  "enhancement": {
    "original":             { "url": "/outputs/enhancement/<id>/original.png" },
    "clahe":                { "url": "/outputs/enhancement/<id>/clahe.png" },
    "illuminationNormalized": { "url": "/outputs/enhancement/<id>/illumination_normalized.png" },
    "denoised":             { "url": "/outputs/enhancement/<id>/denoised.png" },
    "enhanced":             { "url": "/outputs/enhancement/<id>/enhanced.png" },
    "structurePreservation": { "edgeRatio": 1.42, "withinExpectedRange": true }
  },
  "artifacts": { "fovMask": { "url": "/outputs/quality/<id>/fov_mask.png" } },
  "downstreamReady": true,
  "processingTimeMs": 1834.2
}
```

On `RECAPTURE_REQUIRED`: `enhancement` is `null`, `downstreamReady` is `false`,
and no enhancement compute is spent.

Errors are structured, with no stack traces reaching the client:

```json
{ "success": false, "error": { "code": "INVALID_IMAGE",
                               "message": "Unable to read the supplied image." } }
```

Codes: `MISSING_FILE`, `EMPTY_FILE`, `INVALID_IMAGE`, `CORRUPT_IMAGE`,
`UNSUPPORTED_FORMAT`, `EMPTY_IMAGE`, `IMAGE_TOO_SMALL`, `UNUSUAL_ASPECT_RATIO`,
`FILE_TOO_LARGE`, `PROCESSING_ERROR`.

---

## 12. Configuration

Everything tunable lives in `config/`. `validate_configs()` runs at startup and
fails fast if weights do not sum to 1.0 or a section is missing — better than
discovering it mid-request.

Every config carries a `_meta.version`, and every quality result echoes it, so a
stored screening can always be traced back to the exact thresholds that produced
it. **Bump the version whenever you change a threshold.**

Both files are stamped `INITIAL ENGINEERING CONFIGURATION`. Keep that language
in any demo.

---

## 13. Calibration

```bash
python -m drishtix_iqa.scripts.calibrate_quality \
    --input-dir /path/to/good/fundus/images \
    --output focus_calibration.csv
```

Processes each reference image at original sharpness and under mild / moderate /
severe synthetic Gaussian blur, writes per-image metrics, and suggests anchors:

```
poor_below = p90 of the moderate-blur distribution
good_above = p10 of the original distribution
```

**Run this before your demo.** The shipped anchors were calibrated against
synthetic phantoms because no dataset was reachable during development. Real
sensors will sit elsewhere — the noise anchors especially, since the phantoms
sit at σ ≈ 0.35 and real captures will be higher. Thirty to fifty real APTOS
images is enough.

Synthetic blur is not clinical defocus, and this is not clinical validation. It
is an engineering procedure for choosing thresholds that separate sharp from
blurred *on your own equipment*.

---

## 14. Testing

### Unit tests — 54, deterministic, no dataset required

```bash
python -m unittest drishtix_iqa.tests.test_quality -v    # stdlib
pytest drishtix_iqa/tests/ -v                            # also works
```

Covering: config validation, scoring primitives (including NaN/inf handling),
FOV detection and fallbacks, focus monotonicity under blur, the noise
regression, illumination response to darkening/overexposure/gradients,
visibility under low contrast, artifact warnings, all decision branches, reason
quality, end-to-end determinism, non-mutation of the original, and eleven
invalid-input cases.

### Stress test

```bash
python -m drishtix_iqa.scripts.stress_test_quality \
    --input-dir drishtix_iqa/sample_data \
    --output quality_stress_test.csv
```

Ten controlled degradations per image → `quality_stress_test.csv`. Results on
the shipped phantoms (3 images × 10 conditions):

| Condition | Mean overall | Status |
|---|---|---|
| original | 92.2 | PASS |
| mild_blur | 81.3 | PASS |
| noisy | 75.3 | RECAPTURE (critical rule) |
| cropped_fov | 73.2 | RECAPTURE |
| overexposed | 66.3 | RECAPTURE |
| moderate_blur | 57.6 | RECAPTURE |
| low_contrast | 51.1 | RECAPTURE |
| severe_blur | 45.9 | RECAPTURE |
| darkened | 38.0 | RECAPTURE |
| uneven_illumination | 92.1 | REVIEW_RECOMMENDED |

The `noisy` row demonstrates the design intent: composite 75, but a critical
raw-metric rule fires regardless.

**This is an engineering stress test, not clinical validation.** It checks the
engine responds in the expected direction and magnitude to known image faults.
It says nothing about agreement with a human grader.

### Enhancement comparison

```bash
python -m drishtix_iqa.scripts.compare_enhancement \
    --input-dir drishtix_iqa/sample_data \
    --output enhancement_comparison.csv --save-strips
```

| Variant | Stage | Contrast | Entropy | Edge |
|---|---|---|---|---|
| original | original | 85.0 | 6.599 | 19.70 |
| original | enhanced | 133.3 | 6.857 | 40.36 |
| uneven_illumination | original | 119.0 | 7.146 | 18.46 |
| uneven_illumination | enhanced | 134.0 | 6.965 | 39.80 |
| low_contrast | original | 18.3 | 4.324 | 8.21 |
| low_contrast | enhanced | 89.0 | 5.834 | 22.80 |

Demonstrates improved visibility with structure preserved. It does **not** show
any effect on diagnostic performance — that claim needs a controlled experiment
comparing model outputs on original vs enhanced inputs against reference grades,
which §16 deliberately defers.

---

## 15. Limitations

1. **Thresholds are uncalibrated for your hardware.** Highest-priority item
   before demo. See §13.
2. **Not a trained quality model.** Deterministic CV cannot recognise
   fundus-specific failure modes a CNN might learn — small media opacities,
   partial lens flare, arcuate shadows. It catches the common, actionable ones.
3. **Not clinically validated.** No agreement study against human graders has
   been performed.
4. **FOV detection assumes a dark surround.** Pre-cropped images are handled by
   the fallback, but a bright non-retinal border will confuse it.
5. **Artifact detection is a warning layer, not a detector.** A bright cluster
   of pixels is a bright cluster of pixels; this module does not know whether
   it is an exudate, a reflection, or dust on the lens.
6. **Noise anchors are the least-calibrated values in the config.** They were
   set against synthetic additive Gaussian noise, which is not sensor noise.
7. **Synthetic phantoms are not retinal images.** They exist only so the
   pipeline runs with no dataset present. They carry no clinical meaning.
8. **Performance is CPU-bound and unoptimised.** ~1.25 s quality + ~0.65 s
   enhancement at 1024 px working resolution. Fine for a demo, but this is
   already past the point where a synchronous UI feels broken — see §16.
9. **The route layer is untested.** FastAPI was not installable in the
   development environment. The services beneath it have full coverage and the
   routes are deliberately thin, but exercise them through Swagger first.

---

## 16. Integration with APTOS / IDRiD / DRIVE

### The contract

```python
from drishtix_iqa.services.pipeline import quality_then_enhance

result = quality_then_enhance(image_bytes=uploaded_bytes)

if result.status == "RECAPTURE_REQUIRED":
    return recapture_response(result.quality.decision.reasons,
                              result.quality.decision.guidance)

original = result.original_rgb   # → APTOS, IDRiD, DRIVE
enhanced = result.enhanced_rgb   # → visualisation, human review ONLY
fov_mask = result.fov_mask       # → reusable for overlays
```

### The rule that matters most

**Do not feed the enhanced image to APTOS, IDRiD or DRIVE.**

Those models were trained on their own preprocessing of the original image.
Substituting a differently-normalised input silently shifts their input
distribution and invalidates their reported performance. The failure is
invisible: accuracy drops and nothing in the logs explains why.

```
QUALITY CHECK
   ├── FAIL ──▶ RECAPTURE
   └── PASS
        ├── ORIGINAL ──▶ APTOS  (own preprocessing)
        │            ──▶ IDRiD  (own preprocessing)
        │            ──▶ DRIVE  (own preprocessing)
        └── ENHANCED ──▶ visualisation
                     ──▶ human review
```

Comparing original-vs-enhanced inference is a future validation experiment, not
a default behaviour. Run it deliberately, with reference grades, and report the
result — don't assume it.

This module never imports or references any inference model. Keep it that way:
quality and enhancement here, inference elsewhere.

### Wiring into the existing FastAPI app

Two lines, nothing else changes:

```python
from drishtix_iqa.routes.quality import router as iqa_router
app.include_router(iqa_router)
```

Then mount `drishtix_iqa/outputs` with whatever static mechanism the host app
already uses, or point `DRISHTIX_IQA_OUTPUT_DIR` and `DRISHTIX_IQA_URL_PREFIX`
at the existing output manager.

### Three things to decide before you wire it up

1. **Make it asynchronous now.** Two seconds synchronous is already awkward;
   once real inference runs behind it, it is untenable. Submit → job ID →
   stage events (`stage_started`, `stage_completed`, `pipeline_aborted_quality`)
   → terminal result. Your pipeline panel already implies this shape.

2. **Artifacts as URLs, never inline base64.** Masks and stage images are
   megabytes. The module already returns URL descriptors — keep that contract
   through to the frontend.

3. **Carry `REVIEW_RECOMMENDED` into evidence fusion.** It is not a cosmetic
   badge. A marginal-quality image reaching Level 2 should be treated
   differently from a clean one, and fusion is where that belongs.

---

## 17. Running it

```bash
pip install -r drishtix_iqa/requirements.txt

# CLI
python -m drishtix_iqa.scripts.quality_pipeline -i fundus.jpg -o out --debug
python -m drishtix_iqa.scripts.quality_pipeline -i fundus.jpg --json-only

# Standalone Swagger server
uvicorn drishtix_iqa.app:app --reload --port 8100
#   → http://localhost:8100/docs

# Tests
python -m unittest drishtix_iqa.tests.test_quality -v
```

CLI output:

```
==================================================================
  DrishtiX AI  -  Algorithmic Fundus Image Quality Assessment
==================================================================
  Image             1024 x 1024  PNG
  Overall score     94.3 / 100
  Decision          PASS - suitable for AI screening
------------------------------------------------------------------
  Focus              100.0  GOOD   lap=503.6 grad=2831.7 noise=0.36
  Illumination        90.3  GOOD   mean=102.4 range=91.0 uniformity=1.00
  Field of view      100.0  GOOD   coverage=66.7% completeness=1.00
  Visibility          87.2  GOOD   entropy=6.59 local_contrast=15.8
------------------------------------------------------------------
  - All quality dimensions are within the acceptable range.
------------------------------------------------------------------
  Enhancement       651 ms
  Edge ratio        2.06  (within expected range)
------------------------------------------------------------------
  Total time        1363 ms
  Downstream ready  True
==================================================================
  Technical image-quality assessment only. Not clinically validated.
  Ophthalmologist confirmation required.
```

---

## 18. Security & logging

- Uploaded content is decoded with Pillow; the declared content type is a cheap
  first filter only and is never trusted.
- Upload size ceiling (`DRISHTIX_IQA_MAX_UPLOAD_MB`, default 25).
- Decompression-bomb guard on the decoder.
- Output filenames are generated; user filenames are never used as paths.
  Request IDs are validated alphanumeric — no path traversal.
- Each request writes into its own directory; directories are pruned by age.
- Logs record request ID, dimensions, status, score and timing. No filename, no
  patient identifier, no image content.
- Stack traces are logged server-side and never returned to the client.
- CORS in `app.py` is wide open **for development only** — restrict it before
  any deployment.

---

## 19. Presentation language

Use: *AI-assisted screening · technical image-quality assessment · image
enhancement · recapture recommended · suitable for AI screening*

Avoid: *clinically approved · diagnostic quality guarantee · 100% reliable ·
diagnosis confirmed · AI diagnosis*

**Ophthalmologist confirmation required.**
