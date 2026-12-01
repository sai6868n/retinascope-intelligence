# RetinaScope AI / DrishtiX AI — Retinal Observatory

Explainable diabetic retinopathy screening prototype (SIH). Three real
trained models run side by side (DR classification, lesion/anatomy
segmentation, vessel segmentation), gated by a real (non-trained,
deterministic) image quality assessment + enhancement engine, with a
real Grad-CAM explanation of the classifier's own prediction.

## Current state

- `backend/` — **real** FastAPI service. Pipeline per upload:
  1. **Quality gate** (`drishtix_iqa`, algorithmic — NOT a trained
     model) — focus, illumination, FOV, retinal visibility. On
     `RECAPTURE_REQUIRED` this is the entire result: reasons + guidance,
     no grade, no lesion map, no Grad-CAM, no vessel map. No trained
     model is called.
  2. **DR classifier** (APTOS EfficientNetB0) — grades 0-4 + referral,
     runs only if the image passed the gate.
  3. **Grad-CAM** — explains the classifier's own predicted class
     (real `tf.GradientTape` computation against the loaded model, not
     a placeholder), runs right after classification.
  4. **IDRiD segmentation model** (EfficientNetB0 U-Net) — segments
     microaneurysms, haemorrhages, hard exudates, soft exudates, and
     optic disc from the same uploaded image, runs only if the image
     passed the gate.
  5. **DRIVE vessel segmentation model** (EfficientNetB0 U-Net) —
     segments retinal blood vessels, its own 512x512 preprocessing,
     optionally restricted to the detected retinal field-of-view by
     reusing the quality engine's own FOV detector.
  All three trained models load once at startup. The quality engine has
  no weights to load — its config (thresholds/weights) is validated at
  startup instead. All five stages are independent: a failure in any
  one of them never blocks the others; none of their outputs change
  each other's.
- `frontend/` — Retinal Observatory UI. An **Image quality gate** panel
  shows the overall score, the four axis scores, and — on
  `RECAPTURE_REQUIRED` — reasons and recapture guidance, before any
  other panel. The Evidence Layer strip's `Enhanced` layer shows a real
  CLAHE + illumination-normalized + denoised image (visualization only
  — the trained models still receive the original). An **AI Attention
  Investigation** panel and a real `Grad-CAM` evidence layer show the
  classifier's attention with the required disclaimer wording. A real
  `Vessels` evidence layer shows the DRIVE overlay, and the Clinical
  Features panel now reports real vessel density (vessel tortuosity
  remains honestly "Pending" — it isn't implemented). The pipeline rail
  (`AnalysisRail`) reflects real per-screening progress instead of a
  hardcoded stage list.
- `backend-full-pipeline-mock/` — old mock scaffold, reference only, not run.

## Run it

**Backend**
```
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
First startup takes ~25-35s — it loads two TensorFlow models (DR
classifier + IDRiD U-Net) and validates the quality engine's config.
Confirm with:
```
curl http://localhost:8000/health
```
→ `{"status":"ok","modelLoaded":true,"model":"APTOS EfficientNetB0","segmentationModelLoaded":true,"segmentationModel":"IDRiD EfficientNetB0 U-Net","vesselModelLoaded":true,"vesselModel":"DRIVE EfficientNetB0 U-Net","qualityEngine":"DrishtiX IQA (algorithmic, no trained model)","qualityConfigVersions":{"quality_config":"1.0.0","enhancement_config":"1.0.0"}}`

**Frontend**
```
cd frontend
npm install
npm run dev
```
Open the printed URL → "Begin new screening" → upload a fundus image →
**Analyze**. A clean fundus photo shows the quality panel (PASS), then
DR grade, Grad-CAM attention, and segmentation. A badly
blurred/dark/cropped image instead shows RECAPTURE_REQUIRED with
specific reasons and guidance, and nothing downstream runs.

---

## Part 1 — Quality-gate integration

### Files created

- `backend/drishtix_iqa/` — the standalone IQA + enhancement package,
  dropped in as a backend subpackage (unchanged internals — deterministic
  CV, config-driven thresholds, 54 passing unit tests, no learned model).
- `backend/services/quality_service.py` — adapts `drishtix_iqa`'s
  `quality_then_enhance()` contract to this backend's response
  conventions (camelCase, base64 PNG data URIs for original/enhanced,
  same shape family as `idrid_segmentation_service.py`).

### Files modified

- `backend/services/screening_service.py` — quality gate now runs
  **first**. On `RECAPTURE_REQUIRED` it returns immediately (reasons +
  guidance, `prediction: null`, `segmentation: null`) and the classifier,
  Grad-CAM and segmentation service are **not called** — verified
  directly (see below). On PASS/REVIEW_RECOMMENDED it proceeds normally.
  `PENDING_MODULES` no longer lists `quality`/`enhancement`.
- `backend/main.py` — validates the quality engine's config at startup
  (fail-fast on a missing/invalid threshold file); `/health` reports
  quality-engine status and config versions.
- `backend/models/quality_model.py` — docstring/error message corrected;
  it no longer claims quality assessment "isn't integrated" (it is, via
  `services/quality_service.py`) — this stub class itself stays unused,
  reserved for a future *trained* quality model if one is ever built.
- `backend/requirements.txt` — added `opencv-python-headless` (also
  reused later by the Grad-CAM colormap rendering).
- `frontend/src/data/mockData.js` — removed `mockQuality`,
  `mockFeatures`, `mockPrediction`, `mockReferral` — all dead code now
  that quality, prediction and segmentation are all real API data.
- `frontend/src/pages/Workstation.jsx` — added `QualityGatePanel`
  (score, 4 axis bars with GOOD/FAIR/POOR coloring, status badge,
  reasons + guidance on recapture); added a real `Enhanced` canvas
  layer; added a `recapture` status distinct from `error`/`done`;
  layer-strip chips derive "real vs. pending" from a `REAL_LAYERS` set.
- `frontend/src/App.jsx` — `AnalysisRail`'s `completedStages` is now
  real state (`onStageProgress` callback from `Workstation`) instead of
  a hardcoded array.

### API response shape (additive)

```json
{
  "success": true,
  "quality": {
    "quality": {
      "overallScore": 94.3, "status": "PASS",
      "dimensionScores": { "focus": 100.0, "illumination": 90.3, "fov": 100.0, "retinal_visibility": 87.2 },
      "focus": { "score": 100.0, "status": "GOOD" }, "illumination": {}, "fov": {}, "retinalVisibility": {}
    },
    "recapture": { "required": false, "reasons": [], "guidance": [] },
    "originalImage": "data:image/png;base64,...",
    "enhancedImage": "data:image/png;base64,...",
    "processingTimeMs": 1084.2
  },
  "downstreamReady": true,
  "prediction": { "grade": 2, "...": "..." },
  "gradcam": { "...": "see Part 2" },
  "segmentation": { "...": "..." }
}
```
On `RECAPTURE_REQUIRED`: `downstreamReady: false`, `prediction`,
`gradcam` and `segmentation` are all `null`, and a top-level `note`
explains why. If the quality engine itself throws an unexpected error
(an engineering failure, not a verdict), the response degrades the same
way a segmentation failure does: `quality: null`, `qualityError:
"<message>"`, classifier/Grad-CAM/segmentation still run normally.

---

## Part 2 — Grad-CAM integration

### Files created

- `backend/models/gradcam.py` — real Grad-CAM (`tf.GradientTape`)
  against the loaded APTOS model. **Target layer identified by unzipping
  `best_stage2.keras`** (a Keras v3 archive — just a zip of
  `config.json` + weights) **and reading its own config.json directly**,
  no TensorFlow needed just to inspect the architecture and no layer
  name assumed. Confirmed graph:
  `fundus_image -> fundus_augmentation (no-op at inference) ->
  efficientnetb0 (nested backbone; its own output_layers =
  "top_activation", shape (None,7,7,1280)) -> global_average_pooling ->
  dropout -> dr_prediction (Dense(5, softmax))`.
  Grad-CAM target = the `efficientnetb0` layer's `top_activation`
  output — the last feature map with spatial dimensions, upstream of
  pooling/classification. Because softmax is fused into the Dense
  layer, logits are recovered by reading its trained kernel/bias with
  `get_weights()` (read-only) and computing the linear pre-activation
  manually inside the gradient tape — no layer rebuilt, no weights
  modified, no second model loaded.
- `backend/services/gradcam_service.py` — adapts `GradCAMGenerator`'s
  output to this backend's response conventions (base64 PNG data URIs,
  camelCase), reading visualization parameters (opacity, colormap,
  display size) from `backend/config/gradcam_config.json`.
- `backend/config/gradcam_config.json` — `overlayAlpha`, `colormap`,
  `displaySize`. Affects rendering only, never the Grad-CAM computation.

### Files modified

- `backend/services/screening_service.py` — Grad-CAM runs right after
  classification, reusing the **same** `image_array` already used for
  prediction (never reprocessed) and the **same** loaded model instance
  (via the new `DRClassifier.get_model()` accessor — never a second
  copy loaded from disk). Wrapped in try/except: a Grad-CAM failure
  returns `gradcam: {"available": false, "error": "..."}` and never
  blocks the DR prediction or segmentation — verified directly (below).
  `PENDING_MODULES` no longer lists `gradcam`.
- `backend/models/aptos_classifier.py` — added `get_model()`, a
  read-only accessor returning the already-loaded singleton instance.
  `predict()` and all existing logic untouched.
- `backend/utils/mask_rendering.py` — added `render_gradcam_heatmap()`
  and `render_gradcam_overlay()` (OpenCV JET/INFERNO/TURBO colormap,
  per-pixel alpha scaled by activation strength so low-attention
  regions stay transparent and the retina remains visible). Existing
  segmentation rendering functions untouched.
- `frontend/src/pages/Workstation.jsx` — added a `gradcam` canvas layer
  (overlay image, or "AI attention visualization unavailable" on
  failure — never a fake heatmap); added `GradCAMPanel` ("AI Attention
  Investigation": predicted class + probability, legend, the exact
  disclaimer wording the spec requires); wired the Evidence Spine's
  Grad-CAM item to real data; `gradcam` added to `REAL_LAYERS`.

**Not touched (either part):** `models/aptos_classifier.py`'s
`predict()` method and all existing prediction/referral logic,
`models/idrid_segmentation.py`, segmentation logic, `AnalysisRail`'s
markup/styling, `Dashboard`, overall visual design.

### API response shape — `gradcam` (additive)

```json
{
  "gradcam": {
    "available": true,
    "targetClass": 2,
    "targetLabel": "Moderate DR",
    "classProbability": 0.61,
    "heatmapImage": "data:image/png;base64,...",
    "overlayImage": "data:image/png;base64,...",
    "heatmapStats": { "min": 0.0, "max": 1.0, "mean": 0.147 },
    "config": { "overlayAlpha": 0.45, "colormap": "JET" },
    "method": "Grad-CAM (gradient-weighted class activation mapping) on the APTOS EfficientNetB0 classifier's final convolutional feature map.",
    "disclaimer": "Classifier attention visualization — highlights regions contributing to the predicted class. Not a lesion map, not a diagnosis.",
    "processingTimeMs": 812.3
  }
}
```
On failure: `"gradcam": {"available": false, "error": "<message>"}` —
`prediction` and `segmentation` are unaffected.

---

## Part 3 — DRIVE vessel segmentation integration

### Files created

- `backend/model_files/drive_vessel_model.keras` — the trained model,
  as supplied.
- `backend/model_files/vessel_config.json` — documentation (mirrors
  `segmentation_config.json`'s existing convention), including the
  **verified-from-config.json** architecture facts below.
- `backend/models/vessel_model.py` — `DriveVesselModel` singleton,
  same load-once-at-startup pattern as the other two models. **Input
  preprocessing convention verified by unzipping `drive_vessel_model.keras`
  and reading its own config.json directly** (same method used for
  APTOS and Grad-CAM's target layer) — not assumed, and not simply
  trusted from the supplied README.txt either. This mattered: DRIVE
  and IDRiD turn out to expect **different** input scales despite being
  architecturally similar (both EfficientNetB0 U-Nets). Confirmed:
  `fundus_image (512,512,3) -> input_scale (Rescaling, scale=1.0,
  offset=0.0 -- a no-op) -> rescaling (scale=1/255) -> normalization
  (ImageNet stats baked into weights) -> rescaling_1 (per-channel
  1/std) -> [flattened EfficientNetB0 encoder + 4-stage U-Net decoder
  with skip connections, 276 layers total] -> vessel_probability
  (Conv2D(1, 1x1, activation="sigmoid"))`. Because the model's own
  first substantive layer already divides by 255, it expects **raw
  [0,255]** input — same convention as APTOS, and the *opposite* of
  IDRiD (which expects pre-divided [0,1] because it has an internal
  "scale back up to 255" layer). Confirmed consistent with the
  supplied README.txt's own step 4 ("keep image values in 0-255
  range"), but verified independently rather than taken on trust.
- `backend/utils/vessel_preprocessing.py` — 512x512 resize, raw
  [0,255] float32 (deliberately its own module, not shared with
  `utils/segmentation_preprocessing.py`, for the reason above — see
  that file's own updated docstring for the three-way comparison).
- `backend/services/vessel_segmentation_service.py` — mirrors
  `IDRiDSegmentationService`'s structure. Per the model's own
  README.txt step 9 ("apply retinal FOV mask when available"), **reuses
  the FOV detector already built for the quality engine**
  (`drishtix_iqa.services.fov.detect_fov`) rather than re-implementing
  FOV detection a third time — read-only reuse of already-tested code
  (the same detector backs 54 passing unit tests in Part 1). If FOV
  detection fails for any reason, vessel segmentation still returns its
  (unmasked) result rather than failing — additive, never blocking,
  same as every other stage.

### Files modified

- `backend/services/screening_service.py` — vessel segmentation runs
  as Stage 4, after IDRiD segmentation, on the original file bytes
  (its own 512x512/[0,255] preprocessing, independent of every other
  stage's). Additive: a failure returns `vessels: null` +
  `vesselsError`, never blocks anything computed above it.
  `PENDING_MODULES` no longer lists `vessels`.
- `backend/main.py` — loads the DRIVE model at startup alongside the
  other two; `/health` reports its load status.
- `backend/utils/mask_rendering.py` — added `render_vessel_overlay()`
  (flat cobalt-blue overlay, same thresholded-binary style as the
  IDRiD channel overlays, distinct color from every lesion/anatomy
  class so vessels are never visually confused with a lesion).
- `frontend/src/pages/Workstation.jsx` — added a `vessels` canvas layer
  (real DRIVE overlay, or "Run Analyze..." pending state — never a
  fake mask); the Clinical Features panel's "Vessel density" row now
  shows real pixel/area data (vessel tortuosity is left honestly
  "Pending" — it was never part of this integration and isn't
  implemented); the Evidence Spine's "Vessel findings" item shows real
  data; added a DRIVE model-information panel mirroring the existing
  APTOS/IDRiD ones, with the same "validation, not official-test"
  caveat language; `vessels` added to `REAL_LAYERS`.

**Not touched (any part):** `models/aptos_classifier.py`'s `predict()`
and all prediction/referral logic, `models/idrid_segmentation.py`,
IDRiD segmentation logic, `AnalysisRail`'s markup/styling, `Dashboard`,
overall visual design.

### API response shape — `vessels` (additive)

```json
{
  "vessels": {
    "model": "DRIVE EfficientNetB0 U-Net",
    "status": "research-prototype",
    "inputSize": [512, 512],
    "threshold": 0.5,
    "fovMaskApplied": true,
    "pixelCount": 30624,
    "areaPercentOfCanvas": 11.68,
    "areaPercentOfFov": 13.65,
    "areaPercentNote": "Area percent is of the 512x512 model canvas (or of the detected FOV region when available), not physical retinal area or millimeters.",
    "meanProbability": 0.0847,
    "maxProbability": 0.998,
    "baseImage": "data:image/png;base64,...",
    "overlayImage": "data:image/png;base64,...",
    "validationPerformance": { "dice": 0.7790, "iou": 0.6381, "sensitivity": 0.7554, "specificity": 0.9734, "precision": 0.8080, "note": "Validation-set metrics. Official DRIVE test set has no locally available ground truth..." }
  },
  "vesselsInferenceTimeMs": 812.3
}
```
On failure: `vessels: null`, `vesselsError: "<message>"` — every other
field is unaffected.

**A note on what "test performance" means for DRIVE, specifically**:
unlike APTOS and IDRiD (which both report official held-out *test*-set
metrics), DRIVE's response only ever reports **validation**-set
metrics. The supplied README.txt and `official_test_inference_manifest.csv`
are explicit that the official 20-image DRIVE test set was run for
inference only (predicted vessel coverage + timing, in that CSV) — its
ground-truth vessel masks weren't available locally, so no test-set
Dice/IoU/sensitivity/specificity exists to report. The UI and this
README say "validation," never "test," for DRIVE, deliberately.

---

## Part 4 — Review + Report + grounded synthesis

Unlike Parts 1–3, **this part needed no TensorFlow at all** — it's a
pure transformation of numbers `/api/screen` already computed, so
everything below was tested directly and completely in this sandbox,
with no stubbing and no "couldn't verify" caveats.

### Architecture: facts first, LLM second

```
/api/screen response (already computed)
        |
        v
build_fact_packet()  -- pure, deterministic, provenance-tagged
        |
        v
_call_llm()  -- not wired to a provider yet, always returns None today
        |  (falls through when None or when validation fails)
        v
_deterministic_narrative()  -- template built FROM the fact packet
        |
        v
_validate_narrative()  -- grade/label must match the fact packet
        |
        v
POST /api/review response
```

The LLM is never a source of truth. `build_fact_packet()` computes the
DR grade, both referral views (grade-based `>= 2` and probability-based
`>= threshold`, kept separate — if they disagree, the fact packet says
so explicitly rather than silently picking one), pixel counts, and
review priority — none of that can be changed by a narrative step,
deterministic or LLM. `_call_llm()` is the single seam meant to change
when a real provider is wired in; until then it always returns `None`,
so the deterministic template always runs — which means today's
Review/Report output already **is** the required LLM-unavailable
fallback (spec §36), not a placeholder standing in for one.

### Files created

- `backend/services/fact_packet.py` — the deterministic evidence
  engine. Builds a provenance-tagged (`source`, `type`:
  `MODEL_FACT`/`COMPUTED_FACT`/`RULE_BASED_DECISION`/`MISSING_DATA`)
  fact packet from a raw `/api/screen` response. Computes
  `gradeBasedReferable` (not previously computed anywhere — APTOS's
  own `referable` field is the probability-based view only) and
  `reviewPriority` (`RECAPTURE` / `HIGH` / `STANDARD`, per the spec's
  exact rule order). Never raises on missing sections — a screening
  with, say, no Grad-CAM becomes a `MISSING_DATA` fact, not a crash.
- `backend/services/review_service.py` — `ReviewService.generate()`.
  The deterministic template narrative (pixel-count-safe language
  throughout — "predicted microaneurysm segmentation covers 2,385
  pixels," never "2,385 microaneurysms," per spec §10) plus a
  fact-grounding validator that checks the narrative's DR
  classification text actually contains the fact packet's own grade
  and label before it's allowed to reach the response.

### Files modified

- `backend/main.py` — added `POST /api/review`. Stateless by design:
  the frontend already holds the full `/api/screen` response
  client-side, so it's POSTed back as `{"facts": ...}` rather than
  requiring a report-ID/database layer (see Limitations — no
  persistence exists in this project yet, so report immutability per
  spec §41 isn't implemented). Never re-runs any model.
- `frontend/src/api/screeningApi.js` — added `getReview()`.
- `frontend/src/pages/Workstation.jsx` — added `ReviewPanel` (priority
  badge, a **FACTS** block of plain backend numbers, then a visually
  distinct **AI-GENERATED SUMMARY** block with its own left-border
  accent — the spec's required fact/narrative visual separation, §35)
  and `ReportPanel` (full document layout: screening result, DR
  classification table, lesion/vessel/attention sections, the AI
  summary, referral explanation, and limitations — plus a `Print`
  button with print-specific CSS that hides everything except the
  report). One `useEffect` calls `/api/review` exactly once per
  completed screening (never re-fetched on tab/layer switches, per
  spec §48) and both panels reuse that single result — the report
  never calls the LLM path a second time. Added a **"New image"**
  button in the header (separate from this feature, but requested in
  the same message) — previously, once an image was uploaded, there
  was no way to load a different one without leaving the page
  entirely; now it's a persistent header button that resets screening
  state in place.

**Not touched:** every model, the quality engine, Grad-CAM, the
referral threshold/logic itself (only *read* to build the fact
packet), `AnalysisRail`, `Dashboard`.

### API — `POST /api/review`

Request: `{"facts": <the exact /api/screen response>}`.
Response:
```json
{
  "success": true,
  "review": {
    "summary": "...",
    "keyFindings": ["...", "..."],
    "evidenceNarrative": { "drClassification": "...", "lesionEvidence": "...", "vesselEvidence": "...", "attentionEvidence": "..." },
    "referralExplanation": "...",
    "limitations": ["...", "..."],
    "reviewPriority": "HIGH"
  },
  "factPacket": { "...": "the full provenance-tagged fact packet, for audit" },
  "grounding": { "validated": true, "method": "deterministic-template", "note": "..." }
}
```

### Wiring a real LLM provider later

Everything is built so this is a small, isolated change:

1. In `backend/services/review_service.py`, implement `_call_llm(fact_packet)`
   to call your provider (env vars only — `LLM_PROVIDER`, `LLM_MODEL`,
   an API key var — never hardcoded, never sent to the frontend) with a
   system prompt built from the fact packet, temperature near 0, and
   return a dict shaped exactly like `_deterministic_narrative()`'s
   return value (same five keys). Retry once on invalid JSON; return
   `None` on any failure so the deterministic fallback takes over
   automatically — no other file needs to change for that fallback to
   keep working.
2. `_validate_narrative()` already runs against whatever `_call_llm()`
   returns, before it's shown to the user.
3. Do NOT send the raw fundus image to the LLM (spec §20) — only the
   fact packet. The current code already only ever passes `fact_packet`
   into `_call_llm()`.

### Verified — genuinely, no TF needed

- Ran `ReviewService.generate()` directly on a realistic Level 3/Severe
  DR fact set (matching the spec's own worked example almost verbatim)
  and confirmed the narrative correctly states pixel-count-safe
  language, agreement between both referral views, and `HIGH` priority.
- Ran it on a `RECAPTURE_REQUIRED` case — confirmed no DR/lesion/vessel
  narrative is generated, priority is `RECAPTURE`.
- Ran it on a case with **missing IDRiD/DRIVE/Grad-CAM** (APTOS only)
  — confirmed each missing section says "evidence unavailable," never
  invents a lesion or vessel number, and the narrative still validates.
- Ran it on a **contrived grade/probability disagreement** case —
  confirmed the response explicitly states "Referral criteria differ
  between the grade-based and probability-based operating rules... 
  Human review is recommended," exactly per spec §6, and priority
  escalates to `HIGH`.
- Confirmed `services/review_service.py` and `services/fact_packet.py`
  import with **zero TensorFlow dependency** — this is the first part
  of this build that's fully testable, and was fully tested, end to
  end, in this sandbox.
- All backend files (including these two) pass `python -m py_compile`;
  the existing 54-test `drishtix_iqa` suite still passes unchanged.
- `Workstation.jsx` was re-balanced (brace/paren/bracket count) after
  every edit; `npm run build` itself still wasn't run here (no network
  registry access), same limitation as Parts 1–3 — this is the one
  thing about Part 4 I could NOT verify directly.

---

## Part 5 — Curated guidance layer (severity explanation, next steps, care centres)

Adds the content layer the future LLM will be allowed to reword, so
medical advice and care-centre details never come from an LLM's memory.

- `backend/knowledge/dr_guidance.json` — hand-written guidance per DR
  grade (0–4) plus recapture/unavailable cases, common lifestyle advice
  and warning signs. **Status: `DRAFT_NEEDS_CLINICAL_REVIEW`** — urgency
  wording must be reviewed by an ophthalmologist before real use.
- `backend/knowledge/eye_centres.json` — seed list (names/cities only).
  Every entry is `verified: false` and hidden until verified against the
  centre's official site; district/NPCBVI-linked centres still to add.
- `backend/services/guidance_service.py` — `build_guidance()` selects
  guidance from fact-packet values only. No model, no LLM.
- `backend/services/review_service.py` — attaches guidance to the fact
  packet; `/api/review` now returns `review.patientGuidance`. Optional
  `state` argument to `generate()` lists centres from that state first.

Not done yet: frontend display of `patientGuidance`, the training
dataset, the fine-tuned LLM, and a stronger `_validate_narrative()`.

**Placeholders in this copy:** `backend/models/`, `backend/model_files/`
and `backend/requirements.txt` are stand-ins. With them the backend
starts, `/health` reports models not loaded, `/api/screen` returns a
"model not available" error, and `/api/review` works on any saved
`/api/screen` response. Replace all three with the real ones.

---

## Part 6 — LLM training dataset (SFT) and grounding verifier

Everything lives in `backend/training/`. Run from `backend/`:
`python -m training.generate_dataset --n 1200 --seed 42` (no trained models
or TensorFlow needed).

- `synth.py` — samples fake `/api/screen` results (grades 0-4, borderline
  referral disagreement, recapture, REVIEW_RECOMMENDED, partial failures).
  `LABELS` and the 0.30 threshold match the real `models/aptos_classifier.py`.
- `backend/services/grounding.py` (moved to services/ in Step 6) — verifier: every number in a generated report must come
  from the input; treatment/drug words only if present in the input; no
  care-centre names; no "cure"/"guarantee"/doses. Reused to score the
  model (Step 5) and as the production guard (Step 6).
- `generate_dataset.py` — runs the REAL `build_fact_packet()` and
  `build_guidance()`, flattens the packet (provenance stripped) as the LLM
  input, builds the target, rejects any example the verifier fails, writes
  `data/{train,val,test,edge}.jsonl` (960 / 120 / 120 / 12) + `stats.json`.
- The LLM writes only `screeningSummary` and `patientExplanation`; the other
  report fields stay deterministic.

Known limits: targets are template-derived (v0), so the model mostly learns
faithful copying and format; prose quality needs hand-edited gold examples.
Not covered: quality-engine error while the classifier ran (the existing
narrative says "No downstream evidence was generated" even though a DR
result exists — see review_service.py).

---

## Part 7 — Fine-tuning the report LLM (Step 4, Google Colab)

- `backend/training/colab_step4_finetune.ipynb` — upload to Colab (T4 GPU),
  then upload `data/train.jsonl` and `data/val.jsonl` when asked. Run with
  `SMOKE_TEST = True` first, then `False`.
- `backend/training/sft_utils.py` — prompt masking, padding, JSON parsing
  (pure Python, unit-tested: `python -m unittest training.test_sft_utils`).
  The notebook embeds this exact file.
- Output: a LoRA adapter (`dr_report_lora.zip`) + `run_info.json`.

Status: helper logic is tested; the training loop has NOT been run on a GPU
yet. Evaluation with the grounding checker is Step 5.

---

## Part 8 — Evaluation (Step 5)

- `backend/training/evaluate.py` — scores generated reports: valid JSON,
  exact two fields, grounded (nothing invented), complete (no number dropped),
  exact match, confirmation stated. Unit-tested: `python -m unittest training.test_evaluate`.
- `backend/training/colab_step5_evaluate.ipynb` — loads the trained LoRA adapter,
  scores the test and edge sets, and compares with the untrained model.

Step 4 result: 240 steps, ~26 min on a T4, validation loss 1.3 -> 0.0004.
Step 5 result (v0 model): test 93.3% OK (n=60), edge 75% (n=12), untrained
baseline 0% (wrong JSON structure). Every numeric failure was a rounding tie
(0.8285 -> 82.8 or 82.9), one was a right-number-wrong-place error that the
"grounded" check cannot see (caught by "complete"), one was out-of-distribution.
Synthetic scores are optimistic; real pipeline outputs are the true test.

---

## Part 9 — Iteration after the first evaluation (v1 data)

- `backend/services/llm_contract.py` — the system prompt and the LLM input
  builder, shared by training and serving (avoids train/serve skew). Code now
  does all arithmetic/formatting: the input carries a `display` block
  (`topProbabilityPercent`) that the model copies and never recomputes.
- `training/grounding.py` is stricter: percent forms of raw numbers are no
  longer accepted; only values supplied in `display`.
- Fixed an invalid edge case (a 0.35/0.35 probability tie cannot give grade 1).
- To apply: regenerate data (`python -m training.generate_dataset`), retrain
  with the Step 4 notebook, re-run the Step 5 notebook.

Honest status: the v0/v1 model reproduces the deterministic template, so it
adds no value over the template yet. Value comes from better target text.

---

## Part 10 — Results of the v1 model and the claim-level checker

v1 model (after the `display` fix): test 98.3% OK (n=60), edge 100% by the old
number-only checks. Reading the outputs showed two edge cases with FALSE
statements and no numbers ("did not meet the configured quality threshold").
`grounding.check_claims()` now also verifies qualitative claims (quality-gate
failure, DR level/label, optic disc, "classification unavailable") against the
facts. Re-scored honestly: test 98.3% (one pixel count copied as 215,060
instead of 215,006), edge 83.3% (both failures are the never-trained
"missing data" situations).

Design decision for Step 6: use the LLM only when the fact packet is complete
(quality present and passed, DR classification present); every other case uses
the deterministic template. Any LLM output that fails `grounding.check()` also
falls back to the template.

---

## Part 11 — Using the LLM in the app (Step 6)

Off by default. With it off, nothing changes: the template report is shown.

**Turn it on** (the model runs on your own machine; patient facts never leave it):

    pip install torch transformers peft accelerate
    set RETINASCOPE_LLM=local                              (PowerShell: $env:RETINASCOPE_LLM="local")
    set RETINASCOPE_LLM_ADAPTER_DIR=C:\path\to\dr_report_lora
    set RETINASCOPE_LLM_BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct   (must match training)
    uvicorn main:app --reload --port 8000

The model loads on the first review request (slow once), then stays loaded.

**What decides whether LLM text is shown** (`/api/review` -> `grounding`):
1. `llm_eligible()`: only when quality is present and passed and a DR
   classification exists. Otherwise: template.
2. `llm_validation.validate_llm_output()`: valid JSON, exactly two fields,
   `grounding.check()` clean, every number from the template kept, and the
   ophthalmologist-confirmation statement present. Any failure: template.
3. Any exception from the model: template.
`grounding.method` is `llm-validated` or `deterministic-template`;
`grounding.llm` explains why (`fallbackReason`, `problems`, `elapsedMs`).
`review.patientExplanation` is new and always present.

Shared by training and serving: `services/llm_contract.py` (system prompt,
input builder, deterministic patient text), so the model sees the same format
it learned. Tests: `python -m unittest test_review_service training.test_evaluate training.test_sft_utils`.

NOT yet tested here: loading the real model inside the app (no GPU or model
download in the build environment). First run: check `grounding.llm` in the
`/api/review` response. Frontend display of the new fields is Step 7.

---

## Part 12 — Final integration (everything in one place)

**Into your REAL project** (the one with your real `models/`, `model_files/`, `requirements.txt`):

1. Edited files, apply in one go from the project root (the folder containing `backend/` and `frontend/`):
   `patch -p1 < CHANGES.patch`   (on Windows: `git apply CHANGES.patch` inside a git repo, or copy the 5 files)
   Files: `backend/main.py`, `backend/services/review_service.py`, `frontend/src/App.jsx`,
   `frontend/src/api/screeningApi.js`, `frontend/src/pages/Workstation.jsx`.
2. New files, copy as they are:
   - `backend/knowledge/` (dr_guidance.json, eye_centres.json)
   - `backend/services/` grounding.py, guidance_service.py, llm_client.py, llm_contract.py, llm_validation.py
   - `backend/knowledge_tools.py`, `backend/test_review_service.py`, `backend/training/` (data + scripts + notebooks)
   - `frontend/src/data/indianStates.js`, `docs/clinical_review_checklist.md`
3. Do NOT copy this zip's placeholder `backend/models/`, `backend/model_files/`, `backend/requirements.txt`.
4. Run the tests: `cd backend && python -m unittest test_review_service training.test_evaluate training.test_sft_utils training.test_gold_variants`

**What you will see in the app:** Review (07) and Report (08) get ticked once the review loads, and clicking them
in the rail scrolls to the section. Review shows the recommended action, the clinician summary, the plain-language
explanation and an honest note on where the text came from. Report adds the plain-language explanation, eye-care
advice, warning signs and care centres (with a state filter). A "draft pending clinical review" note shows until
`reviewStatus` in `dr_guidance.json` is set to `CLINICALLY_REVIEWED`.

**Still needs a person (cannot be automated):**
- Clinical review: send `docs/clinical_review_checklist.md` to an ophthalmologist; correct `dr_guidance.json`.
- Verify care centres on their official sites, fill `website`, `verifiedOn`, `sourceUrl`, set `verified: true`.
  Until then they are hidden. For demos only: `RETINASCOPE_SHOW_UNVERIFIED_CENTRES=1`.
- Check status any time: `cd backend && python knowledge_tools.py check`.
- Optional, better model wording: `training/gold_variants.py` (needs an Anthropic API key and clinician approval of a few wordings per state).

**Fixed along the way:** a quality-engine error no longer hides a real DR result in the narrative; the model-output
gate now also enforces per-level urgency wording; `/api/review` runs off the main thread; `GET /api/care-centres`.

**Not run in the build environment:** the real models, the LLM inside the app (no GPU / model download), the live
API call in gold_variants.py, and a real browser session (the frontend was compiled and its new sections rendered
against real backend JSON, not clicked through).

---

## Verified before delivery

**Quality gate:**
- `drishtix_iqa`'s own test suite: **54/54 unit tests pass**.
- Ran the real quality/enhancement pipeline on sample fundus phantoms —
  correct scores, correct PASS verdict, enhancement stages produced.
- Ran it on synthetically degraded images (severe blur, darkened) —
  correctly returns `RECAPTURE_REQUIRED` with specific, non-generic
  reasons and guidance.
- Exercised `services/quality_service.py` directly — confirmed
  `originalImage`/`enhancedImage` are valid base64 PNG data URIs, and
  `enhancedImage` is `None` (not a placeholder) when the gate blocks.

**Grad-CAM:**
- **Target layer verified from the actual model file**, not assumed
  (see "Files created" above for the full chain).
- Exercised `utils/mask_rendering.py`'s new Grad-CAM functions with a
  synthetic-but-structurally-realistic heatmap (a Gaussian "hot spot",
  standing in for real gradient output) — decoded the resulting PNGs
  and visually confirmed the JET colormap renders correctly and the
  overlay fades low-activation regions toward transparent rather than
  covering the retina.
- Exercised `GradCAMService.run()` end-to-end with a stubbed generator
  returning a real `GradCAMResult`-shaped object — confirmed valid
  base64 PNG data URIs, correct config values, correct field names.

**DRIVE vessel segmentation:**
- **Preprocessing convention (raw [0,255], not [0,1]) verified from the
  actual model file**, not assumed and not just taken from the supplied
  README.txt — see "Files created" above for the full config.json chain.
- **Exercised the full `VesselSegmentationService.run()` on a real
  sample fundus image, with only the TensorFlow model call stubbed out**
  — everything else executed for real: image decoding, resizing,
  **the FOV-detector reuse** (confirmed `fovMaskApplied: true` against
  a real detected FOV), thresholding, and overlay rendering. Decoded the
  resulting overlay PNG and visually confirmed the blue vessel overlay
  is correctly clipped to the retinal circle (FOV masking working) with
  the underlying fundus image still visible.
- Confirmed the full `ScreeningService.run()` control flow with all
  three models stubbed: `vessels` appears in the response, `pending`
  no longer lists `vessels`, and the vessel threshold parameter flows
  through from the top-level call correctly.

**Full pipeline control flow** (`ScreeningService.run()`), with the
TensorFlow-dependent classifier/segmentation/Grad-CAM/vessel model
stubbed out (this sandbox has no network access to install TensorFlow
or the npm registry, so nothing TF-dependent could be loaded for real
here):
- Confirmed a good image reaches the classifier/segmentation stub
  calls, and a bad image is blocked with the classifier and
  segmentation service called **zero times**.
- Confirmed Grad-CAM stubbed to fail leaves `prediction` and
  `segmentation` unaffected (failure isolation).
- Confirmed Grad-CAM stubbed to succeed receives the **exact same**
  `image_array` object and the **exact same** model instance used for
  prediction, and that the target class always equals the predicted
  grade.
- All edited/added backend `.py` files pass `python -m py_compile`.
- `Workstation.jsx`/`App.jsx`/`mockData.js` were manually re-read for
  structural correctness (JSX tag/brace/paren balance) since `npm
  install`/`npm run build` could not be run here.

## What could NOT be verified in this sandbox

No network access means TensorFlow and the npm registry were both
unreachable here. Concretely:

- **The actual `tf.GradientTape` gradient computation was never
  executed end-to-end** — `best_stage2.keras` could not be loaded with
  real TensorFlow. The architecture it targets was verified from the
  file itself; the surrounding control flow was verified by stubbing
  the model; the gradient math itself needs to run on your machine.
- **The spec's required regression test (§51 of the Grad-CAM brief) —
  running the same images through APTOS before and after this
  integration and diffing probabilities — could not be run here.** No
  weight-mutating call (`.set_weights(`, `.fit(`, `.compile(`) exists
  anywhere in this change outside `gradcam.py`'s own read-only
  `get_weights()` — so there is no code path by which this integration
  could change APTOS's output — but "should be unaffected by
  inspection" is not the same as a passing regression CSV. **Run
  `aptos_gradcam_regression.csv` yourself**: predict on a handful of
  real fundus images before and after pulling this change and confirm
  identical probabilities, before treating Grad-CAM as validated.
- `npm run build` was not run against any of the accumulated frontend
  changes (quality gate + Grad-CAM + DRIVE vessels).
- **The actual DRIVE `model.predict()` call was never executed with
  real TensorFlow either**, same reason as APTOS/Grad-CAM above. The
  architecture and preprocessing convention were verified from the
  model file itself; the surrounding service logic (FOV reuse,
  thresholding, rendering) was exercised for real with the model call
  stubbed — the forward pass itself needs to run on your machine.

## Limitations / honest caveats

- **The two verification gaps above are the most important caveats in
  this delivery** — the real gradient computation and the APTOS
  regression test both need to run on a machine with TensorFlow before
  a demo, and `npm run build` needs to run before relying on the UI.
- The quality/enhancement thresholds are, per the module's own
  documentation, **initial engineering values calibrated on synthetic
  degradations**, not real fundus camera output — re-run
  `drishtix_iqa/scripts/calibrate_quality.py` and `stress_test_quality.py`
  against your actual camera's images before a live demo, and adjust
  `backend/drishtix_iqa/config/quality_config.json` if needed.
- Segmentation quality is genuinely modest — Mean Dice 0.4874. Hard
  Exudates (0.62) and Optic Disc (0.94) are reasonably strong; Soft
  Exudates (0.10, only validated on 14/27 test images) is weak — the UI
  surfaces this via the Model Information panel rather than hiding it.
- Segmentation inference on CPU is slow (~1.3–5s); the quality engine
  adds roughly another ~0.3–1.1s; Grad-CAM adds one extra
  forward+backward pass on top of normal prediction (not yet benchmarked
  on real hardware here — record `gradcam.processingTimeMs` yourself).
- No evidence fusion or fovea localization yet, and vessel tortuosity
  was never part of this integration — all still marked "pending"
  throughout, per the no-fake-data rule.
- Combined Evidence view (the IDRiD "Combined" layer) does not include
  vessels — it stays lesion/anatomy-only, since the vessel overlay
  already has its own dedicated layer and combining all of them into
  one image would get visually overloaded fast (per the Grad-CAM
  brief's own §41 guidance on this).
- The DRIVE model's validation numbers (Dice 0.78) look stronger than
  IDRiD's (Dice 0.49), but they're not directly comparable — vessel
  segmentation (one broad, high-contrast structure) is a fundamentally
  easier task than five-way lesion segmentation (small, low-contrast,
  imbalanced classes). Don't present one as "better than" the other in
  a demo without that caveat.
- The enhanced image is deliberately **never** fed to any trained
  model — visualization/human-review only. Don't wire it into
  classifier/segmentation preprocessing without a separate validation.
- Grad-CAM explains only the APTOS classifier's predicted class. It is
  not lesion segmentation, is not fused into IDRiD or DRIVE, and does
  not influence the referral decision — the UI copy and this README
  both say so deliberately; don't let future edits blur that line.
- **No LLM provider is wired in yet, by design.** `_call_llm()` in
  `services/review_service.py` always returns `None` today, so every
  Review/Report is generated by the deterministic template — which is
  honest output, not a placeholder, but it's template prose, not an
  LLM's. See Part 4's "Wiring a real LLM provider later" for the exact
  one-function change needed once a provider is chosen.
- **No persistence layer exists in this project** (no database, no
  report-ID storage) — `/api/review` is stateless and regenerates the
  review from the facts POSTed to it each time. This means the spec's
  §41 report-immutability requirement (store the exact facts + narrative
  once, never silently regenerate a different one) isn't implemented
  yet. For today's deterministic-template path this is low-risk (the
  same facts always produce the same narrative), but it becomes a real
  gap the moment a non-deterministic LLM is wired in — the same
  screening could then produce a different narrative on each Report
  view. Worth adding simple storage (even a JSON file per report ID)
  before that happens.
- The Report view's `Print` button uses the browser's native print
  dialog with print-specific CSS (hides nav/buttons) rather than a
  generated PDF file — fine for a prototype demo, not a durable export
  format.
