import { useState, useRef, useEffect } from 'react'
import { DR_LEVELS, EVIDENCE_LAYERS } from '../data/mockData'
import { runScreening, getReview, getCareCentres } from '../api/screeningApi'
import { INDIAN_STATES } from '../data/indianStates'

const LAYER_LABELS = {
  original: 'Original', enhanced: 'Enhanced', vessels: 'Vessels',
  microaneurysms: 'Microaneurysms', haemorrhages: 'Haemorrhages',
  hardExudates: 'Hard Exudates', softExudates: 'Soft Exudates',
  opticDisc: 'Optic Disc', gradcam: 'Grad-CAM', combined: 'Combined',
}

// Layers backed by the IDRiD segmentation model — real once a screening
// result exists.
const SEGMENTATION_LAYERS = new Set(['microaneurysms', 'haemorrhages', 'hardExudates', 'softExudates', 'opticDisc'])

// Layers backed by a real implementation (IQA engine, either segmentation
// model, or Grad-CAM), as opposed to a stub interface that hasn't been
// trained yet.
const REAL_LAYERS = new Set([...SEGMENTATION_LAYERS, 'combined', 'enhanced', 'gradcam', 'vessels'])

function RetinaCanvas({ activeLayer, previewUrl, segmentation, quality, gradcam, vessels, recaptureRequired, onPickFile }) {
  const inputRef = useRef(null)

  if (!previewUrl) {
    return (
      <div className="canvas-upload" onClick={() => inputRef.current?.click()}>
        <svg width="46" height="46" viewBox="0 0 46 46" className="canvas-upload-icon">
          <circle cx="23" cy="23" r="21" fill="none" stroke="var(--line-hair)" strokeWidth="1.4" />
          <path d="M23 14v18M14 23h18" stroke="var(--coral)" strokeWidth="1.6" />
        </svg>
        <p>Upload a fundus image</p>
        <span className="mono canvas-upload-hint">JPEG, PNG or WebP</span>
        <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp"
          style={{ display: 'none' }}
          onChange={(e) => e.target.files?.[0] && onPickFile(e.target.files[0])} />
      </div>
    )
  }

  // Original always shows the actual uploaded file.
  if (activeLayer === 'original') {
    return (
      <div className="canvas-image-wrap">
        <img src={previewUrl} alt="Uploaded fundus" className="canvas-image" />
      </div>
    )
  }

  if (activeLayer === 'combined') {
    if (segmentation?.combinedImage) {
      return (
        <div className="canvas-image-wrap">
          <img src={segmentation.combinedImage} alt="Combined segmentation evidence" className="canvas-image" />
        </div>
      )
    }
    return (
      <div className="canvas-image-wrap">
        <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
        <div className="canvas-pending-overlay"><span className="mono">Run Analyze to see combined evidence</span></div>
      </div>
    )
  }

  if (activeLayer === 'enhanced') {
    if (quality?.enhancedImage) {
      return (
        <div className="canvas-image-wrap">
          <img src={quality.enhancedImage} alt="CLAHE + illumination-normalized + denoised fundus" className="canvas-image" />
        </div>
      )
    }
    if (recaptureRequired) {
      return (
        <div className="canvas-image-wrap">
          <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
          <div className="canvas-pending-overlay"><span className="mono">Enhancement skipped — image needs recapture first</span></div>
        </div>
      )
    }
    return (
      <div className="canvas-image-wrap">
        <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
        <div className="canvas-pending-overlay"><span className="mono">Run Analyze to see the enhanced image</span></div>
      </div>
    )
  }

  if (activeLayer === 'gradcam') {
    if (gradcam?.available) {
      return (
        <div className="canvas-image-wrap">
          <img src={gradcam.overlayImage} alt={`Grad-CAM attention for Level ${gradcam.targetClass} prediction`} className="canvas-image" />
        </div>
      )
    }
    if (gradcam && !gradcam.available) {
      return (
        <div className="canvas-image-wrap">
          <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
          <div className="canvas-pending-overlay"><span className="mono">AI attention visualization unavailable</span></div>
        </div>
      )
    }
    return (
      <div className="canvas-image-wrap">
        <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
        <div className="canvas-pending-overlay"><span className="mono">Run Analyze to see classifier attention</span></div>
      </div>
    )
  }

  if (activeLayer === 'vessels') {
    if (vessels?.overlayImage) {
      return (
        <div className="canvas-image-wrap">
          <img src={vessels.overlayImage} alt="DRIVE vessel segmentation" className="canvas-image" />
        </div>
      )
    }
    return (
      <div className="canvas-image-wrap">
        <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
        <div className="canvas-pending-overlay"><span className="mono">Run Analyze to see vessel evidence</span></div>
      </div>
    )
  }

  if (SEGMENTATION_LAYERS.has(activeLayer)) {
    const channel = segmentation?.channels?.[activeLayer]
    if (channel?.overlayImage) {
      return (
        <div className="canvas-image-wrap">
          <img src={channel.overlayImage} alt={`${LAYER_LABELS[activeLayer]} segmentation`} className="canvas-image" />
        </div>
      )
    }
    return (
      <div className="canvas-image-wrap">
        <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
        <div className="canvas-pending-overlay"><span className="mono">Run Analyze to see {LAYER_LABELS[activeLayer].toLowerCase()} evidence</span></div>
      </div>
    )
  }

  // Truly pending modules: vessels
  return (
    <div className="canvas-image-wrap">
      <img src={previewUrl} alt="Uploaded fundus" className="canvas-image is-dimmed" />
      <div className="canvas-pending-overlay">
        <span className="mono">{LAYER_LABELS[activeLayer]} — pending model integration</span>
      </div>
    </div>
  )
}

function StatRow({ label, value, sub }) {
  return (
    <div className="instrument-row">
      <span className="instrument-row-label">{label}</span>
      <span className="instrument-row-value mono">{value}{sub && <span className="instrument-row-sub"> {sub}</span>}</span>
      <style>{`
        .instrument-row { display: flex; justify-content: space-between; padding: 8px 0; border-top: 1px solid var(--line-hair); font-size: 12.5px; }
        .instrument-row:first-child { border-top: none; }
        .instrument-row-label { color: var(--text-muted); }
        .instrument-row-value { color: var(--text-primary); }
        .instrument-row-sub { color: var(--text-faint); font-size: 10.5px; }
      `}</style>
    </div>
  )
}

function PendingRow({ label }) {
  return (
    <div className="instrument-row is-pending">
      <span className="instrument-row-label">{label}</span>
      <span className="instrument-row-value mono">Pending</span>
      <style>{`
        .instrument-row { display: flex; justify-content: space-between; padding: 8px 0; border-top: 1px solid var(--line-hair); font-size: 12.5px; }
        .instrument-row:first-child { border-top: none; }
        .instrument-row-label { color: var(--text-muted); }
        .instrument-row-value { color: var(--text-faint); }
      `}</style>
    </div>
  )
}

function SpineItem({ label, value, pending }) {
  return (
    <div className="spine-item">
      <span className="spine-item-label">{label}</span>
      <span className="spine-item-value mono" style={pending ? { color: 'var(--text-faint)' } : undefined}>
        {pending ? 'Pending' : value}
      </span>
      <style>{`
        .spine-item { display: flex; flex-direction: column; align-items: center; gap: 3px; min-width: 90px; }
        .spine-item-label { font-size: 10.5px; color: var(--text-faint); }
        .spine-item-value { font-size: 12.5px; color: var(--text-primary); }
      `}</style>
    </div>
  )
}

function InfoCell({ label, value }) {
  return (
    <div className="info-cell">
      <span className="info-cell-label">{label}</span>
      <span className="info-cell-value">{value}</span>
      <style>{`
        .info-cell { display: flex; flex-direction: column; gap: 2px; }
        .info-cell-label { font-size: 9px; color: var(--text-faint); }
        .info-cell-value { font-size: 12.5px; color: var(--text-primary); }
      `}</style>
    </div>
  )
}

const STATUS_COPY = {
  PASS: { label: 'PASS', color: 'var(--moss)' },
  REVIEW_RECOMMENDED: { label: 'REVIEW RECOMMENDED', color: 'var(--amber)' },
  RECAPTURE_REQUIRED: { label: 'RECAPTURE REQUIRED', color: 'var(--rust)' },
}

function QualityAxisBar({ label, score, status }) {
  const color = status === 'GOOD' ? 'var(--moss)' : status === 'FAIR' ? 'var(--amber)' : 'var(--rust)'
  return (
    <div className="qaxis-row">
      <span className="qaxis-label">{label}</span>
      <div className="qaxis-track"><div className="qaxis-fill" style={{ width: `${score}%`, background: color }} /></div>
      <span className="qaxis-value mono">{score.toFixed(1)}</span>
      <style>{`
        .qaxis-row { display: grid; grid-template-columns: 110px 1fr 40px; align-items: center; gap: 10px; padding: 5px 0; }
        .qaxis-label { font-size: 11.5px; color: var(--text-muted); }
        .qaxis-track { height: 5px; background: var(--surface-raised); border-radius: 3px; overflow: hidden; }
        .qaxis-fill { height: 100%; }
        .qaxis-value { font-size: 10.5px; color: var(--text-faint); text-align: right; }
      `}</style>
    </div>
  )
}

// The quality gate: DrishtiX IQA runs before either trained model, on every
// upload. On RECAPTURE_REQUIRED it is the entire result — no grade, no
// lesion map, because an ungradable image is a terminal outcome, not a
// low-confidence prediction (see drishtix_iqa/README_IQA.md).
function QualityGatePanel({ quality }) {
  if (!quality) return null
  const q = quality.quality
  const statusInfo = STATUS_COPY[q.status] || { label: q.status, color: 'var(--text-faint)' }
  const dims = q.dimensionScores

  return (
    <div className={`panel quality-panel ${q.status === 'RECAPTURE_REQUIRED' ? 'is-blocking' : ''}`}>
      <div className="quality-header">
        <h2>Image quality gate</h2>
        <span className="quality-status-pill mono" style={{ color: statusInfo.color, borderColor: statusInfo.color }}>
          {statusInfo.label}
        </span>
      </div>

      <div className="quality-body">
        <div className="quality-score-block">
          <span className="quality-score-big">{q.overallScore.toFixed(1)}</span>
          <span className="quality-score-sub mono">/ 100</span>
        </div>
        <div className="quality-axes">
          <QualityAxisBar label="Focus" score={dims.focus} status={q.focus.status} />
          <QualityAxisBar label="Illumination" score={dims.illumination} status={q.illumination.status} />
          <QualityAxisBar label="Field of view" score={dims.fov} status={q.fov.status} />
          <QualityAxisBar label="Retinal visibility" score={dims.retinal_visibility} status={q.retinalVisibility.status} />
        </div>
      </div>

      {q.status === 'RECAPTURE_REQUIRED' ? (
        <div className="quality-recapture">
          <p className="quality-recapture-title mono">Not suitable for AI screening — recapture required</p>
          <ul className="quality-reasons">
            {quality.recapture.reasons.map((r, i) => <li key={i}>{r}</li>)}
          </ul>
          {quality.recapture.guidance.length > 0 && (
            <ul className="quality-guidance mono">
              {quality.recapture.guidance.map((g, i) => <li key={i}>→ {g}</li>)}
            </ul>
          )}
        </div>
      ) : (
        <p className="mono quality-caption">
          {quality.enhancedImage
            ? 'Enhancement (CLAHE + illumination normalization + denoising) applied for visualization. DR classification and segmentation still run on the original image.'
            : 'All quality dimensions within range.'}
        </p>
      )}

      <p className="mono quality-disclaimer">
        Algorithmic fundus image quality assessment — not clinically validated. Thresholds are initial engineering values.
      </p>

      <style>{`
        .quality-panel { margin-top: 14px; }
        .quality-panel.is-blocking { border-color: var(--rust); border-width: 1.5px; }
        .quality-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
        .quality-header h2 { margin: 0; }
        .quality-status-pill { font-size: 10.5px; letter-spacing: 0.06em; padding: 4px 10px; border-radius: 12px; border: 1px solid; }
        .quality-body { display: flex; gap: 22px; align-items: center; }
        .quality-score-block { display: flex; align-items: baseline; gap: 4px; min-width: 78px; }
        .quality-score-big { font-size: 26px; font-weight: 700; color: var(--text-primary); }
        .quality-score-sub { font-size: 11px; color: var(--text-faint); }
        .quality-axes { flex: 1; }
        .quality-recapture { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--line-hair); }
        .quality-recapture-title { font-size: 11.5px; color: var(--rust); letter-spacing: 0.04em; margin: 0 0 8px; }
        .quality-reasons { margin: 0 0 10px; padding-left: 18px; font-size: 12.5px; color: var(--text-primary); }
        .quality-reasons li { margin-bottom: 4px; }
        .quality-guidance { margin: 0; padding-left: 0; list-style: none; font-size: 11.5px; color: var(--text-muted); }
        .quality-guidance li { margin-bottom: 3px; }
        .quality-caption { font-size: 10.5px; color: var(--text-faint); margin: 14px 0 0; }
        .quality-disclaimer { font-size: 9px; color: var(--text-faint); margin: 8px 0 0; opacity: 0.8; }
      `}</style>
    </div>
  )
}

// AI Attention Investigation — Grad-CAM for the predicted class only.
// Deliberately never called a lesion map: it explains the APTOS
// classifier's own prediction, nothing more (see models/gradcam.py).
function GradCAMPanel({ gradcam, prediction }) {
  if (!gradcam) return null

  return (
    <div className="panel gradcam-panel">
      <div className="quality-header">
        <h2>AI attention investigation</h2>
        {gradcam.available && <span className="quality-status-pill mono" style={{ color: 'var(--cyan)', borderColor: 'var(--cyan)' }}>GRAD-CAM</span>}
      </div>

      {gradcam.available ? (
        <>
          <p className="gradcam-summary">
            Predicted <strong>Level {gradcam.targetClass} — {gradcam.targetLabel}</strong>{' '}
            <span className="mono">({(gradcam.classProbability * 100).toFixed(1)}%)</span>.
            Highlighted regions indicate areas that contributed more strongly to this prediction.
          </p>
          <div className="gradcam-legend mono">
            <span>Lower attention</span>
            <div className="gradcam-legend-bar" />
            <span>Higher attention</span>
          </div>
          <p className="mono quality-disclaimer">
            Grad-CAM is an AI attention visualization and does not constitute lesion detection or clinical diagnosis.
            It explains the APTOS classifier's prediction only — it is not IDRiD's lesion segmentation.
          </p>
        </>
      ) : (
        <p className="gradcam-summary">
          AI attention visualization unavailable for this image{gradcam.error ? ':' : '.'}
          {gradcam.error && <span className="mono gradcam-error"> {gradcam.error}</span>}
          {' '}The DR prediction above is unaffected.
        </p>
      )}

      <style>{`
        .gradcam-panel { margin-top: 14px; }
        .gradcam-summary { font-size: 12.5px; color: var(--text-primary); line-height: 1.5; margin: 4px 0 12px; }
        .gradcam-legend { display: flex; align-items: center; gap: 8px; font-size: 10px; color: var(--text-faint); margin-bottom: 10px; }
        .gradcam-legend-bar { flex: 1; max-width: 140px; height: 6px; border-radius: 3px; background: linear-gradient(90deg, #2b2fb0, #2ea8c9, #e8d23a, #e87a1c, #c0392b); }
        .gradcam-error { color: var(--text-muted); }
      `}</style>
    </div>
  )
}

const PRIORITY_COPY = {
  HIGH: { label: 'HIGH PRIORITY', color: 'var(--rust)' },
  RECAPTURE: { label: 'RECAPTURE', color: 'var(--rust)' },
  STANDARD: { label: 'STANDARD', color: 'var(--moss)' },
}

function FactRow({ label, value }) {
  return (
    <div className="fact-row">
      <span className="fact-row-label mono">{label}</span>
      <span className="fact-row-value mono">{value}</span>
    </div>
  )
}

// Plain statement of where the on-screen text came from (and why it is a template if so).
function sourceNote(g) {
  if (g.method === 'llm-validated') {
    return 'Written by the local language model; every number and claim was checked against the facts above before display.'
  }
  const why = g.llm?.enabled && g.llm.fallbackReason ? ` Template shown instead of model text (${g.llm.fallbackReason}).` : ''
  return `Generated from verified facts by a deterministic template.${why}`
}

// Care centres come from a curated, human-verified list — never from the language model.
function CareCentres({ initial, note }) {
  const [state, setState] = useState('')
  const [centres, setCentres] = useState(initial || [])
  const [msg, setMsg] = useState(note)
  const [loading, setLoading] = useState(false)
  useEffect(() => { setCentres(initial || []); setMsg(note) }, [initial, note])

  async function onChange(e) {
    const next = e.target.value
    setState(next)
    setLoading(true)
    try {
      const d = await getCareCentres(next)
      setCentres(d.centres)
      setMsg(d.note)
    } catch (err) {
      setMsg(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="report-section">
      <p className="fact-section-label mono">WHERE TO GET AN EYE EXAMINATION</p>
      <select className="state-select mono" value={state} onChange={onChange} aria-label="Filter care centres by state">
        <option value="">Any state</option>
        {INDIAN_STATES.map((st) => <option key={st} value={st}>{st}</option>)}
      </select>
      {loading && <p className="mono review-loading">Loading…</p>}
      {centres.map((c) => (
        <div key={c.id} className="centre-row">
          <span className="centre-name">{c.name}</span>
          <span className="mono centre-meta">{c.city}, {c.state}</span>
          {!c.verified && <span className="mono centre-unverified">Unverified — confirm details before visiting</span>}
          {c.website && <a className="mono centre-meta" href={c.website} target="_blank" rel="noreferrer">{c.website}</a>}
        </div>
      ))}
      {!centres.length && msg && <p className="mono review-loading">{msg}</p>}
    </div>
  )
}

// CLINICAL REVIEW — synthesizes everything already computed above into one
// scannable panel. Deliberately visually distinct sections for FACTS
// (bordered, mono numbers straight from the backend) vs AI-GENERATED
// SUMMARY (a soft highlighted block) — per the spec's explicit requirement
// that the two never blur together. The narrative itself, whichever path
// generated it, has already passed fact-grounding validation server-side;
// this panel never recomputes or rewords it.
function ReviewPanel({ reviewData, reviewStatus, reviewError, quality, prediction, onOpenReport }) {
  if (!prediction) return null

  return (
    <div className="panel review-panel" id="review-section">
      <div className="quality-header">
        <h2>Clinical review</h2>
        <span className="mono review-subtitle">AI-assisted screening synthesis</span>
      </div>

      {reviewData && (
        <div className="review-priority-row">
          <span
            className="quality-status-pill mono"
            style={{ color: (PRIORITY_COPY[reviewData.review.reviewPriority] || {}).color, borderColor: (PRIORITY_COPY[reviewData.review.reviewPriority] || {}).color }}
          >
            {(PRIORITY_COPY[reviewData.review.reviewPriority] || {}).label || reviewData.review.reviewPriority}
          </span>
        </div>
      )}

      <div className="review-facts">
        <p className="fact-section-label mono">FACTS</p>
        <FactRow label="Image quality" value={quality ? `${quality.quality.overallScore} / 100 — ${quality.quality.status}` : '—'} />
        <FactRow label="DR classification" value={`Level ${prediction.grade} — ${prediction.label} (${(prediction.probabilities[String(prediction.grade)] * 100).toFixed(1)}%)`} />
        <FactRow label="Referral (probability-based)" value={prediction.referable ? 'REFERABLE' : 'NON-REFERABLE'} />
        {reviewData?.review.patientGuidance && <FactRow label="Recommended action" value={reviewData.review.patientGuidance.urgency.text} />}
      </div>

      {reviewStatus === 'loading' && <p className="mono review-loading">Generating grounded synthesis from verified evidence…</p>}
      {reviewStatus === 'error' && <p className="mono review-loading" style={{ color: 'var(--rust)' }}>AI narrative synthesis unavailable ({reviewError}). Deterministic evidence above is unaffected.</p>}

      {reviewData && (
        <>
          <p className="fact-section-label mono" style={{ marginTop: 16 }}>AI-GENERATED SUMMARY</p>
          <div className="review-ai-block">
            <p className="review-ai-text">{reviewData.review.summary}</p>
            <p className="mono review-ai-source">{sourceNote(reviewData.grounding)}</p>
          </div>

          {reviewData.review.patientExplanation && (
            <>
              <p className="fact-section-label mono" style={{ marginTop: 16 }}>PLAIN-LANGUAGE EXPLANATION (FOR THE PATIENT)</p>
              <div className="review-ai-block">
                <p className="review-ai-text">{reviewData.review.patientExplanation}</p>
                {reviewData.review.patientGuidance?.reviewStatus === 'DRAFT_NEEDS_CLINICAL_REVIEW' && (
                  <p className="mono review-ai-source">Guidance wording is a draft pending clinical review.</p>
                )}
              </div>
            </>
          )}

          <ul className="review-findings">
            {reviewData.review.keyFindings.map((f, i) => <li key={i}>{f}</li>)}
          </ul>

          <button className="btn-secondary" style={{ marginTop: 12 }} onClick={onOpenReport}>Open full report →</button>
        </>
      )}

      <p className="mono quality-disclaimer" style={{ marginTop: 14 }}>
        AI-assisted screening — not a standalone medical diagnosis. Ophthalmologist confirmation is required.
      </p>

      <style>{`
        .review-panel { margin-top: 14px; }
        .review-subtitle { font-size: 10.5px; color: var(--text-faint); }
        .review-priority-row { margin-bottom: 14px; }
        .fact-section-label { font-size: 10px; letter-spacing: 0.08em; color: var(--text-faint); margin: 0 0 6px; }
        .fact-row { display: flex; justify-content: space-between; padding: 6px 0; border-top: 1px solid var(--line-hair); font-size: 12px; }
        .fact-row-label { color: var(--text-muted); }
        .fact-row-value { color: var(--text-primary); }
        .review-loading { font-size: 11.5px; color: var(--text-faint); margin: 10px 0; }
        .review-ai-block { background: var(--surface-raised); border-radius: var(--radius-md); padding: 14px 16px; border-left: 2px solid var(--cyan); }
        .review-ai-text { font-size: 13px; line-height: 1.6; color: var(--text-primary); margin: 0; }
        .review-ai-source { font-size: 9.5px; color: var(--text-faint); margin: 8px 0 0; }
        .review-findings { margin: 12px 0 0; padding-left: 18px; font-size: 12px; color: var(--text-muted); }
        .review-findings li { margin-bottom: 5px; }
      `}</style>
    </div>
  )
}

// SCREENING REPORT — the final document view. Reuses reviewData entirely
// (never calls the LLM a second time, per spec §48) and re-presents the
// same facts in a print-friendly, section-headed layout.
function ReportPanel({ reviewData, quality, prediction, segmentation, vessels, gradcam, model }) {
  if (!reviewData || !prediction) return null
  const r = reviewData.review

  return (
    <div className="panel report-panel" id="report-section">
      <div className="report-print-bar">
        <h2 style={{ margin: 0 }}>DrishtiX AI screening report</h2>
        <button className="btn-secondary" onClick={() => window.print()}>Print</button>
      </div>
      <p className="mono review-subtitle">AI-assisted screening record — not a standalone medical diagnosis</p>

      <div className="report-section">
        <p className="fact-section-label mono">SCREENING RESULT</p>
        <FactRow label="Image quality" value={`${quality.quality.overallScore} / 100 — ${quality.quality.status}`} />
        <FactRow label="DR severity" value={`Level ${prediction.grade} — ${prediction.label}`} />
        <FactRow label="Grade-based referral" value={prediction.grade >= 2 ? 'REFERABLE' : 'NON-REFERABLE'} />
        <FactRow label="Probability-based referral" value={prediction.referable ? 'REFERABLE' : 'NON-REFERABLE'} />
        {r.patientGuidance && <FactRow label="Recommended action" value={r.patientGuidance.urgency.text} />}
      </div>

      <div className="report-section">
        <p className="fact-section-label mono">DR CLASSIFICATION — {model?.name}</p>
        {DR_LEVELS.map((lvl, i) => (
          <FactRow key={i} label={lvl.label} value={`${(prediction.probabilities[String(i)] * 100).toFixed(1)}%`} />
        ))}
        <FactRow label="Referral probability" value={`${(prediction.referableProbability * 100).toFixed(1)}%`} />
      </div>

      {segmentation && (
        <div className="report-section">
          <p className="fact-section-label mono">RETINAL SEGMENTATION — IDRiD</p>
          <FactRow label="Microaneurysms" value={`${segmentation.channels.microaneurysms.pixelCount.toLocaleString()} px`} />
          <FactRow label="Haemorrhages" value={`${segmentation.channels.haemorrhages.pixelCount.toLocaleString()} px`} />
          <FactRow label="Hard Exudates" value={`${segmentation.channels.hardExudates.pixelCount.toLocaleString()} px`} />
          <FactRow label="Soft Exudates" value={`${segmentation.channels.softExudates.pixelCount.toLocaleString()} px`} />
          <FactRow label="Optic Disc" value={segmentation.channels.opticDisc.pixelCount > 0 ? 'Detected' : 'Not detected'} />
        </div>
      )}

      {vessels && (
        <div className="report-section">
          <p className="fact-section-label mono">VESSEL ANALYSIS — DRIVE</p>
          <FactRow label="Predicted vessel coverage" value={`${vessels.fovMaskApplied ? vessels.areaPercentOfFov : vessels.areaPercentOfCanvas}% ${vessels.fovMaskApplied ? 'of FOV' : 'of canvas'}`} />
        </div>
      )}

      <div className="report-section">
        <p className="fact-section-label mono">AI ATTENTION — GRAD-CAM</p>
        <FactRow label="Available" value={gradcam?.available ? 'Yes' : 'No'} />
        {gradcam?.available && <FactRow label="Target" value={`Level ${gradcam.targetClass} — ${gradcam.targetLabel}`} />}
      </div>

      <div className="report-section">
        <p className="fact-section-label mono">AI-GENERATED SCREENING SUMMARY</p>
        <div className="review-ai-block">
          <p className="review-ai-text">{r.summary}</p>
        </div>
        <p className="mono review-ai-source">{sourceNote(reviewData.grounding)}</p>
      </div>

      {r.patientExplanation && (
        <div className="report-section">
          <p className="fact-section-label mono">PLAIN-LANGUAGE EXPLANATION</p>
          <div className="review-ai-block">
            <p className="review-ai-text">{r.patientExplanation}</p>
          </div>
        </div>
      )}

      <div className="report-section">
        <p className="fact-section-label mono">REVIEW / REFERRAL</p>
        <p className="review-ai-text" style={{ fontSize: 12.5 }}>{r.referralExplanation}</p>
      </div>

      {r.patientGuidance && (
        <>
          <div className="report-section">
            <p className="fact-section-label mono">TAKING CARE OF YOUR EYES</p>
            <ul className="review-findings">
              {r.patientGuidance.lifestyle.map((t, i) => <li key={i}>{t}</li>)}
            </ul>
          </div>

          <div className="report-section">
            <p className="fact-section-label mono">WARNING SIGNS</p>
            <ul className="review-findings">
              {r.patientGuidance.warningSigns.map((t, i) => <li key={i}>{t}</li>)}
            </ul>
            <p className="review-ai-text warning-action">{r.patientGuidance.warningSignsAction}</p>
          </div>

          {(r.patientGuidance.careCentres.length > 0 || r.patientGuidance.centresNote) && (
            <CareCentres initial={r.patientGuidance.careCentres} note={r.patientGuidance.centresNote} />
          )}

          {r.patientGuidance.reviewStatus === 'DRAFT_NEEDS_CLINICAL_REVIEW' && (
            <p className="mono review-ai-source">Guidance wording is a draft pending clinical review.</p>
          )}
        </>
      )}

      <div className="report-section">
        <p className="fact-section-label mono">LIMITATIONS</p>
        <ul className="review-findings">
          {r.limitations.map((l, i) => <li key={i}>{l}</li>)}
        </ul>
      </div>

      <p className="mono quality-disclaimer">
        AI-assisted screening — not a standalone medical diagnosis. Ophthalmologist confirmation is required.
      </p>

      <style>{`
        .report-panel { margin-top: 14px; }
        .report-print-bar { display: flex; justify-content: space-between; align-items: center; }
        .report-section { margin-top: 16px; padding-top: 12px; border-top: 1px solid var(--line-hair); }
        .warning-action { font-size: 12.5px; font-weight: 600; margin: 8px 0 0; }
        .state-select { background: var(--surface-raised); color: var(--text-primary); border: 1px solid var(--line-hair); border-radius: var(--radius-sm); padding: 6px 8px; font-size: 11.5px; margin-bottom: 8px; }
        .centre-row { display: flex; flex-direction: column; gap: 2px; padding: 8px 0; border-top: 1px solid var(--line-hair); font-size: 12.5px; }
        .centre-name { color: var(--text-primary); font-weight: 600; }
        .centre-meta { font-size: 11px; color: var(--text-muted); }
        .centre-unverified { font-size: 10.5px; color: var(--amber); }
        @media print {
          .state-select { display: none; }
          .app-shell > *:not(.app-main) { display: none; }
          .ws > *:not(.report-panel) { display: none; }
          .btn-secondary, .btn-primary { display: none; }
        }
      `}</style>
    </div>
  )
}

export default function Workstation({ onBackToDashboard, onStageProgress, activeStage }) {
  const [activeLayer, setActiveLayer] = useState('original')
  const [file, setFile] = useState(null)
  const newImageInputRef = useRef(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [status, setStatus] = useState('idle') // idle | analyzing | recapture | done | error
  const [result, setResult] = useState(null)
  const [errorMsg, setErrorMsg] = useState(null)

  function handlePickFile(f) {
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
    setResult(null)
    setStatus('idle')
    setErrorMsg(null)
    setActiveLayer('original')
    onStageProgress?.(['input'])
  }

  async function handleAnalyze() {
    if (!file) return
    setStatus('analyzing')
    setErrorMsg(null)
    try {
      const data = await runScreening(file)
      setResult(data)
      if (data.downstreamReady === false) {
        // Quality gate blocked the image — no classifier/segmentation ran.
        setStatus('recapture')
        onStageProgress?.(['input', 'quality'])
      } else {
        setStatus('done')
        const stages = ['input', 'quality']
        if (data.quality?.enhancedImage) stages.push('enhance')
        if (data.prediction) stages.push('analyze', 'grade')
        if (data.gradcam?.available) stages.push('explain')
        onStageProgress?.(stages)
      }
    } catch (e) {
      setErrorMsg(e.message)
      setStatus('error')
    }
  }

  const prediction = result?.prediction
  const model = result?.model
  const segmentation = result?.segmentation
  const segError = result?.segmentationError
  const vessels = result?.vessels
  const vesselsError = result?.vesselsError
  const [reviewData, setReviewData] = useState(null)
  const [reviewStatus, setReviewStatus] = useState('idle') // idle | loading | done | error
  const [reviewError, setReviewError] = useState(null)

  // One review call per completed screening — never re-called just because
  // the user switches evidence layers or opens the report (spec §48).
  useEffect(() => {
    if (status !== 'done' || !result) {
      setReviewData(null)
      setReviewStatus('idle')
      return
    }
    let cancelled = false
    setReviewStatus('loading')
    setReviewError(null)
    getReview(result)
      .then((data) => {
        if (cancelled) return
        setReviewData(data)
        setReviewStatus('done')
        // Review and Report are real stages too: tick them once the review exists.
        onStageProgress?.((prev) => Array.from(new Set([...prev, 'review', 'report'])))
      })
      .catch((e) => { if (!cancelled) { setReviewError(e.message); setReviewStatus('error') } })
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status, result])

  // Clicking Review / Report in the rail scrolls to that section.
  useEffect(() => {
    const id = { review: 'review-section', report: 'report-section' }[activeStage]
    if (id) document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' })
  }, [activeStage, reviewData])
  const quality = result?.quality
  const gradcam = result?.gradcam
  const recaptureRequired = status === 'recapture'

  return (
    <div className="ws">
      <header className="ws-header">
        <button className="link-back mono" onClick={onBackToDashboard}>← Observatory</button>
        <div className="ws-title-row">
          <div>
            <h1>New screening</h1>
            <p className="mono ws-sub">
              {status === 'idle' && !previewUrl && 'AWAITING FUNDUS IMAGE'}
              {status === 'idle' && previewUrl && 'READY TO ANALYZE'}
              {status === 'analyzing' && 'CHECKING IMAGE QUALITY…'}
              {status === 'recapture' && 'RECAPTURE REQUIRED'}
              {status === 'done' && 'ANALYSIS COMPLETE'}
              {status === 'error' && 'ANALYSIS FAILED'}
            </p>
          </div>
          {previewUrl && status !== 'analyzing' && (
            <div className="ws-header-actions">
              <button className="btn-secondary" onClick={() => newImageInputRef.current?.click()}>
                New image
              </button>
              <input ref={newImageInputRef} type="file" accept="image/jpeg,image/png,image/webp"
                style={{ display: 'none' }}
                onChange={(e) => e.target.files?.[0] && handlePickFile(e.target.files[0])} />
              <button className="btn-primary" onClick={handleAnalyze}>
                {status === 'done' ? 'Re-analyze' : 'Analyze'}
              </button>
            </div>
          )}
          {status === 'analyzing' && <div className="ws-quality-pill">Analyzing… (quality → DR grade + segmentation)</div>}
        </div>
      </header>

      {status === 'error' && (
        <div className="panel error-panel">{errorMsg}</div>
      )}

      {quality && <QualityGatePanel quality={quality} />}

      <div className="ws-grid">
        {/* Central retinal workspace */}
        <div className="panel canvas-panel">
          <div className="canvas-frame">
            <RetinaCanvas activeLayer={activeLayer} previewUrl={previewUrl} segmentation={segmentation} quality={quality} gradcam={gradcam} vessels={vessels} recaptureRequired={recaptureRequired} onPickFile={handlePickFile} />
          </div>
          <div className="layer-strip">
            {EVIDENCE_LAYERS.map((l) => {
              const isReal = REAL_LAYERS.has(l) || l === 'original'
              return (
                <button key={l} className={`layer-chip ${activeLayer === l ? 'is-active' : ''} ${!isReal ? 'is-pending' : ''}`}
                  onClick={() => setActiveLayer(l)}>
                  {LAYER_LABELS[l]}
                  {!isReal && <span className="pending-dot" />}
                </button>
              )
            })}
          </div>
          <p className="mono canvas-caption">
            AI segmentation evidence — distinct from DR severity classification and from Grad-CAM attention.
          </p>
        </div>

        {/* Clinical feature readouts — real segmentation stats once analyzed */}
        <div className="panel readout-instrument">
          <h2>Clinical features</h2>
          <div className="instrument-rows">
            {segmentation ? (
              <>
                <StatRow label="Microaneurysms" value={`${segmentation.channels.microaneurysms.pixelCount} px`} sub={`${segmentation.channels.microaneurysms.areaPercent}%`} />
                <StatRow label="Haemorrhages" value={`${segmentation.channels.haemorrhages.pixelCount} px`} sub={`${segmentation.channels.haemorrhages.areaPercent}%`} />
                <StatRow label="Hard Exudates" value={`${segmentation.channels.hardExudates.pixelCount} px`} sub={`${segmentation.channels.hardExudates.areaPercent}%`} />
                <StatRow label="Soft Exudates" value={`${segmentation.channels.softExudates.pixelCount} px`} sub={`${segmentation.channels.softExudates.areaPercent}%`} />
                <StatRow label="Optic Disc" value={segmentation.channels.opticDisc.pixelCount > 0 ? 'Detected' : 'Not detected'} />
              </>
            ) : segError ? (
              <p className="instrument-note mono" style={{ color: 'var(--rust)' }}>Segmentation failed: {segError}</p>
            ) : (
              <>
                <PendingRow label="Microaneurysms" />
                <PendingRow label="Haemorrhages" />
                <PendingRow label="Hard Exudates" />
                <PendingRow label="Soft Exudates" />
                <PendingRow label="Optic Disc" />
              </>
            )}
            {vessels ? (
              <StatRow
                label="Vessel density"
                value={`${vessels.pixelCount} px`}
                sub={vessels.fovMaskApplied ? `${vessels.areaPercentOfFov}% of FOV` : `${vessels.areaPercentOfCanvas}%`}
              />
            ) : vesselsError ? (
              <p className="instrument-note mono" style={{ color: 'var(--rust)' }}>Vessel segmentation failed: {vesselsError}</p>
            ) : (
              <PendingRow label="Vessel density" />
            )}
            <PendingRow label="Vessel tortuosity" />
          </div>
          <p className="instrument-note mono">
            {segmentation || vessels
              ? 'Pixel counts and area% are of the model canvas (or detected FOV region for vessels) — not physical retinal area or millimeters.'
              : 'Lesion and vessel evidence populate after Analyze. Vessel tortuosity is not yet implemented.'}
          </p>
        </div>
      </div>

      {/* DR severity spectrum */}
      <div className="panel spectrum-panel">
        <h2>DR severity</h2>
        <p className="mono section-subnote">DR SEVERITY CLASSIFICATION — separate model from the segmentation evidence above</p>
        <div className="spectrum">
          <div className="spectrum-track">
            {DR_LEVELS.map((l) => (
              <div key={l.level} className="spectrum-seg" style={{
                background: l.level === 0 ? 'var(--moss)' : l.level <= 1 ? 'var(--amber)' : 'var(--rust)',
                opacity: 0.22,
              }} />
            ))}
            {prediction && (
              <div className="spectrum-marker" style={{ left: `${(prediction.grade + 0.5) / 5 * 100}%` }}>
                <div className="spectrum-marker-dot" />
              </div>
            )}
          </div>
          <div className="spectrum-labels mono">
            {DR_LEVELS.map((l) => <span key={l.level}>{l.label}</span>)}
          </div>
        </div>
        {prediction ? (
          <>
            <div className="spectrum-result">
              <span className="spectrum-level">Level {prediction.grade}</span>
              <span className="spectrum-sub">{prediction.label}</span>
              <span className="mono spectrum-confidence">
                Referral probability {(prediction.referableProbability * 100).toFixed(1)}%
              </span>
            </div>
            <div className="prob-bars">
              {DR_LEVELS.map((l) => (
                <div key={l.level} className="prob-row">
                  <span className="mono prob-label">P{l.level}</span>
                  <div className="prob-track">
                    <div className="prob-fill" style={{ width: `${prediction.probabilities[String(l.level)] * 100}%` }} />
                  </div>
                  <span className="mono prob-value">{(prediction.probabilities[String(l.level)] * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
            <p className="mono spectrum-caveat">
              Model probability, not a clinically calibrated confidence.
            </p>
          </>
        ) : (
          <p className="mono spectrum-empty">
            {recaptureRequired
              ? 'Blocked by the image quality gate — see reasons above, then recapture.'
              : 'Upload an image and run Analyze to see a prediction.'}
          </p>
        )}
      </div>

      {prediction && <GradCAMPanel gradcam={gradcam} prediction={prediction} />}

      {/* Evidence Spine */}
      <div className="panel spine-panel">
        <h2>Evidence spine</h2>
        <div className="spine">
          <div className="spine-root">
            <span className="spine-level-badge">{prediction ? `Level ${prediction.grade}` : '—'}</span>
            <span className="spine-level-label">{prediction ? prediction.label : 'No prediction yet'}</span>
          </div>
          <div className="spine-line" />
          <div className="spine-branches">
            <SpineItem label="Microaneurysms" pending={!segmentation} value={segmentation && `${segmentation.channels.microaneurysms.pixelCount} px`} />
            <SpineItem label="Haemorrhages" pending={!segmentation} value={segmentation && `${segmentation.channels.haemorrhages.pixelCount} px`} />
            <SpineItem label="Hard Exudates" pending={!segmentation} value={segmentation && `${segmentation.channels.hardExudates.pixelCount} px`} />
            <SpineItem label="Soft Exudates" pending={!segmentation} value={segmentation && `${segmentation.channels.softExudates.pixelCount} px`} />
            <SpineItem label="Optic Disc" pending={!segmentation} value={segmentation && (segmentation.channels.opticDisc.pixelCount > 0 ? 'Detected' : 'Not detected')} />
            <SpineItem label="Vessel findings" pending={!vessels} value={vessels && `${vessels.areaPercentOfFov ?? vessels.areaPercentOfCanvas}%`} />
            <SpineItem label="Grad-CAM attention" pending={!gradcam?.available} value={gradcam?.available && `Level ${gradcam.targetClass}`} />
          </div>
          <div className="spine-line" />
          {prediction ? (
            <div className={`spine-outcome ${prediction.referable ? 'is-referable' : 'is-clear'}`}>
              {prediction.referable ? 'REFERABLE' : 'NON-REFERABLE'}
            </div>
          ) : recaptureRequired ? (
            <div className="spine-outcome is-referable">RECAPTURE REQUIRED</div>
          ) : (
            <div className="spine-outcome is-pending">AWAITING ANALYSIS</div>
          )}
        </div>
        <p className="mono spine-caption">
          The referral outcome above is driven by DR classification alone. Segmentation evidence is
          shown for clinical review and does not itself determine the DR grade or referral decision.
        </p>
      </div>

      {/* Referral result */}
      {prediction && (
        <div className={`panel referral-panel ${prediction.referable ? 'is-referable' : 'is-clear'}`}>
          <div>
            <span className="referral-level">Level {prediction.grade} — {prediction.label}</span>
            <span className="referral-verdict">{prediction.referable ? 'Referable' : 'Non-referable'}</span>
          </div>
          <p className="referral-recommendation">
            {prediction.referable ? 'Ophthalmologist confirmation is required.' : 'Routine follow-up screening recommended.'}
          </p>
          <p className="mono referral-disclaimer">{result.disclaimer || 'AI-assisted screening — not a standalone medical diagnosis. Ophthalmologist confirmation is required.'}</p>
        </div>
      )}

      <ReviewPanel
        reviewData={reviewData}
        reviewStatus={reviewStatus}
        reviewError={reviewError}
        quality={quality}
        prediction={prediction}
        onOpenReport={() => document.getElementById('report-section')?.scrollIntoView({ behavior: 'smooth' })}
      />

      {/* Model information — separate from the individual patient result */}
      <div className="panel model-info-panel">
        <h2>DR classifier — model information</h2>
        <div className="model-info-grid mono">
          <InfoCell label="Model" value={model?.name || 'APTOS EfficientNetB0'} />
          <InfoCell label="Version" value={model?.version || 'stage2-epoch5'} />
          <InfoCell label="Status" value={model?.status || 'research-prototype'} />
          <InfoCell label="Inference time" value={result ? `${result.inferenceTimeMs} ms` : '—'} />
          <InfoCell label="Validation accuracy" value="71.49%" />
          <InfoCell label="Validation macro F1" value="0.5719" />
          <InfoCell label="Validation sensitivity" value="90.94%" />
          <InfoCell label="Validation specificity" value="88.97%" />
          <InfoCell label="Referral operating point" value="0.30" />
        </div>
      </div>

      <div className="panel model-info-panel">
        <h2>IDRiD segmentation — model information</h2>
        <div className="model-info-grid mono">
          <InfoCell label="Model" value={segmentation?.model || 'IDRiD EfficientNetB0 U-Net'} />
          <InfoCell label="Status" value={segmentation?.status || 'research-prototype'} />
          <InfoCell label="Inference time" value={result?.segmentationInferenceTimeMs ? `${result.segmentationInferenceTimeMs} ms` : '—'} />
          <InfoCell label="Segmentation threshold" value={segmentation ? segmentation.threshold : '0.50'} />
          <InfoCell label="Test mean Dice" value="0.4874" />
          <InfoCell label="Test mean IoU" value="0.3826" />
          <InfoCell label="Microaneurysms Dice" value="0.4058" />
          <InfoCell label="Haemorrhages Dice" value="0.3715" />
          <InfoCell label="Hard Exudates Dice" value="0.6188" />
          <InfoCell label="Soft Exudates Dice" value="0.1033*" />
          <InfoCell label="Optic Disc Dice" value="0.9378" />
        </div>
        <p className="instrument-note mono">
          *Soft exudates evaluated on 14/27 official IDRiD test images (only 14 had annotations).
          All figures are held-out test-set metrics for documentation — not this patient's confidence,
          and not independent clinical validation.
        </p>
      </div>

      <div className="panel model-info-panel">
        <h2>DRIVE vessel segmentation — model information</h2>
        <div className="model-info-grid mono">
          <InfoCell label="Model" value={vessels?.model || 'DRIVE EfficientNetB0 U-Net'} />
          <InfoCell label="Status" value={vessels?.status || 'research-prototype'} />
          <InfoCell label="Inference time" value={result?.vesselsInferenceTimeMs ? `${result.vesselsInferenceTimeMs} ms` : '—'} />
          <InfoCell label="Vessel threshold" value={vessels ? vessels.threshold : '0.50'} />
          <InfoCell label="FOV mask applied" value={vessels ? (vessels.fovMaskApplied ? 'Yes' : 'No') : '—'} />
          <InfoCell label="Validation Dice" value="0.7790" />
          <InfoCell label="Validation IoU" value="0.6381" />
          <InfoCell label="Validation sensitivity" value="75.54%" />
          <InfoCell label="Validation specificity" value="97.34%" />
        </div>
        <p className="instrument-note mono">
          Validation-set metrics — the official DRIVE test set's ground-truth vessel masks weren't
          available locally, so only inference (20/20 official test images) was run, not accuracy.
          Not this patient's confidence, and not independent clinical validation.
        </p>
      </div>

      <ReportPanel
        reviewData={reviewData}
        quality={quality}
        prediction={prediction}
        segmentation={segmentation}
        vessels={vessels}
        gradcam={gradcam}
        model={model}
      />

      <style>{`
        .ws { padding: 24px 30px 48px; max-width: 1180px; }
        .link-back { all: unset; cursor: pointer; color: var(--text-faint); font-size: 11px; }
        .link-back:hover { color: var(--coral); }
        .ws-title-row { display: flex; justify-content: space-between; align-items: center; margin-top: 8px; }
        .ws-title-row h1 { font-size: 19px; margin: 0; font-weight: 600; }
        .ws-sub { font-size: 10px; color: var(--text-faint); letter-spacing: 0.08em; margin: 3px 0 0; }
        .ws-quality-pill { display: flex; align-items: center; gap: 7px; font-size: 12px; color: var(--amber); background: #D9A44118; padding: 6px 12px; border-radius: 20px; }
        .ws-header-actions { display: flex; align-items: center; gap: 10px; }
        .btn-primary {
          all: unset; cursor: pointer; background: var(--coral); color: #1a0f08; font-weight: 600;
          font-size: 13px; padding: 9px 18px; border-radius: var(--radius-md);
        }
        .btn-primary:hover { filter: brightness(1.08); }
        .btn-secondary {
          all: unset; cursor: pointer; background: transparent; color: var(--text-primary); font-weight: 500;
          font-size: 13px; padding: 8px 16px; border-radius: var(--radius-md); border: 1px solid var(--line-hair);
        }
        .btn-secondary:hover { border-color: var(--coral); color: var(--coral); }
        .error-panel { border-color: var(--rust); color: var(--rust); font-size: 13px; }
        .panel { background: var(--surface-panel); border: 1px solid var(--line-hair); border-radius: var(--radius-md); padding: 18px 20px; margin-top: 14px; }
        .panel h2 { font-size: 12.5px; font-weight: 600; margin: 0 0 14px; }
        .section-subnote { font-size: 9px; color: var(--text-faint); letter-spacing: 0.06em; margin: -10px 0 14px; }
        .ws-grid { display: grid; grid-template-columns: 1fr 300px; gap: 14px; margin-top: 18px; }
        .canvas-panel { margin-top: 0; }
        .canvas-frame { position: relative; display: flex; justify-content: center; min-height: 300px; }
        .canvas-upload {
          display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px;
          width: 100%; min-height: 300px; border: 1px dashed var(--line-hair); border-radius: var(--radius-md);
          cursor: pointer; color: var(--text-muted);
        }
        .canvas-upload:hover { border-color: var(--coral); color: var(--text-primary); }
        .canvas-upload p { margin: 4px 0 0; font-size: 13px; }
        .canvas-upload-hint { font-size: 10px; color: var(--text-faint); }
        .canvas-image-wrap { position: relative; width: 100%; max-width: 380px; }
        .canvas-image { width: 100%; border-radius: 50%; aspect-ratio: 1; object-fit: cover; border: 1px solid var(--line-hair); }
        .canvas-image.is-dimmed { opacity: 0.3; }
        .canvas-pending-overlay {
          position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
          text-align: center; padding: 0 20px; color: var(--text-faint); font-size: 11px;
        }
        .canvas-caption { font-size: 9.5px; color: var(--text-faint); margin: 14px 0 0; text-align: center; }
        .layer-strip { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--line-hair); }
        .layer-chip {
          all: unset; cursor: pointer; font-size: 11px; padding: 6px 11px; display: inline-flex; align-items: center; gap: 5px;
          border-radius: 20px; border: 1px solid var(--line-hair); color: var(--text-muted);
        }
        .layer-chip:hover { color: var(--text-primary); border-color: var(--text-faint); }
        .layer-chip.is-active { background: var(--coral); color: #1a0f08; border-color: var(--coral); font-weight: 600; }
        .pending-dot { width: 5px; height: 5px; border-radius: 50%; background: var(--amber); }
        .readout-instrument { margin-top: 0; }
        .instrument-rows { display: flex; flex-direction: column; }
        .instrument-note { font-size: 9.5px; color: var(--text-faint); margin: 12px 0 0; }
        .spectrum-track { position: relative; display: flex; height: 10px; border-radius: 6px; overflow: hidden; }
        .spectrum-seg { flex: 1; }
        .spectrum-marker { position: absolute; top: -5px; transform: translateX(-50%); }
        .spectrum-marker-dot { width: 20px; height: 20px; border-radius: 50%; background: var(--surface-void); border: 3px solid var(--rust); }
        .spectrum-labels { display: flex; justify-content: space-between; margin-top: 10px; font-size: 9.5px; color: var(--text-faint); }
        .spectrum-result { display: flex; align-items: baseline; gap: 12px; margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--line-hair); }
        .spectrum-level { font-size: 20px; font-weight: 700; color: var(--rust); }
        .spectrum-sub { font-size: 13px; color: var(--text-muted); }
        .spectrum-confidence { margin-left: auto; font-size: 11.5px; color: var(--text-faint); }
        .spectrum-empty { font-size: 12px; color: var(--text-faint); margin: 18px 0 0; }
        .prob-bars { display: flex; flex-direction: column; gap: 6px; margin-top: 14px; }
        .prob-row { display: grid; grid-template-columns: 28px 1fr 46px; align-items: center; gap: 10px; }
        .prob-label { font-size: 10.5px; color: var(--text-faint); }
        .prob-track { height: 5px; background: var(--surface-raised); border-radius: 3px; overflow: hidden; }
        .prob-fill { height: 100%; background: var(--coral); }
        .prob-value { font-size: 10.5px; color: var(--text-muted); text-align: right; }
        .spectrum-caveat { font-size: 9.5px; color: var(--text-faint); margin: 12px 0 0; }
        .spine { display: flex; flex-direction: column; align-items: center; }
        .spine-root { display: flex; flex-direction: column; align-items: center; gap: 3px; }
        .spine-level-badge { font-size: 18px; font-weight: 700; color: var(--rust); }
        .spine-level-label { font-size: 11.5px; color: var(--text-muted); }
        .spine-line { width: 1px; height: 22px; background: var(--line-hair); }
        .spine-branches { display: flex; gap: 18px; flex-wrap: wrap; justify-content: center; }
        .spine-outcome { font-size: 14px; font-weight: 700; letter-spacing: 0.06em; padding: 8px 20px; border-radius: 20px; }
        .spine-outcome.is-referable { color: var(--rust); background: #C9503B18; }
        .spine-outcome.is-clear { color: var(--moss); background: #5FAE7218; }
        .spine-outcome.is-pending { color: var(--text-faint); background: var(--surface-raised); }
        .spine-caption { text-align: center; font-size: 9.5px; color: var(--text-faint); margin: 16px 0 0; max-width: 560px; margin-left: auto; margin-right: auto; }
        .referral-panel { display: flex; flex-direction: column; align-items: center; text-align: center; gap: 8px; border-width: 1.5px; }
        .referral-panel.is-referable { border-color: var(--rust); }
        .referral-panel.is-clear { border-color: var(--moss); }
        .referral-level { display: block; font-size: 12.5px; color: var(--text-muted); }
        .referral-verdict { display: block; font-size: 24px; font-weight: 700; margin-top: 4px; }
        .referral-panel.is-referable .referral-verdict { color: var(--rust); }
        .referral-panel.is-clear .referral-verdict { color: var(--moss); }
        .referral-recommendation { margin: 4px 0 0; font-size: 13px; color: var(--text-primary); }
        .referral-disclaimer { font-size: 10px; color: var(--text-faint); max-width: 440px; margin: 4px 0 0; }
        .model-info-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px 20px; }
      `}</style>
    </div>
  )
}

// Exposed for rendering tests.
export { ReviewPanel, ReportPanel, CareCentres }
