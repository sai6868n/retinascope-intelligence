// Talks to the real FastAPI backend (backend2/) — POST /api/screen runs the
// actual best_stage2.keras model. No mock data involved.

const API_BASE = '' // vite.config.js proxies /api to the backend

export async function runScreening(file) {
  const formData = new FormData()
  formData.append('file', file)

  let response
  try {
    response = await fetch(`${API_BASE}/api/screen`, { method: 'POST', body: formData })
  } catch (e) {
    throw new Error('Could not reach the screening backend. Is it running on port 8000?')
  }

  let body
  try {
    body = await response.json()
  } catch (e) {
    throw new Error('Backend returned an unexpected response.')
  }

  if (!response.ok) {
    throw new Error(body.detail || 'Screening failed.')
  }
  return body
}

export async function getReview(screeningResult) {
  let response
  try {
    response = await fetch(`${API_BASE}/api/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ facts: screeningResult }),
    })
  } catch (e) {
    throw new Error('Could not reach the review backend. Is it running on port 8000?')
  }

  let body
  try {
    body = await response.json()
  } catch (e) {
    throw new Error('Backend returned an unexpected response.')
  }

  if (!response.ok) {
    throw new Error(body.detail || 'Review generation failed.')
  }
  return body
}

// Curated, human-verified care centres. No model involved; cheap to call when the state changes.
export async function getCareCentres(state) {
  let response
  try {
    response = await fetch(`${API_BASE}/api/care-centres${state ? `?state=${encodeURIComponent(state)}` : ''}`)
  } catch (e) {
    throw new Error('Could not reach the backend.')
  }
  if (!response.ok) throw new Error('Could not load care centres.')
  return response.json()
}
