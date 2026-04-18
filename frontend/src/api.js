/**
 * api.js — SmartBG Remover API client
 *
 * All functions communicate with the FastAPI backend running at BASE_URL.
 * Errors are thrown as descriptive Error instances so the caller can handle them.
 */

const BASE_URL = 'http://localhost:8000'

/**
 * Check that the backend server is alive and models are loaded.
 * @returns {{ status: string, models_loaded: boolean }}
 */
export async function healthCheck() {
  const res = await fetch(`${BASE_URL}/health`)
  if (!res.ok) {
    throw new Error(`Health check failed with status ${res.status}`)
  }
  return res.json()
}

/**
 * Upload an image and receive background-removal results.
 *
 * @param {File}    file     - Image file selected by the user
 * @param {boolean} whiteBg  - If true, the result will have a white background
 * @returns {{
 *   transparent_image:       string,   // base64 PNG
 *   white_bg_image:          string,   // base64 PNG
 *   bbox:                    number[],
 *   mask_coverage_percent:   number,
 *   processing_time_seconds: number,
 * }}
 */
export async function removeBg(file, whiteBg = false) {
  const formData = new FormData()
  formData.append('file', file)

  const url = `${BASE_URL}/remove-bg?white_bg=${whiteBg}`
  const res = await fetch(url, {
    method: 'POST',
    body: formData,
  })

  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`
    try {
      const json = await res.json()
      if (json.detail) detail = json.detail
    } catch {}
    throw new Error(detail)
  }

  return res.json()
}

/**
 * Evaluate a predicted mask against a ground truth mask.
 *
 * @param {string} predictedMaskB64    - base64-encoded PNG of the predicted mask
 * @param {string} groundTruthMaskB64  - base64-encoded PNG of the ground truth mask
 * @returns {{
 *   iou_score: number,
 *   precision: number,
 *   recall: number,
 *   f1_score: number,
 *   dice_coefficient: number,
 *   edge_sharpness_score: number,
 * }}
 */
export async function evaluate(predictedMaskB64, groundTruthMaskB64) {
  const res = await fetch(`${BASE_URL}/evaluate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      predicted_mask_b64: predictedMaskB64,
      ground_truth_mask_b64: groundTruthMaskB64,
    }),
  })

  if (!res.ok) {
    let detail = `Evaluation failed with status ${res.status}`
    try {
      const json = await res.json()
      if (json.detail) detail = json.detail
    } catch {}
    throw new Error(detail)
  }

  return res.json()
}

/**
 * Upload an image to detect all objects and start a session.
 * 
 * @param {File} file 
 * @returns {Promise<Object>}
 */
export async function detectObjects(file) {
  const formData = new FormData()
  formData.append('file', file)

  const res = await fetch(`${BASE_URL}/detect-objects`, {
    method: 'POST',
    body: formData,
  })

  if (!res.ok) {
    let detail = `Detection failed with status ${res.status}`
    try {
      const json = await res.json()
      if (json.detail) detail = json.detail
    } catch {}
    throw new Error(detail)
  }

  return res.json()
}

/**
 * Remove background keeping only selected objects.
 * 
 * @param {string} sessionId 
 * @param {number[]} selectedIds 
 * @param {boolean} whiteBg 
 * @returns {Promise<Object>}
 */
export async function removeSelected(sessionId, selectedIds, whiteBg = false) {
  const res = await fetch(`${BASE_URL}/remove-selected`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      selected_object_ids: selectedIds,
      white_bg: whiteBg,
    }),
  })

  if (!res.ok) {
    if (res.status === 404) {
      throw new Error('Session expired. Please re-upload.')
    }
    let detail = `Request failed with status ${res.status}`
    try {
      const json = await res.json()
      if (json.detail) detail = json.detail
    } catch {}
    throw new Error(detail)
  }

  return res.json()
}
