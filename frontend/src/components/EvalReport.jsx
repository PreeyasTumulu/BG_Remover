import { useRef, useState } from 'react'
import { evaluate } from '../api'

const METRIC_CONFIG = [
  { key: 'iou_score',            label: 'IoU Score' },
  { key: 'precision',            label: 'Precision' },
  { key: 'recall',               label: 'Recall' },
  { key: 'f1_score',             label: 'F1 Score' },
  { key: 'dice_coefficient',     label: 'Dice Coefficient' },
  { key: 'edge_sharpness_score', label: 'Edge Sharpness' },
]

function barColor(val) {
  if (val >= 0.8) return 'green'
  if (val >= 0.5) return 'yellow'
  return 'red'
}

function MetricCard({ label, value }) {
  const color = barColor(value)
  return (
    <div className="metric-card">
      <div className="metric-name">{label}</div>
      <div className="metric-value">{value.toFixed(2)}</div>
      <div className="metric-bar-track">
        <div
          className={`metric-bar-fill ${color}`}
          style={{ width: `${Math.min(value * 100, 100)}%` }}
        />
      </div>
    </div>
  )
}

export default function EvalReport({ visible, predictedMaskB64, onError }) {
  const [open,        setOpen]        = useState(false)
  const [evalData,    setEvalData]    = useState(null)
  const [isEvaluating, setIsEvaluating] = useState(false)
  const gtInputRef = useRef(null)

  if (!visible) return null

  const handleGtUpload = async (e) => {
    const file = e.target.files?.[0]
    if (!file || !predictedMaskB64) return

    setIsEvaluating(true)
    try {
      // Read ground truth mask as base64
      const gtB64 = await new Promise((resolve, reject) => {
        const reader = new FileReader()
        reader.onload  = () => {
          // strip data URL prefix to get pure base64
          const b64 = reader.result.split(',')[1]
          resolve(b64)
        }
        reader.onerror = reject
        reader.readAsDataURL(file)
      })

      const metrics = await evaluate(predictedMaskB64, gtB64)
      setEvalData(metrics)
      setOpen(true)
    } catch (err) {
      onError(`Evaluation failed: ${err.message}`)
    } finally {
      setIsEvaluating(false)
      e.target.value = ''
    }
  }

  return (
    <div className="eval-section">
      {/* Collapsible header */}
      <button
        id="eval-toggle-btn"
        className="eval-toggle-btn"
        style={{ borderRadius: open ? '12px 12px 0 0' : 12 }}
        onClick={() => setOpen((v) => !v)}
      >
        <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span>📊</span>
          <span style={{ fontWeight: 600 }}>Evaluation Metrics Report</span>
          {evalData && (
            <span style={{
              background: 'var(--primary)',
              color: 'white',
              fontSize: 11,
              padding: '2px 8px',
              borderRadius: 10,
              fontWeight: 600,
            }}>
              IoU {evalData.iou_score.toFixed(2)}
            </span>
          )}
        </span>
        <span className={`eval-toggle-chevron ${open ? 'open' : ''}`}>▼</span>
      </button>

      {open && (
        <div className="eval-body">
          {evalData ? (
            <>
              <div className="metrics-grid">
                {METRIC_CONFIG.map(({ key, label }) => (
                  <MetricCard key={key} label={label} value={evalData[key]} />
                ))}
              </div>

              {/* Chart (if returned by batch endpoint) */}
              {evalData.chart_b64 && (
                <img
                  src={`data:image/png;base64,${evalData.chart_b64}`}
                  alt="IoU bar chart"
                  className="eval-chart"
                />
              )}
            </>
          ) : (
            <p className="eval-note">
              Upload a ground truth mask below to generate evaluation metrics.
              The predicted mask from the latest removal will be compared automatically.
            </p>
          )}

          {/* Ground truth upload */}
          <div style={{ marginTop: 12 }}>
            <label className="gt-upload-label" htmlFor="gt-mask-input">
              {isEvaluating
                ? <><span className="btn-spinner" style={{ borderColor: 'rgba(107,107,138,0.3)', borderTopColor: 'var(--primary)' }}/> Evaluating…</>
                : <><span>📂</span> {evalData ? 'Upload new ground truth mask' : 'Upload ground truth mask (PNG)'}</>
              }
              <input
                id="gt-mask-input"
                ref={gtInputRef}
                type="file"
                accept="image/png"
                style={{ display: 'none' }}
                onChange={handleGtUpload}
              />
            </label>
          </div>
        </div>
      )}
    </div>
  )
}
