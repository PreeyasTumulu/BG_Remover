import { useCallback, useEffect, useRef, useState } from 'react'

function downloadB64(b64, filename) {
  const a = document.createElement('a')
  a.href  = `data:image/png;base64,${b64}`
  a.download = filename
  a.click()
}

function DownloadButton({ label, b64, filename, id }) {
  const [flash, setFlash] = useState(false)

  const handleClick = () => {
    downloadB64(b64, filename)
    setFlash(true)
    setTimeout(() => setFlash(false), 1800)
  }

  return (
    <button
      id={id}
      className={`btn-secondary ${flash ? 'success' : ''}`}
      onClick={handleClick}
    >
      {flash ? '✓ Downloaded' : `⬇ ${label}`}
    </button>
  )
}

export default function ResultViewer({ result, isLoading }) {
  const [sliderPos, setSliderPos] = useState(50)  // percent
  const wrapperRef = useRef(null)
  const dragging   = useRef(false)

  // ─── Slider drag logic ──────────────────────────────────────────
  const updateSlider = useCallback((clientX) => {
    const wrapper = wrapperRef.current
    if (!wrapper) return
    const { left, width } = wrapper.getBoundingClientRect()
    const pct = Math.min(100, Math.max(0, ((clientX - left) / width) * 100))
    setSliderPos(pct)
  }, [])

  const onMouseDown = (e) => {
    dragging.current = true
    updateSlider(e.clientX)
  }

  useEffect(() => {
    const onMouseMove = (e) => { if (dragging.current) updateSlider(e.clientX) }
    const onMouseUp   = ()  => { dragging.current = false }
    const onTouchMove = (e) => { if (dragging.current) updateSlider(e.touches[0].clientX) }
    const onTouchEnd  = ()  => { dragging.current = false }

    window.addEventListener('mousemove',  onMouseMove)
    window.addEventListener('mouseup',    onMouseUp)
    window.addEventListener('touchmove',  onTouchMove, { passive: true })
    window.addEventListener('touchend',   onTouchEnd)
    return () => {
      window.removeEventListener('mousemove',  onMouseMove)
      window.removeEventListener('mouseup',    onMouseUp)
      window.removeEventListener('touchmove',  onTouchMove)
      window.removeEventListener('touchend',   onTouchEnd)
    }
  }, [updateSlider])

  // ─── Build src URLs ──────────────────────────────────────────────
  const transparentSrc  = result ? `data:image/png;base64,${result.transparent_image}` : null
  const originalSrc     = result?.original_image
    ? `data:image/png;base64,${result.original_image}`
    : null

  // ─── Skeleton while loading ──────────────────────────────────────
  if (isLoading) {
    return (
      <div className="card" style={{ minHeight: 420 }}>
        <div className="section-title"><span>🖼️</span> Result</div>
        <div className="skeleton" style={{ width: '100%', aspectRatio: '4/3', borderRadius: 10 }} />
        <div style={{ display: 'flex', gap: 10, marginTop: 12 }}>
          <div className="skeleton" style={{ height: 36, flex: 1, borderRadius: 8 }} />
          <div className="skeleton" style={{ height: 36, flex: 1, borderRadius: 8 }} />
        </div>
        <div className="stats-grid" style={{ marginTop: 12 }}>
          {[1,2,3].map(i => (
            <div key={i} className="skeleton" style={{ height: 64, borderRadius: 8 }} />
          ))}
        </div>
      </div>
    )
  }

  if (!result) {
    return (
      <div className="card" style={{ minHeight: 420 }}>
        <div className="section-title"><span>🖼️</span> Result</div>
        <div className="result-placeholder">
          <span className="result-placeholder-icon">✨</span>
          <span className="result-placeholder-text">
            Your result will appear here
          </span>
          <span style={{ fontSize: 13, color: 'var(--text-secondary)', opacity: 0.6 }}>
            Upload a product image and click "Remove Background"
          </span>
        </div>
      </div>
    )
  }

  return (
    <div className="card">
      <div className="section-title"><span>🖼️</span> Result</div>

      {/* Before / After slider */}
      <div
        id="before-after-slider"
        className="slider-wrapper"
        ref={wrapperRef}
        onMouseDown={onMouseDown}
        onTouchStart={(e) => {
          dragging.current = true
          updateSlider(e.touches[0].clientX)
        }}
      >
        {/* After (result) — full width underneath */}
        <div className="slider-after">
          <img
            src={transparentSrc}
            alt="Background removed"
            draggable={false}
          />
        </div>

        {/* Before (original) — clipped to left portion */}
        {originalSrc && (
          <div
            className="slider-before"
            style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
          >
            <img src={originalSrc} alt="Original" draggable={false} />
          </div>
        )}

        {/* Divider line + handle */}
        <div className="slider-divider" style={{ left: `${sliderPos}%` }} />
        <div
          className="slider-handle"
          style={{ left: `${sliderPos}%` }}
        >
          ↔
        </div>

        {/* Labels */}
        <div className="slider-labels">
          <span className="slider-label-tag">ORIGINAL</span>
          <span className="slider-label-tag">RESULT</span>
        </div>
      </div>

      {/* Download buttons */}
      <div className="download-row">
        <DownloadButton
          id="download-transparent-btn"
          label="Transparent PNG"
          b64={result.transparent_image}
          filename="product-transparent.png"
        />
        <DownloadButton
          id="download-white-bg-btn"
          label="White Background PNG"
          b64={result.white_bg_image}
          filename="product-white-bg.png"
        />
      </div>

      {/* Processing stats */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-value">{result.processing_time_seconds}s</div>
          <div className="stat-label">Processing time</div>
        </div>
        <div className="stat-card">
          <div className="stat-value">{result.mask_coverage_percent ?? 0}%</div>
          <div className="stat-label">Mask coverage</div>
        </div>
        <div className="stat-card">
          <div className="stat-value" style={{ fontSize: 12 }}>
            {result.bbox ? `[${result.bbox.join(', ')}]` : 'N/A'}
          </div>
          <div className="stat-label">Bounding box</div>
        </div>
      </div>
    </div>
  )
}
