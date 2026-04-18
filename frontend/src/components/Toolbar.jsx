export default function Toolbar({ whiteBg, onWhiteBgChange, showEval, onShowEvalChange }) {
  return (
    <div className="card">
      <div className="section-title">
        <span>⚙️</span> Options
      </div>

      {/* Toggle 1 — White Background */}
      <div className="toggle-row">
        <div className="toggle-label">
          <span className="toggle-label-text">White background</span>
          <span className="toggle-label-sub">Replace transparency with white</span>
        </div>
        <label className="toggle-switch" htmlFor="toggle-white-bg">
          <input
            id="toggle-white-bg"
            type="checkbox"
            checked={whiteBg}
            onChange={(e) => onWhiteBgChange(e.target.checked)}
          />
          <span className="toggle-track" />
        </label>
      </div>

      {/* Toggle 2 — Show Evaluation Metrics */}
      <div className="toggle-row">
        <div className="toggle-label">
          <span className="toggle-label-text">Show evaluation metrics</span>
          <span className="toggle-label-sub">Compare with a ground truth mask</span>
        </div>
        <label className="toggle-switch" htmlFor="toggle-show-eval">
          <input
            id="toggle-show-eval"
            type="checkbox"
            checked={showEval}
            onChange={(e) => onShowEvalChange(e.target.checked)}
          />
          <span className="toggle-track" />
        </label>
      </div>
    </div>
  )
}
