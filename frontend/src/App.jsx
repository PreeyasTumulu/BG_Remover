import { useCallback, useEffect, useRef, useState } from 'react'
import { removeBg } from './api'
import Uploader      from './components/Uploader'
import Toolbar       from './components/Toolbar'
import ResultViewer  from './components/ResultViewer'
import EvalReport    from './components/EvalReport'
import SelectObjectsPage from './pages/SelectObjectsPage'

// ─── Toast ──────────────────────────────────────────────────────────────────
let _toastId = 0

function ToastContainer({ toasts, onDismiss }) {
  return (
    <div className="toast-container" role="alert" aria-live="polite">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`toast ${t.type}`}
          onClick={() => onDismiss(t.id)}
          style={{ cursor: 'pointer' }}
        >
          <span>{t.type === 'error' ? '⚠️' : '✓'}</span>
          <span>{t.message}</span>
        </div>
      ))}
    </div>
  )
}

// ─── File → base64 helper ────────────────────────────────────────────────────
async function fileToBase64(file) {
  return new Promise((resolve) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result.split(',')[1])
    reader.readAsDataURL(file)
  })
}

// ─── App ─────────────────────────────────────────────────────────────────────
export default function App() {
  const [activeTab,    setActiveTab]    = useState('remove-bg') // 'remove-bg' or 'select-objects'
  
  // — State for "Remove Background" tab —
  const [selectedFile,  setSelectedFile]  = useState(null)
  const [isLoading,     setIsLoading]     = useState(false)
  const [result,        setResult]        = useState(null)
  const [whiteBg,       setWhiteBg]       = useState(false)
  const [showEval,      setShowEval]      = useState(false)
  
  // — State for "Select Objects" tab —
  const [selectObjectsState, setSelectObjectsState] = useState({
    status: 'idle', // idle, detecting, selecting, processing, done
    file: null,
    sessionId: null,
    objects: [],
    previewImage: null,
    imageDim: { width: 0, height: 0 },
    result: null,
    selectedIds: [],
    applyWhiteBg: false
  })

  const [toasts,        setToasts]        = useState([])

  // base64 of the transparent mask for evaluation
  const [transparentMaskB64, setTransparentMaskB64] = useState(null)

  // ─── Toast helpers ─────────────────────────────────────────────
  const addToast = useCallback((message, type = 'error') => {
    const id = ++_toastId
    setToasts((prev) => [...prev, { id, message, type }])
    setTimeout(() => setToasts((prev) => prev.filter((t) => t.id !== id)), 4000)
  }, [])

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id))
  }, [])

  // ─── Submit handler ────────────────────────────────────────────
  const handleSubmit = useCallback(async () => {
    if (!selectedFile) return
    setIsLoading(true)
    setResult(null)

    try {
      const originalB64 = await fileToBase64(selectedFile)
      const data = await removeBg(selectedFile, whiteBg)

      // Attach the original image so the slider can show Before/After
      setResult({ ...data, original_image: originalB64 })
      setTransparentMaskB64(data.transparent_image)
    } catch (err) {
      addToast(err.message || 'Something went wrong. Is the backend running?')
    } finally {
      setIsLoading(false)
    }
  }, [selectedFile, whiteBg, addToast])

  // ─── Keyboard shortcut ─────────────────────────────────────────
  const handleKeyDown = useCallback((e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && activeTab === 'remove-bg' && selectedFile && !isLoading) {
      handleSubmit()
    }
  }, [handleSubmit, selectedFile, isLoading, activeTab])

  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [handleKeyDown])

  return (
    <>
      <ToastContainer toasts={toasts} onDismiss={dismissToast} />

      {/* Loading overlay - only for Remove Background tab */}
      {isLoading && (
        <div className="loading-overlay" role="status" aria-label="Processing image">
          <div className="loading-card">
            <div className="spinner" />
            <div style={{ fontWeight: 600, fontSize: 16, color: 'var(--text-primary)' }}>
              Processing your image…
            </div>
            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              YOLO is detecting the product, SAM is segmenting it
            </div>
          </div>
        </div>
      )}

      <div className="app-wrapper">
        {/* ─── Navbar ──────────────────────────────────────────── */}
        <nav className="navbar">
          <div className="navbar-logo">
            <div className="navbar-logo-icon">✂️</div>
            <div>
              <div className="navbar-title">SmartBG Remover</div>
              <div className="navbar-tagline">Professional background removal for e-commerce</div>
            </div>
          </div>
        </nav>

        {/* ─── Tab Navigation ──────────────────────────────────── */}
        <div className="tab-navigation">
          <button 
            className={`tab-btn ${activeTab === 'remove-bg' ? 'active' : ''}`}
            onClick={() => setActiveTab('remove-bg')}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="6" cy="6" r="3"></circle>
              <circle cx="6" cy="18" r="3"></circle>
              <line x1="20" y1="4" x2="8.12" y2="15.88"></line>
              <line x1="14.47" y1="14.48" x2="20" y2="20"></line>
              <line x1="8.12" y1="8.12" x2="12" y2="12"></line>
            </svg>
            Remove Background
          </button>
          <button 
            className={`tab-btn ${activeTab === 'select-objects' ? 'active' : ''}`}
            onClick={() => setActiveTab('select-objects')}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M3 3l7.07 16.97 2.51-7.39 7.39-2.51L3 3z"></path>
              <path d="M13 13l6 6"></path>
            </svg>
            Select Objects
          </button>
        </div>

        {/* ─── Tab Content ─────────────────────────────────────── */}
        {activeTab === 'remove-bg' ? (
          <div className="main-panels">
            {/* Left — Uploader + Toolbar */}
            <div className="panel-left">
              <Uploader
                currentFile={selectedFile}
                onFile={setSelectedFile}
                onSubmit={handleSubmit}
                isLoading={isLoading}
              />
              <Toolbar
                whiteBg={whiteBg}
                onWhiteBgChange={setWhiteBg}
                showEval={showEval}
                onShowEvalChange={setShowEval}
              />
            </div>

            {/* Right — Result */}
            <div className="panel-right">
              <ResultViewer result={result} isLoading={isLoading} />
            </div>
          </div>
        ) : (
          <SelectObjectsPage 
            state={selectObjectsState}
            setState={setSelectObjectsState}
            addToast={addToast}
            setActiveTab={setActiveTab}
          />
        )}

        {/* ─── Evaluation report (collapsible) ─────────────────── */}
        {activeTab === 'remove-bg' && (
          <EvalReport
            visible={showEval}
            predictedMaskB64={transparentMaskB64}
            onError={(msg) => addToast(msg)}
          />
        )}
      </div>
    </>
  )
}
