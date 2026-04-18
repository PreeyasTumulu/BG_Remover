import { useCallback, useRef, useState, useEffect } from 'react'
import { detectObjects, removeSelected } from '../api'
import ObjectSelector from '../components/ObjectSelector'

const ACCEPTED = ['image/jpeg', 'image/jpg', 'image/png']

export default function SelectObjectsPage({ state, setState, addToast }) {
  const inputRef = useRef(null)
  const [dragOver, setDragOver] = useState(false)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [msgIndex, setMsgIndex] = useState(0)

  const LOADING_MESSAGES = [
    "Initializing SAM model...",
    "Generating region proposals across image...",
    "Scoring mask quality and stability...",
    "Filtering noise and small regions...",
    "Building segmentation map...",
    "Almost ready — finalizing masks..."
  ]

  const updateState = (updates) => {
    setState((prev) => ({ ...prev, ...updates }))
  }

  const handleStartOver = () => {
    updateState({
      status: 'idle',
      file: null,
      sessionId: null,
      objects: [],
      previewImage: null,
      imageDim: { width: 0, height: 0 },
      result: null,
      selectedIds: [],
    })
    setPreviewUrl(null)
    if (inputRef.current) inputRef.current.value = ''
  }

  const handleFile = useCallback((file) => {
    if (!file) return
    if (!ACCEPTED.includes(file.type)) {
      addToast('Please upload a JPG or PNG image.')
      return
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    updateState({ file })
  }, [addToast])

  const onDetect = async () => {
    if (!state.file) return
    updateState({ status: 'detecting' })

    try {
      const data = await detectObjects(state.file)
      updateState({
        status: 'selecting',
        sessionId: data.session_id,
        objects: data.objects,
        previewImage: data.preview_image_b64,
        imageDim: { width: data.image_width, height: data.image_height }
      })
    } catch (err) {
      addToast(err.message || 'Detection failed.')
      updateState({ status: 'idle' })
    }
  }

  const onProceed = async (selectedIds) => {
    updateState({ status: 'processing' })
    try {
      const data = await removeSelected(state.sessionId, selectedIds, false)
      updateState({
        status: 'done',
        result: data
      })
    } catch (err) {
      addToast(err.message || 'Processing failed.')
      if (err.message.includes('Session expired')) {
        setTimeout(handleStartOver, 3000)
      } else {
        updateState({ status: 'selecting' })
      }
    }
  }

  // Rotate loading messages
  useEffect(() => {
    let timer
    if (state.status === 'detecting') {
      timer = setInterval(() => {
        setMsgIndex((prev) => (prev + 1) % LOADING_MESSAGES.length)
      }, 3500)
    } else {
      setMsgIndex(0)
    }
    return () => clearInterval(timer)
  }, [state.status])

  const downloadImage = (base64, filename) => {
    const link = document.createElement('a')
    link.href = `data:image/png;base64,${base64}`
    link.download = filename
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  return (
    <div className="select-objects-page" style={{ width: '100%', maxWidth: 1200, margin: '0 auto', padding: '20px' }}>
      
      {state.status === 'idle' && (
        <div className="upload-container" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', marginTop: '60px' }}>
          <div
            className={`upload-box ${dragOver ? 'drag-over' : ''}`}
            onDrop={(e) => { e.preventDefault(); setDragOver(false); handleFile(e.dataTransfer.files[0]) }}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onClick={() => inputRef.current?.click()}
            style={{
              width: '100%',
              maxWidth: '600px',
              height: '320px',
              border: '2px dashed #D1D5DB',
              borderRadius: '16px',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'center',
              alignItems: 'center',
              cursor: 'pointer',
              background: dragOver ? '#F9FAFB' : 'white',
              transition: 'all 0.2s ease'
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".jpg,.jpeg,.png"
              onChange={(e) => { handleFile(e.target.files[0]); e.target.value = '' }}
              style={{ display: 'none' }}
            />
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ color: '#6C47FF', marginBottom: '16px' }}>
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            <h2 style={{ fontSize: '20px', fontWeight: '600', marginBottom: '8px' }}>Upload an image to segment objects</h2>
            <p style={{ color: '#6B7280', marginBottom: '16px' }}>SAM will detect every region automatically</p>
            <span style={{ color: '#6C47FF', fontWeight: '500' }}>Browse or drag & drop</span>
          </div>

          {state.file && previewUrl && (
            <div style={{ marginTop: '24px', display: 'flex', alignItems: 'center', gap: '16px', padding: '12px 20px', background: 'white', borderRadius: '12px', boxShadow: '0 1px 3px rgba(0,0,0,0.1)' }}>
              <img src={previewUrl} alt="preview" style={{ width: '40px', height: '40px', borderRadius: '6px', objectFit: 'cover' }} />
              <div>
                <div style={{ fontSize: '14px', fontWeight: '500' }}>{state.file.name}</div>
                <div style={{ fontSize: '12px', color: '#6B7280' }}>Ready for detection</div>
              </div>
              <button 
                className="btn-primary" 
                onClick={onDetect}
                style={{ marginLeft: '24px', padding: '8px 20px', borderRadius: '8px', background: '#6C47FF', color: 'white', border: 'none', cursor: 'pointer', fontWeight: '500' }}
              >
                Detect Objects
              </button>
            </div>
          )}
        </div>
      )}

      {state.status === 'detecting' && (
        <div style={{ maxWidth: '600px', margin: '80px auto', textAlign: 'center' }}>
          <img 
            src={previewUrl} 
            alt="detecting" 
            style={{ 
              width: '100%', maxWidth: '320px', borderRadius: '12px', 
              animation: 'pulse 1.5s infinite ease-in-out',
              boxShadow: '0 10px 25px rgba(0,0,0,0.1)'
            }} 
          />
          <div style={{ marginTop: '32px' }}>
            <div style={{ fontSize: '16px', fontWeight: '500', color: '#374151', marginBottom: '12px' }}>
              {LOADING_MESSAGES[msgIndex]}
            </div>
            <div style={{ width: '100%', height: '4px', background: '#E5E7EB', borderRadius: '2px', overflow: 'hidden', position: 'relative' }}>
              <div className="progress-bar-shimmer" style={{
                position: 'absolute', height: '100%', width: '40%', background: '#6C47FF',
                animation: 'shimmer 1.5s infinite linear', borderRadius: '2px'
              }} />
            </div>
            <div style={{ marginTop: '12px', fontSize: '13px', color: '#6B7280' }}>
              CPU processing · 30–60 seconds estimated
            </div>
          </div>
        </div>
      )}

      {state.status === 'selecting' && (
        <div style={{ width: '100%', animation: 'canvas-in 0.4s ease-out' }}>
          <ObjectSelector 
            previewImageB64={state.previewImage}
            objects={state.objects}
            onProceed={onProceed}
            imageDim={state.imageDim}
            isProcessing={state.status === 'processing'}
            onZeroObjects={() => updateState({ status: 'zero' })}
          />
        </div>
      )}

      {state.status === 'zero' && (
        <div style={{ textAlign: 'center', marginTop: '100px' }}>
          <h2 style={{ fontSize: '24px', marginBottom: '12px' }}>No regions detected</h2>
          <p style={{ color: '#6B7280', marginBottom: '24px' }}>SAM couldn't find any distinct regions in this image. Try a different image.</p>
          <button className="btn-primary" onClick={handleStartOver}>Try Again</button>
        </div>
      )}

      {state.status === 'done' && (
        <div className="result-view" style={{ width: '100%', animation: 'fade-in 0.5s ease-out' }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '30px', marginTop: '20px' }}>
            {/* Transparent PNG Column */}
            <div style={{ textAlign: 'center' }}>
              <div style={{ marginBottom: '12px', fontSize: '15px', fontWeight: '600', color: '#374151' }}>Transparent Background</div>
              <div style={{ 
                width: '100%', height: '500px', borderRadius: '12px', display: 'flex', alignItems: 'center', justifyContent: 'center',
                backgroundImage: 'linear-gradient(45deg, #eee 25%, transparent 25%), linear-gradient(-45deg, #eee 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #eee 75%), linear-gradient(-45deg, transparent 75%, #eee 75%)',
                backgroundSize: '20px 20px', backgroundPosition: '0 0, 0 10px, 10px -10px, -10px 0px', overflow: 'hidden', border: '1px solid #E5E7EB'
              }}>
                <img src={`data:image/png;base64,${state.result.transparent_image}`} alt="transparent" style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }} />
              </div>
              <button 
                onClick={() => downloadImage(state.result.transparent_image, 'smartbg-transparent.png')}
                style={{ marginTop: '16px', padding: '10px 24px', borderRadius: '8px', border: '2px solid #6C47FF', color: '#6C47FF', background: 'transparent', fontWeight: '600', cursor: 'pointer' }}
              >
                Download Transparent PNG
              </button>
            </div>

            {/* White BG Column */}
            <div style={{ textAlign: 'center' }}>
              <div style={{ marginBottom: '12px', fontSize: '15px', fontWeight: '600', color: '#374151' }}>White Background</div>
              <div style={{ 
                width: '100%', height: '500px', borderRadius: '12px', display: 'flex', alignItems: 'center', justifyContent: 'center',
                backgroundColor: 'white', overflow: 'hidden', border: '1px solid #E5E7EB'
              }}>
                <img src={`data:image/png;base64,${state.result.white_bg_image}`} alt="white_bg" style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }} />
              </div>
              <button 
                onClick={() => downloadImage(state.result.white_bg_image, 'smartbg-white.png')}
                style={{ marginTop: '16px', padding: '10px 24px', borderRadius: '8px', background: '#6C47FF', color: 'white', border: 'none', fontWeight: '600', cursor: 'pointer' }}
              >
                Download White Background PNG
              </button>
            </div>
          </div>

          <div style={{ marginTop: '40px', textAlign: 'center', color: '#6B7280', fontSize: '13px' }}>
            {state.result.selected_count} region(s) kept  ·  Processed in {state.result.processing_time_seconds}s
          </div>

          <div style={{ marginTop: '12px', textAlign: 'center' }}>
            <button 
              onClick={handleStartOver}
              style={{ background: 'transparent', border: 'none', color: '#6B7280', textDecoration: 'underline', cursor: 'pointer', fontSize: '14px' }}
            >
              Start Over
            </button>
          </div>
        </div>
      )}

      <style dangerouslySetInnerHTML={{ __html: `
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.6; }
        }
        @keyframes shimmer {
          0% { left: -40%; }
          100% { left: 100%; }
        }
        @keyframes canvas-in {
          from { opacity: 0; transform: scale(0.97); }
          to { opacity: 1; transform: scale(1); }
        }
        @keyframes fade-in {
          from { opacity: 0; }
          to { opacity: 1; }
        }
        .upload-box:hover {
          border-color: #6C47FF !important;
          background: #F9FAFB !important;
        }
      `}} />
    </div>
  )
}
