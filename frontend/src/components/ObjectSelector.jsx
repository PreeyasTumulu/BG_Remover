import { useEffect, useRef, useState, useCallback } from 'react'

/**
 * Decode COCO RLE masks (Column-Major)
 */
function decodeRLE(counts, height, width) {
  const mask = new Uint8Array(height * width)
  let pos = 0
  let val = 0
  for (let i = 0; i < counts.length; i++) {
    const run = counts[i]
    for (let j = 0; j < run; j++) {
      if (pos < mask.length) {
        mask[pos++] = val
      }
    }
    val = val === 0 ? 1 : 0
  }
  return mask
}

function hexToRgb(hex) {
  let r = 0, g = 0, b = 0
  if (hex.length === 4) {
    r = parseInt(hex[1] + hex[1], 16)
    g = parseInt(hex[2] + hex[2], 16)
    b = parseInt(hex[3] + hex[3], 16)
  } else if (hex.length === 7) {
    r = parseInt(hex.slice(1, 3), 16)
    g = parseInt(hex.slice(3, 5), 16)
    b = parseInt(hex.slice(5, 7), 16)
  }
  return { r, g, b }
}

export default function ObjectSelector({ 
  previewImageB64, 
  objects, 
  onProceed, 
  imageDim, 
  isProcessing,
  onZeroObjects
}) {
  const wrapperRef = useRef(null)
  const imageCanvasRef = useRef(null)
  const maskCanvasRef = useRef(null)
  const uiCanvasRef = useRef(null)
  
  const [selectedIds, setSelectedIds] = useState(new Set())
  const [selectionHistory, setSelectionHistory] = useState([])
  const [hoveredId, setHoveredId] = useState(null)
  const [mousePos, setMousePos] = useState({ x: 0, y: 0 })
  const [scale, setScale] = useState(1)
  const [ready, setReady] = useState(false)

  // Pre-computed refs
  const decodedMasks = useRef({})   // id -> Uint8Array
  const maskCanvases = useRef({})  // id -> Offscreen Canvas
  const sortedObjects = useRef([])  // Objects sorted by area descending

  // 1. Initial Check
  useEffect(() => {
    if (objects.length === 0) onZeroObjects()
    sortedObjects.current = [...objects].sort((a, b) => b.area - a.area)
  }, [objects, onZeroObjects])

  // 2. Pre-computation (Mount/Resize)
  useEffect(() => {
    if (!objects.length) return
    
    const h = imageDim.height
    const w = imageDim.width

    objects.forEach(obj => {
      const id = obj.object_id
      
      // Decode RLE (Column-Major)
      if (!decodedMasks.current[id]) {
        decodedMasks.current[id] = decodeRLE(obj.mask_rle.counts, h, w)
      }

      // Pre-render mask to offscreen canvas
      if (!maskCanvases.current[id]) {
        const offCanvas = document.createElement('canvas')
        offCanvas.width = w
        offCanvas.height = h
        const offCtx = offCanvas.getContext('2d')
        const imgData = offCtx.createImageData(w, h)
        const rgb = hexToRgb(obj.color)
        
        const mask = decodedMasks.current[id]
        for (let x = 0; x < w; x++) {
          for (let y = 0; y < h; y++) {
            const rleIdx = x * h + y   // Column-major
            const rgbaIdx = (y * w + x) * 4 // Row-major
            if (mask[rleIdx] === 1) {
              imgData.data[rgbaIdx] = rgb.r
              imgData.data[rgbaIdx + 1] = rgb.g
              imgData.data[rgbaIdx + 2] = rgb.b
              imgData.data[rgbaIdx + 3] = 115 // ~0.45 opacity
            }
          }
        }
        offCtx.putImageData(imgData, 0, 0)
        maskCanvases.current[id] = offCanvas
      }
    })

    const handleResize = () => {
      if (!wrapperRef.current) return
      const cw = wrapperRef.current.offsetWidth
      const s = cw / imageDim.width
      const ch = imageDim.height * s
      
      setScale(s)
      
      const setup = (ref) => {
        ref.current.width = cw
        ref.current.height = ch
      }
      setup(imageCanvasRef)
      setup(maskCanvasRef)
      setup(uiCanvasRef)

      // Draw original image on imageCanvas
      const img = new Image()
      img.src = `data:image/jpeg;base64,${previewImageB64}`
      img.onload = () => {
        const ctx = imageCanvasRef.current.getContext('2d')
        ctx.drawImage(img, 0, 0, cw, ch)
        setReady(true)
      }
    }

    handleResize()
    window.addEventListener('resize', handleResize)
    return () => window.removeEventListener('resize', handleResize)
  }, [objects, imageDim, previewImageB64])

  // 3. Redraw Mask Canvas
  useEffect(() => {
    if (!ready) return
    const ctx = maskCanvasRef.current.getContext('2d')
    const cw = maskCanvasRef.current.width
    const ch = maskCanvasRef.current.height
    ctx.clearRect(0, 0, cw, ch)

    if (selectedIds.size === 0) {
      // Default: All at 0.45
      ctx.globalAlpha = 1.0
      sortedObjects.current.forEach(obj => {
        ctx.drawImage(maskCanvases.current[obj.object_id], 0, 0, cw, ch)
      })
    } else {
      // Dimmed masks
      ctx.globalAlpha = 0.55 // (Original 115/255 * 0.55 ~= 0.25)
      sortedObjects.current.forEach(obj => {
        ctx.drawImage(maskCanvases.current[obj.object_id], 0, 0, cw, ch)
      })

      // Dark Overlay
      ctx.globalAlpha = 0.35
      ctx.fillStyle = "#000000"
      ctx.fillRect(0, 0, cw, ch)
      
      // Punch-through selected objects
      ctx.globalAlpha = 1.0
      ctx.globalCompositeOperation = "destination-out"
      selectedIds.forEach(id => {
        ctx.drawImage(maskCanvases.current[id], 0, 0, cw, ch)
      })
      ctx.globalCompositeOperation = "source-over"

      // White BBox Border for selections
      ctx.strokeStyle = "rgba(255, 255, 255, 0.9)"
      ctx.lineWidth = 3
      ctx.shadowColor = "rgba(255, 255, 255, 0.8)"
      ctx.shadowBlur = 8
      selectedIds.forEach(id => {
        const obj = objects.find(o => o.object_id === id)
        if (obj) {
          ctx.strokeRect(
            obj.bbox[0] * scale,
            obj.bbox[1] * scale,
            (obj.bbox[2] - obj.bbox[0]) * scale,
            (obj.bbox[3] - obj.bbox[1]) * scale
          )
        }
      })
      ctx.shadowBlur = 0
    }
  }, [ready, selectedIds, scale, objects])

  // 4. Redraw UI Canvas (Hover Only)
  useEffect(() => {
    if (!ready) return
    const ctx = uiCanvasRef.current.getContext('2d')
    const cw = uiCanvasRef.current.width
    const ch = uiCanvasRef.current.height
    ctx.clearRect(0, 0, cw, ch)

    if (hoveredId !== null && !selectedIds.has(hoveredId)) {
      // White tint glow effect
      ctx.save()
      ctx.globalAlpha = 0.1
      ctx.fillStyle = "white"
      ctx.fillRect(0, 0, cw, ch)
      
      ctx.globalCompositeOperation = "destination-in"
      ctx.globalAlpha = 1.0
      ctx.drawImage(maskCanvases.current[hoveredId], 0, 0, cw, ch)
      
      ctx.globalCompositeOperation = "source-over"
      ctx.globalAlpha = 0.4
      ctx.drawImage(maskCanvases.current[hoveredId], 0, 0, cw, ch)
      ctx.restore()
    }
  }, [ready, hoveredId, selectedIds])

  // Hit Detection
  const getObjectAtPoint = useCallback((cx, cy) => {
    const ix = Math.floor(cx / scale)
    const iy = Math.floor(cy / scale)
    const h = imageDim.height
    const w = imageDim.width
    if (ix < 0 || ix >= w || iy < 0 || iy >= h) return null

    const rleIdx = ix * h + iy // Column-major
    
    // Objects sorted by area ascending (smallest first)
    const smallToBig = [...objects].sort((a, b) => a.area - b.area)
    for (const obj of smallToBig) {
      const mask = decodedMasks.current[obj.object_id]
      if (mask && mask[rleIdx] === 1) return obj
    }
    return null
  }, [scale, objects, imageDim])

  const handleMouseMove = (e) => {
    const rect = uiCanvasRef.current.getBoundingClientRect()
    const x = e.clientX - rect.left
    const y = e.clientY - rect.top
    setMousePos({ x: e.clientX, y: e.clientY })
    
    const obj = getObjectAtPoint(x, y)
    setHoveredId(obj ? obj.object_id : null)
  }

  const handleClick = (e) => {
    const rect = uiCanvasRef.current.getBoundingClientRect()
    const x = e.clientX - rect.left
    const y = e.clientY - rect.top
    const obj = getObjectAtPoint(x, y)
    if (obj) {
      const id = obj.object_id
      const newHistory = [...selectionHistory, id]
      const newSelected = new Set(selectedIds)
      newSelected.add(id)
      
      setSelectionHistory(newHistory)
      setSelectedIds(newSelected)
    }
  }

  const handleUndo = () => {
    if (selectionHistory.length === 0) return
    const newHistory = [...selectionHistory]
    const lastId = newHistory.pop()
    
    // Only remove from Set if no other instance of this ID exists in history
    // (though in this interaction model we always add, we don't toggle)
    const newSelected = new Set()
    newHistory.forEach(id => newSelected.add(id))
    
    setSelectionHistory(newHistory)
    setSelectedIds(newSelected)
  }

  const handleReset = () => {
    setSelectionHistory([])
    setSelectedIds(new Set())
  }

  return (
    <div style={{ width: '100%', position: 'relative' }}>
      <div 
        ref={wrapperRef}
        className="canvas-interactive-wrapper"
        style={{
          position: 'relative',
          width: '100%',
          overflow: 'hidden',
          borderRadius: '12px',
          cursor: hoveredId !== null ? 'pointer' : 'crosshair',
          background: '#f3f4f6',
          boxShadow: '0 4px 20px rgba(0,0,0,0.08)',
          aspectRatio: `${imageDim.width} / ${imageDim.height}`
        }}
      >
        <canvas ref={imageCanvasRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', zIndex: 1 }} />
        <canvas ref={maskCanvasRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', zIndex: 2 }} />
        <canvas 
          ref={uiCanvasRef} 
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoveredId(null)}
          onClick={handleClick}
          style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', zIndex: 3 }} 
        />

        {/* Tooltip */}
        {hoveredId !== null && (
          <div style={{
            position: 'fixed',
            left: mousePos.x + 15,
            top: mousePos.y - 30,
            background: 'rgba(26, 26, 46, 0.9)',
            color: 'white',
            padding: '6px 14px',
            borderRadius: '8px',
            fontSize: '12px',
            pointerEvents: 'none',
            zIndex: 1000,
            boxShadow: '0 4px 12px rgba(0,0,0,0.3)',
            border: '1px solid rgba(255,255,255,0.1)'
          }}>
            Click to select · Object {hoveredId + 1}
          </div>
        )}
      </div>

      {/* Floating Action Bar */}
      <div style={{ 
        display: 'flex', 
        justifyContent: 'space-between', 
        alignItems: 'center', 
        padding: '20px 0',
        width: '100%'
      }}>
        <div style={{ flex: 1 }}>
          {selectedIds.size === 0 ? (
            <span style={{ color: '#9CA3AF', fontSize: '14px' }}>Click on any region to select it</span>
          ) : (
            <span style={{ 
              background: '#6C47FF', color: 'white', padding: '6px 16px', 
              borderRadius: '20px', fontSize: '13px', fontWeight: '500' 
            }}>
              {selectedIds.size} region(s) selected
            </span>
          )}
        </div>

        <div style={{ flex: 1, display: 'flex', justifyContent: 'center', gap: '30px' }}>
          <button 
            onClick={handleUndo} 
            disabled={selectionHistory.length === 0}
            style={{ 
              background: 'transparent', border: 'none', color: selectionHistory.length === 0 ? '#D1D5DB' : '#6B7280', 
              cursor: selectionHistory.length === 0 ? 'not-allowed' : 'pointer', fontSize: '14px', display: 'flex', alignItems: 'center', gap: '4px' 
            }}
          >
            ↩ Undo
          </button>
          <button 
            onClick={handleReset} 
            style={{ 
              background: 'transparent', border: 'none', color: selectedIds.size === 0 ? '#D1D5DB' : '#EF4444', 
              cursor: selectedIds.size === 0 ? 'not-allowed' : 'pointer', fontSize: '14px', display: 'flex', alignItems: 'center', gap: '4px' 
            }}
            disabled={selectedIds.size === 0}
          >
            ✕ Reset
          </button>
        </div>

        <div style={{ flex: 1, display: 'flex', justifyContent: 'flex-end' }}>
          <button 
            className="proceed-btn-new"
            disabled={selectedIds.size === 0 || isProcessing || !ready}
            onClick={() => onProceed(Array.from(selectedIds))}
            style={{
              background: selectedIds.size === 0 ? '#E5E5E5' : '#6C47FF',
              color: selectedIds.size === 0 ? '#9CA3AF' : 'white',
              padding: '10px 24px',
              borderRadius: '10px',
              border: 'none',
              fontWeight: '600',
              cursor: selectedIds.size === 0 ? 'not-allowed' : 'pointer',
              transition: 'all 0.15s ease',
              display: 'flex',
              alignItems: 'center',
              gap: '8px'
            }}
          >
            {isProcessing && <div className="spinner-small" />}
            Proceed →
          </button>
        </div>
      </div>

      <style dangerouslySetInnerHTML={{ __html: `
        .spinner-small {
          width: 16px; height: 16px; border: 2px solid white; border-top-color: transparent; border-radius: 50%; animation: spin 0.8s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .proceed-btn-new:not(:disabled):hover {
          background: #5538DD;
          transform: scale(1.03);
        }
      `}} />
    </div>
  )
}
