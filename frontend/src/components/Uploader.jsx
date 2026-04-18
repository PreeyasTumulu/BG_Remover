import { useCallback, useRef, useState } from 'react'

const ACCEPTED = ['image/jpeg', 'image/jpg', 'image/png']
const MAX_SIZE  = 20 * 1024 * 1024 // 20 MB

function formatBytes(bytes) {
  if (bytes < 1024)       return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function Uploader({ onFile, onSubmit, isLoading, currentFile }) {
  const inputRef  = useRef(null)
  const [dragOver, setDragOver] = useState(false)
  const [previewUrl, setPreviewUrl] = useState(null)

  const handleFile = useCallback((file) => {
    if (!file) return
    if (!ACCEPTED.includes(file.type)) {
      alert('Please upload a JPG or PNG image.')
      return
    }
    if (file.size > MAX_SIZE) {
      alert('File is too large. Maximum size is 20 MB.')
      return
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    onFile(file)
  }, [onFile])

  const handleInputChange = (e) => {
    const file = e.target.files?.[0]
    if (file) handleFile(file)
    // Reset input so same file can be re-selected
    e.target.value = ''
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file) handleFile(file)
  }

  const handleDragOver = (e) => {
    e.preventDefault()
    setDragOver(true)
  }
  const handleDragLeave = () => setDragOver(false)

  const clearFile = () => {
    setPreviewUrl(null)
    onFile(null)
  }

  return (
    <div className="card">
      <div className="section-title">
        <span>📤</span> Upload Image
      </div>

      {/* Drop zone */}
      <div
        className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png"
          onChange={handleInputChange}
          style={{ display: 'none' }}
        />
        <span className="upload-icon">🖼️</span>
        <div className="upload-label">
          <strong>Drop your product image here</strong>
          <br />
          or click to browse
        </div>
        <div className="upload-formats">Accepts: JPG, JPEG, PNG · Max 20 MB</div>
      </div>

      {/* File preview */}
      {currentFile && previewUrl && (
        <div className="file-preview">
          <img src={previewUrl} alt="preview" />
          <div className="file-meta">
            <div className="file-name">{currentFile.name}</div>
            <div className="file-size">{formatBytes(currentFile.size)}</div>
          </div>
          <button
            className="file-clear-btn"
            onClick={clearFile}
            title="Remove image"
            aria-label="Remove selected image"
          >
            ✕
          </button>
        </div>
      )}

      {/* CTA button */}
      <button
        id="remove-bg-btn"
        className="btn-primary"
        disabled={!currentFile || isLoading}
        onClick={onSubmit}
      >
        {isLoading ? (
          <>
            <span className="btn-spinner" />
            Processing…
          </>
        ) : (
          <>✨ Remove Background</>
        )}
      </button>
    </div>
  )
}
