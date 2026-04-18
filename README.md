# SmartBG Remover

AI-powered product background removal tool for e-commerce sellers — built with YOLOv8 + SAM (Segment Anything Model) on the backend and React + Vite on the frontend.

---

## Tech Stack

| Layer     | Technology                                           |
|-----------|------------------------------------------------------|
| Detection | YOLOv8n (Ultralytics)                               |
| Segmentation | SAM ViT-B (Meta / facebookresearch)             |
| Backend   | FastAPI + Uvicorn (Python 3.10+)                    |
| Frontend  | React 18 + Vite 5                                   |
| Styling   | Vanilla CSS + Tailwind CDN                          |
| Inference | CPU-only (no CUDA required)                         |

---

## Setup & Getting Started

### Prerequisites
- Python 3.10 or newer
- Node.js 18 or newer
- Git

---

### Backend Setup

```bash
cd backend

# Make the setup script executable and run it
chmod +x setup_env.sh
./setup_env.sh

# Activate the virtual environment
source smartbg_env/bin/activate

# Start the API server
uvicorn main:app --reload --port 8000
```

> On **Windows (PowerShell)** skip `setup_env.sh` and run:
> ```powershell
> python -m venv smartbg_env
> smartbg_env\Scripts\Activate.ps1
> pip install --upgrade pip
> pip install -r requirements.txt
> uvicorn main:app --reload --port 8000
> ```

The server will auto-download `yolov8n.pt` (~6 MB) and `sam_vit_b_01ec64.pth` (~375 MB) on the **first startup**. Subsequent starts are instant.

---

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## How to Use

1. **Upload** — Drag and drop or click to select a product image (JPG / PNG).
2. **Configure** — Toggle "White background" if you need a white canvas instead of transparency.
3. **Remove** — Click **✨ Remove Background** (or press Ctrl+Enter). The result appears in the right panel with a Before/After slider for comparison.

---

## API Endpoints

### `GET /health`
Check server status and whether models are loaded.

**Response:**
```json
{ "status": "ok", "models_loaded": true }
```

---

### `POST /remove-bg`
Remove the background from an uploaded product image.

**Request:** `multipart/form-data`
| Field     | Type   | Description                             |
|-----------|--------|-----------------------------------------|
| `file`    | File   | Product image (JPG or PNG)              |
| `white_bg`| bool   | Query param — use white background mode |

**Response:**
```json
{
  "transparent_image":       "<base64 PNG>",
  "white_bg_image":          "<base64 PNG>",
  "bbox":                    [x1, y1, x2, y2],
  "mask_coverage_percent":   42.7,
  "processing_time_seconds": 3.14
}
```

---

### `POST /evaluate`
Evaluate a predicted segmentation mask against a ground truth mask.

**Request body (JSON):**
```json
{
  "predicted_mask_b64":     "<base64 PNG of predicted mask>",
  "ground_truth_mask_b64":  "<base64 PNG of ground truth mask>"
}
```

**Response:**
```json
{
  "iou_score":            0.87,
  "precision":            0.91,
  "recall":               0.85,
  "f1_score":             0.88,
  "dice_coefficient":     0.88,
  "edge_sharpness_score": 0.73
}
```

---

## Running Evaluation with a Ground Truth Mask

1. Process an image through the app to generate a predicted mask.
2. In the **Options** panel, enable the **"Show evaluation metrics"** toggle.
3. The "Evaluation Metrics Report" section appears at the bottom of the page.
4. Click **"Upload ground truth mask (PNG)"** and select your reference binary mask.
5. The app sends both masks to `POST /evaluate` and renders the metrics dashboard.

---

## Project Structure

```
smartbg-remover/
├── backend/
│   ├── main.py              # FastAPI app (3 endpoints)
│   ├── pipeline.py          # YOLO + SAM + mask logic
│   ├── evaluator.py         # IoU / F1 / Dice / edge metrics
│   ├── requirements.txt     # Python dependencies
│   ├── setup_env.sh         # venv creation + install script
│   ├── models/              # Downloaded model checkpoints (gitignored)
│   └── outputs/             # Temporary output images (gitignored)
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── api.js
│       ├── components/
│       │   ├── Uploader.jsx      # Drag-and-drop upload
│       │   ├── Toolbar.jsx       # Toggle switches
│       │   ├── ResultViewer.jsx  # Before/After slider + downloads
│       │   └── EvalReport.jsx    # Metrics cards + chart
│       └── styles/
│           └── global.css
└── README.md
```

---

## Known Limitations

- **Transparent / glass objects** — SAM may fail to segment glass bottles, liquids, or transparent packaging since there is no clear colour contrast with the background.
- **Similar-coloured backgrounds** — If the product colour is very close to the background colour, YOLO confidence may drop below the 0.4 threshold; the fallback full-image box is used but segmentation quality may be lower.
- **CPU inference speed** — SAM ViT-B is a large model. On a typical laptop CPU, processing a 1080p image takes 5–15 seconds.
- **Single product** — Only the most confidently detected object is segmented. Images with multiple distinct products will only have one removed.
- **Model formats** — The app expects JPEG or PNG inputs. HEIC/TIFF files are not supported.
