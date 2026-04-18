"""
main.py — SmartBG Remover FastAPI Application

Endpoints:
  GET  /health        — liveness check
  POST /remove-bg     — background removal pipeline
  POST /evaluate      — mask evaluation metrics
"""

import asyncio
import base64
import io
import time
import traceback
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

from evaluator import evaluate_mask
from pipeline import (
    is_models_loaded, 
    load_models, 
    process_image, 
    detect_all_objects, 
    process_selected_objects
)


# ─── Session Management ────────────────────────────────────────────────────────

# Stores: { session_id: { "image": bytes, "objects": [...], "created_at": float } }
active_sessions: dict[str, dict] = {}

async def _session_cleanup_task():
    """Background task to expire sessions older than 10 minutes."""
    while True:
        await asyncio.sleep(60)  # check every minute
        now = time.time()
        expired_ids = [
            sid for sid, data in active_sessions.items()
            if now - data["created_at"] > 600  # 10 minutes
        ]
        for sid in expired_ids:
            del active_sessions[sid]
            print(f"[main] Session {sid} expired and removed.")


# ─── Lifespan (startup / shutdown) ────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load all AI models before the server starts accepting requests."""
    print("[main] Starting up — loading models …")
    load_models()
    
    # Start cleanup task
    cleanup_task = asyncio.create_task(_session_cleanup_task())
    
    print("[main] Models ready. Server is accepting requests.")
    yield
    cleanup_task.cancel()
    print("[main] Shutting down.")


# ─── App factory ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SmartBG Remover API",
    description="AI-powered product background removal for e-commerce sellers.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins so the React dev server (localhost:5173) can reach the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Schemas ────────────────────────────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    predicted_mask_b64:    str  # base64-encoded PNG of predicted mask
    ground_truth_mask_b64: str  # base64-encoded PNG of ground truth mask


class RemoveSelectedRequest(BaseModel):
    session_id: str
    selected_object_ids: list[int]
    white_bg: bool = False


# ─── Helpers ────────────────────────────────────────────────────────────────────

def _bytes_to_binary_mask(png_bytes: bytes) -> np.ndarray:
    """Decode a base64 PNG mask image to a binary uint8 numpy array."""
    img = Image.open(io.BytesIO(png_bytes)).convert("L")
    arr = np.array(img)
    return (arr > 127).astype(np.uint8)


# ─── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", summary="Health / liveness check")
async def health():
    """Returns API status and whether AI models have been loaded."""
    return {"status": "ok", "models_loaded": is_models_loaded()}


@app.post("/remove-bg", summary="Remove product background")
async def remove_bg(
    file: UploadFile = File(..., description="Product image (jpg / png)"),
    white_bg: bool = Query(False, description="Return white-background version"),
    logo_chroma: bool = Query(
        False,
        description="Use corner chroma-key for flat logos on solid backgrounds. "
        "Do not use for natural/outdoor photos.",
    ),
):
    """
    Upload a product image and receive background-removed results as base64 PNGs.

    - **file**: Image file (JPEG or PNG).
    - **white_bg**: If `true`, also applies a white background to the result.
    - **logo_chroma**: Optional chroma-key path for logos; default is SAM-only (better for photos).
    """
    # Validate content type
    if file.content_type not in {"image/jpeg", "image/png", "image/jpg",
                                  "image/webp", "image/bmp"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. "
                   f"Please upload a JPEG, PNG, WebP, or BMP image.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = process_image(
            image_bytes,
            apply_white_bg=white_bg,
            logo_chroma=logo_chroma,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Model inference failed: {str(exc)}",
        )

    transparent_b64 = base64.b64encode(result["transparent_png_bytes"]).decode("utf-8")
    white_bg_b64    = base64.b64encode(result["white_bg_png_bytes"]).decode("utf-8")

    return JSONResponse(
        content={
            "transparent_image":       transparent_b64,
            "white_bg_image":          white_bg_b64,
            "bbox":                    result["bbox"],
            "mask_coverage_percent":   result["mask_coverage_percent"],
            "processing_time_seconds": result["processing_time_seconds"],
        }
    )


@app.post("/evaluate", summary="Evaluate segmentation mask quality")
async def evaluate(body: EvaluateRequest):
    """
    Compare a predicted segmentation mask against a ground-truth mask and
    return quality metrics (IoU, Precision, Recall, F1, Dice, Edge Sharpness).
    """
    try:
        pred_bytes = base64.b64decode(body.predicted_mask_b64)
        gt_bytes   = base64.b64decode(body.ground_truth_mask_b64)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid base64 encoding. Both masks must be base64-encoded PNGs.",
        )

    try:
        pred_mask = _bytes_to_binary_mask(pred_bytes)
        gt_mask   = _bytes_to_binary_mask(gt_bytes)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to decode mask images: {str(exc)}",
        )

    try:
        metrics = evaluate_mask(pred_mask, gt_mask)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed: {str(exc)}",
        )

    return JSONResponse(content=metrics)


@app.post("/detect-objects", summary="Detect all objects in an image")
async def detect_objects(file: UploadFile = File(...)):
    """
    Detect all objects using YOLO + SAM and start a selection session.
    """
    if file.content_type not in {"image/jpeg", "image/png", "image/jpg", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image format.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        data = detect_all_objects(image_bytes)
        
        # Generate session
        session_id = str(uuid.uuid4())
        active_sessions[session_id] = {
            "image": image_bytes,
            "objects": data["objects"],
            "created_at": time.time()
        }

        # Generate a small preview for the UI
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        max_size = 800
        if img.width > max_size or img.height > max_size:
            img.thumbnail((max_size, max_size))
        
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        preview_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return {
            "session_id": session_id,
            "objects": data["objects"],
            "image_width": data["image_width"],
            "image_height": data["image_height"],
            "total_objects_found": data["total_objects_found"],
            "preview_image_b64": preview_b64
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500, 
            detail=f"Detection failed: {str(exc)}"
        )


@app.post("/remove-selected", summary="Remove background keeping only selected objects")
async def remove_selected(body: RemoveSelectedRequest):
    """
    Apply background removal using a combined mask of selected objects.
    """
    if body.session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session expired. Please re-upload.")

    session = active_sessions[body.session_id]
    
    try:
        data = process_selected_objects(
            image_bytes=session["image"],
            selected_object_ids=body.selected_object_ids,
            all_objects=session["objects"]
        )
        
        return {
            "transparent_image": base64.b64encode(data["transparent_png_bytes"]).decode("utf-8"),
            "white_bg_image": base64.b64encode(data["white_bg_png_bytes"]).decode("utf-8"),
            "selected_count": data["selected_count"],
            "processing_time_seconds": data["processing_time_seconds"]
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
