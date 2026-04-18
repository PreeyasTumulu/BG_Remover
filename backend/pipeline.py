"""
pipeline.py — SmartBG Remover AI Pipeline

Implements YOLO-based product detection + SAM-based segmentation + background removal.
All inference runs on CPU only.
"""

import io
import os
import time
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator

# ─── Paths ────────────────────────────────────────────────────────────────────
BACKEND_DIR = Path(__file__).parent
MODELS_DIR  = BACKEND_DIR / "models"
OUTPUTS_DIR = BACKEND_DIR / "outputs"

SAM_CHECKPOINT_URL  = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_CHECKPOINT_PATH = MODELS_DIR / "sam_vit_b.pth"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Global model handles ──────────────────────────────────────────────────────
_yolo_model: Optional[YOLO]          = None
_sam_predictor: Optional[SamPredictor] = None
_mask_generator: Optional[SamAutomaticMaskGenerator] = None
_models_loaded: bool                 = False


# ─── Step 1: Model Loading ─────────────────────────────────────────────────────

def _download_sam_checkpoint() -> None:
    """Download SAM ViT-B checkpoint if it doesn't exist."""
    if SAM_CHECKPOINT_PATH.exists():
        print(f"[pipeline] SAM checkpoint already exists at {SAM_CHECKPOINT_PATH}")
        return
    print(f"[pipeline] Downloading SAM ViT-B checkpoint (~375 MB) ...")
    urllib.request.urlretrieve(SAM_CHECKPOINT_URL, SAM_CHECKPOINT_PATH)
    print(f"[pipeline] SAM checkpoint downloaded to {SAM_CHECKPOINT_PATH}")


def load_models() -> None:
    """
    Load (or lazily download) YOLOv8n and SAM ViT-B models.
    Safe to call multiple times; subsequent calls are no-ops.
    """
    global _yolo_model, _sam_predictor, _mask_generator, _models_loaded

    if _models_loaded:
        return

    # — YOLOv8 (auto-downloads yolov8n.pt on first run) —
    print("[pipeline] Loading YOLOv8n model ...")
    _yolo_model = YOLO("yolov8n.pt")

    # — SAM ViT-B —
    _download_sam_checkpoint()
    print("[pipeline] Loading SAM ViT-B model ...")
    sam = sam_model_registry["vit_b"](checkpoint=str(SAM_CHECKPOINT_PATH))
    sam.to(device="cpu")
    _sam_predictor = SamPredictor(sam)

    # — SAM Automatic Mask Generator —
    print("[pipeline] Initializing SAM Automatic Mask Generator (points_per_side=16) ...")
    _mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=12,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.92,
        crop_n_layers=0,
        min_mask_region_area=800
    )

    _models_loaded = True
    print("[pipeline] All models loaded successfully.")


def is_models_loaded() -> bool:
    return _models_loaded


# ─── Step 2: YOLO Detection ────────────────────────────────────────────────────

def detect_product(image_bgr: np.ndarray) -> list[list[int]]:
    """
    Run YOLOv8 on image_bgr and return bounding boxes as [x1, y1, x2, y2].

    Filters predictions with confidence > 0.4. Falls back to full image bounding
    box if no detection passes the threshold.
    """
    assert _yolo_model is not None, "Models not loaded. Call load_models() first."

    h, w = image_bgr.shape[:2]
    results = _yolo_model.predict(image_bgr, device="cpu", verbose=False)
    boxes = []

    best_fallback_conf = 0.0
    best_fallback_box = None

    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            if conf > 0.4:
                boxes.append([int(x1), int(y1), int(x2), int(y2)])
            if conf > best_fallback_conf:
                best_fallback_conf = conf
                best_fallback_box = [int(x1), int(y1), int(x2), int(y2)]

    if not boxes:
        if best_fallback_box is not None:
            print(f"[pipeline] No high-confidence detections. Reverting to highest confidence box: {best_fallback_conf:.2f}")
            boxes = [best_fallback_box]
        else:
            print("[pipeline] No detections at all. Using Canny edge detection for bounding box.")
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 20, 100)
            coords = cv2.findNonZero(edges)
            if coords is not None:
                x, y, bw, bh = cv2.boundingRect(coords)
                # Add a small padding (5%)
                pad_x, pad_y = int(w*0.05), int(h*0.05)
                bx1 = max(0, x - pad_x)
                by1 = max(0, y - pad_y)
                bx2 = min(w, x + bw + pad_x)
                by2 = min(h, y + bh + pad_y)
                boxes = [[bx1, by1, bx2, by2]]
            else:
                boxes = [[int(w*0.05), int(h*0.05), int(w*0.95), int(h*0.95)]]

    return boxes


# ─── Step 3: SAM Segmentation ──────────────────────────────────────────────────

def _pick_best_sam_mask(masks: np.ndarray, image_hw: tuple[int, int]) -> np.ndarray:
    """
    Choose the best mask from SAM multimask output.

    Prefer a large foreground region; reject near full-frame masks (often "everything")
    and tiny speckles.
    """
    h, w = image_hw
    img_area = h * w
    best = None
    best_area = -1
    for m in masks:
        area = int(m.sum())
        if area > int(0.92 * img_area):
            continue
        if area < int(0.0015 * img_area):
            continue
        if area > best_area:
            best_area = area
            best = m
    if best is not None:
        return best.astype(np.uint8)
    # Fallback: largest mask that isn't empty
    idx = int(np.argmax([float(m.sum()) for m in masks]))
    return masks[idx].astype(np.uint8)


def segment_with_sam(image_rgb: np.ndarray, box_xyxy: list[int]) -> np.ndarray:
    """
    Use SAM to produce a binary segmentation mask from a bounding box prompt.

    Args:
        image_rgb: HxWx3 uint8 RGB image.
        box_xyxy:  [x1, y1, x2, y2] bounding box.

    Returns:
        Binary mask (uint8) of shape HxW, values 0 or 1.
    """
    assert _sam_predictor is not None, "Models not loaded. Call load_models() first."

    _sam_predictor.set_image(image_rgb)

    input_box = np.array(box_xyxy, dtype=np.float32)

    masks, scores, _ = _sam_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_box[None, :],
        multimask_output=True,
    )

    h, w = image_rgb.shape[:2]
    return _pick_best_sam_mask(masks, (h, w))


def segment_with_sam_center_point(image_rgb: np.ndarray) -> np.ndarray:
    """Segment the object under the image center (good for centered flowers/portraits)."""
    assert _sam_predictor is not None, "Models not loaded. Call load_models() first."
    _sam_predictor.set_image(image_rgb)
    h, w = image_rgb.shape[:2]
    pts = np.array([[w // 2, h // 2]], dtype=np.float32)
    lbl = np.array([1], dtype=np.int32)
    masks, scores, _ = _sam_predictor.predict(
        point_coords=pts,
        point_labels=lbl,
        box=None,
        multimask_output=True,
    )
    return _pick_best_sam_mask(masks, (h, w))


# ─── Step 4: Background Removal ───────────────────────────────────────────────

def remove_background(image_bgr: np.ndarray, mask: np.ndarray, feather: bool = True) -> Image.Image:
    """
    Remove image background using the provided binary mask.
    Applies optional feathering for smooth professional edges.

    Args:
        image_bgr: Original BGR image from OpenCV.
        mask:      Binary mask (uint8, HxW, values 0 or 1).
        feather:   If True, applies Gaussian blur and soft thresholding.

    Returns:
        RGBA PIL Image where background pixels are fully transparent.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    if feather:
        # Morphological cleanup to remove tiny noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Soft feathering via Gaussian blur
        mask_float = mask_clean.astype(np.float32)
        # Blur radius proportional to image size (e.g., 0.5% of max dimension)
        blur_radius = max(3, int(max(image_bgr.shape[:2]) * 0.003))
        if blur_radius % 2 == 0: blur_radius += 1
        
        mask_blurred = cv2.GaussianBlur(mask_float, (blur_radius, blur_radius), 0)
        
        # Rescale for better edge contrast while keeping softness
        # High-pass filter style tuning
        alpha = np.clip((mask_blurred - 0.1) / 0.8 * 255, 0, 255).astype(np.uint8)
    else:
        alpha = (mask * 255).astype(np.uint8)

    pil_image = Image.fromarray(image_rgb).convert("RGBA")
    alpha_pil = Image.fromarray(alpha, mode="L")
    pil_image.putalpha(alpha_pil)
    
    return pil_image


# ─── Step 5: White Background Option ──────────────────────────────────────────

def apply_white_background(rgba_image: Image.Image) -> Image.Image:
    """
    Composite the RGBA image onto a plain white background.

    Args:
        rgba_image: PIL RGBA image with transparent background.

    Returns:
        RGB PIL Image with white background.
    """
    white_bg = Image.new("RGB", rgba_image.size, (255, 255, 255))
    # Use the alpha channel of rgba_image as compositing mask
    white_bg.paste(rgba_image, mask=rgba_image.split()[3])
    return white_bg


# ─── Step 6: Main Pipeline Function ───────────────────────────────────────────

# ─── Step 6: Main Pipeline Function ───────────────────────────────────────────

# ─── Constants ────────────────────────────────────────────────────────────────
OBJECT_COLORS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
    "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F",
    "#BB8FCE", "#85C1E9"
]


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    """Serialize a PIL image to PNG bytes with high quality."""
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3, optimize=True)
    buf.seek(0)
    return buf.read()


def _mask_to_run_lengths(binary_mask: np.ndarray) -> list[int]:
    """
    Convert a binary mask to a list of run lengths (COCO-style).
    Starts with 0s (background).
    """
    # Flatten in Fortran order (column-major) as per COCO standard
    flat = binary_mask.ravel(order='F')
    
    # Find indices where values change
    changes = np.diff(flat, prepend=0 if flat[0] == 1 else 0) # This is tricky
    # Let's do it simply
    diff = np.diff(flat)
    change_indices = np.where(diff != 0)[0] + 1
    
    # Run lengths are the distances between changes
    indices = np.concatenate(([0], change_indices, [len(flat)]))
    lengths = np.diff(indices).tolist()
    
    # Ensure it starts with 0s if the first pixel is 1
    if flat[0] == 1:
        lengths.insert(0, 0)
        
    return lengths


def detect_all_objects(image_bytes: bytes) -> dict:
    """
    Detect ALL objects in an image using SAM's built-in SamAutomaticMaskGenerator.
    No YOLO class names, just geometric regions.
    """
    assert _mask_generator is not None, "Models not loaded. Call load_models() first."

    # 1. Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Unable to decode image.")
    
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    # 2. Defensive resizing for CPU stability
    # If image is very large, SAM automatic generation can be extremely slow/memory intensive on CPU.
    max_dim = 1024
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        image_for_sam = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        image_for_sam = image_rgb
        scale = 1.0

    # 3. Run SAM automatic mask generation
    # Returns a list of dicts: "segmentation" (H,W bool array), "bbox" [x,y,w,h], "area", etc.
    raw_masks = _mask_generator.generate(image_for_sam)

    # 4. Sort masks by area descending (larger objects first)
    raw_masks = sorted(raw_masks, key=lambda x: x["area"], reverse=True)

    # 5. Filter out the full-image mask (background mask)
    total_pixels = image_for_sam.shape[0] * image_for_sam.shape[1]
    raw_masks = [m for m in raw_masks if m["area"] < total_pixels * 0.85]

    # 5. Double-check min_mask_region_area (already handled by generator but good to be clear)
    raw_masks = [m for m in raw_masks if m["area"] >= 800]

    # 6. Build the output objects list
    OBJECT_COLORS_EXPANDED = [
        "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
        "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F",
        "#BB8FCE", "#85C1E9", "#F0A500", "#C0392B",
        "#27AE60", "#2980B9", "#8E44AD", "#F39C12"
    ]

    objects = []
    for idx, mask_data in enumerate(raw_masks):
        seg = mask_data["segmentation"].astype(np.uint8)
        
        # If we resized, we MUST resize the mask back to original dimensions
        if scale != 1.0:
            seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
            
        # Convert bbox [x, y, w, h] and scale back
        bx, by, bw, bh = mask_data["bbox"]
        if scale != 1.0:
            bx, by, bw, bh = bx / scale, by / scale, bw / scale, bh / scale
        
        bbox = [int(bx), int(by), int(bx + bw), int(by + bh)]
        
        # Recalculate area for original size
        area = int(np.sum(seg))
        
        # Encode mask as RLE for sending to frontend
        run_lengths = _mask_to_run_lengths(seg)

        # Generate area-based labels
        label = f"Object {idx + 1}"
        
        objects.append({
            "object_id": idx,
            "class_name": label,
            "confidence": round(float(mask_data.get("predicted_iou", 0.0)), 2),
            "stability": round(float(mask_data.get("stability_score", 0.0)), 2),
            "bbox": bbox,
            "area": area,
            "mask_rle": {
                "size": [h, w],
                "counts": run_lengths
            },
            "color": OBJECT_COLORS_EXPANDED[idx % len(OBJECT_COLORS_EXPANDED)]
        })

    return {
        "objects": objects,
        "image_width": w,
        "image_height": h,
        "total_objects_found": len(objects)
    }


def process_selected_objects(
    image_bytes: bytes,
    selected_object_ids: list[int],
    all_objects: list[dict]
) -> dict:
    """
    Keep ONLY the selected objects, remove everything else.
    Applies morphological cleanup and edge feathering for pro results.
    """
    t_start_total = time.time()

    # 1. Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Unable to decode image.")
    H, W = image_bgr.shape[:2]

    # 2. Build combined binary mask from selected object IDs
    combined_mask = np.zeros((H, W), dtype=np.uint8)
    for obj in all_objects:
        if obj["object_id"] in selected_object_ids:
            # Decode my list-based RLE (column-major)
            counts = obj["mask_rle"]["counts"]
            binary_mask = np.zeros(H * W, dtype=np.uint8)
            pixel = 0
            val = 0
            for length in counts:
                binary_mask[pixel : pixel + length] = val
                pixel += length
                val = 1 - val
            binary_mask = binary_mask.reshape((H, W), order='F')
            combined_mask = np.logical_or(combined_mask, binary_mask).astype(np.uint8)

    # 3. Use the improved unified background removal function
    transparent_pil = remove_background(image_bgr, combined_mask, feather=True)

    # 4. White background version
    white_bg = apply_white_background(transparent_pil)

    # 5. Export both as PNG bytes with high quality
    def to_png_bytes(img):
        buf = io.BytesIO()
        # Use high compression and optimization for best balance of quality/size
        img.save(buf, format="PNG", compress_level=3, optimize=True)
        return buf.getvalue()

    transparent_bytes = to_png_bytes(transparent_pil)
    white_bytes = to_png_bytes(white_bg)

    return {
        "transparent_png_bytes": transparent_bytes,
        "white_bg_png_bytes": white_bytes,
        "selected_count": len(selected_object_ids),
        "processing_time_seconds": round(time.time() - t_start_total, 2)
    }


def _corners_uniform_solid_background(image_bgr: np.ndarray, max_corner_dist: float = 48.0) -> bool:
    """
    True when the four corners look like one solid studio background (chroma-key safe).

    Natural/outdoor photos usually have very different corner colours (sky, grass, path),
    so we must not run remove_graphic_background on them — it assumes corners sample the bg.
    """
    h, w = image_bgr.shape[:2]
    c1 = image_bgr[0:5, 0:5].reshape(-1, 3).mean(axis=0)
    c2 = image_bgr[0:5, w - 5 : w].reshape(-1, 3).mean(axis=0)
    c3 = image_bgr[h - 5 : h, 0:5].reshape(-1, 3).mean(axis=0)
    c4 = image_bgr[h - 5 : h, w - 5 : w].reshape(-1, 3).mean(axis=0)
    corners = np.stack([c1, c2, c3, c4], axis=0)
    dists = np.linalg.norm(corners[:, None, :] - corners[None, :, :], axis=2)
    # Upper triangle without diagonal
    iu = np.triu_indices(4, k=1)
    return float(dists[iu].max()) <= max_corner_dist


def remove_graphic_background(image_bgr: np.ndarray) -> tuple[Image.Image, np.ndarray]:
    """
    Remove a solid color background from a logo/graphic image.
    Uses chroma-key alpha matting based on the image corners.
    Returns the RGBA PIL image and the binary mask (for evaluation).
    """
    h, w = image_bgr.shape[:2]
    # Sample 4 corners (each 5x5 block to avoid noise)
    c1 = image_bgr[0:5, 0:5].reshape(-1, 3).mean(axis=0)
    c2 = image_bgr[0:5, w-5:w].reshape(-1, 3).mean(axis=0)
    c3 = image_bgr[h-5:h, 0:5].reshape(-1, 3).mean(axis=0)
    c4 = image_bgr[h-5:h, w-5:w].reshape(-1, 3).mean(axis=0)
    
    bg_color = np.median([c1, c2, c3, c4], axis=0)
    
    # Calculate Euclidean color distance for all pixels
    diff = np.linalg.norm(image_bgr.astype(np.float32) - bg_color, axis=2)
    
    # Map distance to alpha for smooth anti-aliased edges
    # Widened tolerances to handle compression artifacts better
    tolerance_low = 10
    tolerance_high = 55
    
    alpha = np.clip((diff - tolerance_low) / (tolerance_high - tolerance_low) * 255, 0, 255).astype(np.uint8)
    
    # Generate binary mask for the evaluator (0 or 1)
    binary_mask = (alpha > 127).astype(np.uint8)
    
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb).convert("RGBA")
    
    # We apply a small morphological cleanup to the alpha mask itself
    # to remove speckles and smooth the logo edges slightly
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    alpha_pil = Image.fromarray(alpha, mode="L")
    pil_image.putalpha(alpha_pil)
    
    return pil_image, binary_mask

def _detect_product_with_conf(image_bgr: np.ndarray) -> tuple[list[list[int]], float]:
    """Helper to return boxes along with the highest confidence found."""
    assert _yolo_model is not None, "Models loaded?"
    h, w = image_bgr.shape[:2]
    results = _yolo_model.predict(image_bgr, device="cpu", verbose=False)
    
    boxes = []
    best_fallback_conf = 0.0
    best_fallback_box = None

    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            if conf > 0.4:
                boxes.append([int(x1), int(y1), int(x2), int(y2)])
            if conf > best_fallback_conf:
                best_fallback_conf = conf
                best_fallback_box = [int(x1), int(y1), int(x2), int(y2)]

    if not boxes:
        if best_fallback_box is not None:
            boxes = [best_fallback_box]
        else:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 20, 100)
            coords = cv2.findNonZero(edges)
            if coords is not None:
                x, y, bw, bh = cv2.boundingRect(coords)
                pad_x, pad_y = int(w*0.05), int(h*0.05)
                boxes = [[max(0, x - pad_x), max(0, y - pad_y), min(w, x + bw + pad_x), min(h, y + bh + pad_y)]]
            else:
                boxes = [[int(w*0.05), int(h*0.05), int(w*0.95), int(h*0.95)]]

    return boxes, best_fallback_conf


def _box_area(box: list[int]) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _largest_area_box(boxes: list[list[int]]) -> list[int]:
    """YOLO may return several boxes; the first is not always the main subject."""
    if not boxes:
        raise ValueError("empty boxes")
    return max(boxes, key=_box_area)


def _mask_coverage_fraction(mask: np.ndarray, h: int, w: int) -> float:
    return float(mask.sum()) / float(h * w) if h * w else 0.0


def detect_product(image_bgr: np.ndarray) -> list[list[int]]:
    """Public wrapper preserving original signature."""
    boxes, _ = _detect_product_with_conf(image_bgr)
    return boxes


def process_image(
    image_bytes: bytes,
    apply_white_bg: bool = False,
    logo_chroma: bool = False,
) -> dict:
    """Full end-to-end background removal pipeline."""
    t_start = time.perf_counter()

    nparr = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Unable to decode image bytes. The file may be corrupted.")

    h, w = image_bgr.shape[:2]

    # Detect product and check confidence
    boxes, highest_conf = _detect_product_with_conf(image_bgr)
    best_box = _largest_area_box(boxes)

    # Chroma-key is opt-in for logos or graphics on solid backgrounds
    use_graphic_matting = (
        logo_chroma
        and highest_conf < 0.35  # Slightly higher threshold for logos that might trigger weak YOLO detections
        and _corners_uniform_solid_background(image_bgr, max_corner_dist=32.0)
    )

    if use_graphic_matting:
        print(
            f"[pipeline] logo_chroma + low/mid conf ({highest_conf:.2f}) + uniform corners — "
            "graphic matting."
        )
        transparent_img, mask = remove_graphic_background(image_bgr)
    else:
        print(f"[pipeline] Multi-box SAM segmentation (conf max={highest_conf:.2f}, found {len(boxes)} boxes).")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Build a combined mask from ALL detected high-confidence boxes
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        
        # If we have multiple boxes, combine them
        # Otherwise use the best_box found (which handles fallback cases)
        target_boxes = boxes if len(boxes) > 0 else [best_box]
        
        for idx, box in enumerate(target_boxes):
            print(f"[pipeline] Processing box {idx+1}/{len(target_boxes)} Area: {_box_area(box)}px")
            m = segment_with_sam(image_rgb, box)
            combined_mask = np.logical_or(combined_mask, m).astype(np.uint8)
        
        mask = combined_mask
        cov = _mask_coverage_fraction(mask, h, w)
        
        # repair tiny masks if still problematic
        if cov < 0.04:
            print(f"[pipeline] Total mask coverage {cov*100:.1f}% — trying center-point SAM.")
            mask_cp = segment_with_sam_center_point(image_rgb)
            cov_cp = _mask_coverage_fraction(mask_cp, h, w)
            if cov_cp > cov:
                mask, cov = mask_cp, cov_cp
        
        if cov < 0.04:
            margin = 0.02
            fb = [int(w*margin), int(h*margin), int(w*(1.0-margin)), int(h*(1.0-margin))]
            print(f"[pipeline] Total mask coverage {cov*100:.1f}% — trying near full-frame box.")
            mask_fb = segment_with_sam(image_rgb, fb)
            if _mask_coverage_fraction(mask_fb, h, w) > cov:
                mask = mask_fb

        transparent_img = remove_background(image_bgr, mask, feather=True)

    transparent_bytes = _pil_to_png_bytes(transparent_img)

    white_img = apply_white_background(transparent_img)
    white_bg_bytes = _pil_to_png_bytes(white_img)

    mask_coverage = float(mask.sum()) / float(h * w) * 100.0

    t_end = time.perf_counter()

    return {
        "transparent_png_bytes":   transparent_bytes,
        "white_bg_png_bytes":      white_bg_bytes,
        "bbox":                    best_box,
        "mask_coverage_percent":   round(mask_coverage, 2),
        "processing_time_seconds": round(t_end - t_start, 3),
    }
