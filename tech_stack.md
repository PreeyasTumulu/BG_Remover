# SmartBG Remover Technology Stack

The application is built using a modern, high-performance stack for real-time background removal and interactive object segmentation.

---

### Backend Components
The backend is powered by **Python** and **FastAPI**, designed for asynchronous processing of heavy AI workloads.

- **FastAPI**: A high-performance, asynchronous web framework for building APIs.
- **Uvicorn**: ASGI server for running the FastAPI application.
- **AI/ML Infrastructure**:
    - **YOLOv8 (Ultralytics)**: Robust object detection for the standard "Remove Background" mode.
    - **SAM (Segment Anything Model by Meta AI)**: Zero-shot segmentation for the "Selective Object Mode".
    - **PyTorch**: Underlying deep learning framework for SAM and YOLO.
- **Image Processing**:
    - **OpenCV (cv2)**: Core tool for morphological operations, alpha matting, and mask composition.
    - **NumPy**: Faster than standard lists for binary mask manipulation and image array processing.
    - **Pillow (PIL)**: Used for final PNG export, transparency handling, and format conversion.

---

### Frontend Components
The frontend is a **React** application built for speed and a premium interactive experience.

- **React 18**: The core library for building the declarative UI components.
- **Vite**: Modern build tool for fast Hot Module Replacement (HMR).
- **Styling & UI**:
    - **Vanilla CSS**: Custom design system featuring glassmorphism, smooth transitions, and responsive layouts.
    - **Canvas API**: A 3-layered canvas system for SAM-style interactive segmentation.
- **Interactions**:
    - **React Hooks**: Optimized state management with `useRef`, `useCallback`, and `useEffect` to ensure 60fps canvas performance.
    - **Multi-layer Composition**: Use of `globalCompositeOperation` for "punch-through" transparency reveals on-the-fly.

---

### Communication & Data
- **REST API**: Standard HTTP communication with the backend.
- **Base64 Encoding**: Seamless transmission of processed images and mask previews between the backend and frontend.
- **RLE (Run-Length Encoding)**: Efficiently transfers binary masks from the backend to the frontend for client-side rendering.
