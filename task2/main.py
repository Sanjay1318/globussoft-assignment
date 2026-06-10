"""
Task 2 - Drone Count Detection
FastAPI service that accepts a sky image and detects drones using YOLOv8-nano.

Endpoints:
  POST /detect  — accepts an image file, returns bounding boxes,
                  confidence scores, and total drone count.
  GET  /health  — health check
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
import cv2
from ultralytics import YOLO
import io
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Drone Count Detection API",
    description="Detects drones in a sky image using YOLOv8-nano.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
# We use YOLOv8-nano (general COCO model).
# COCO class 14 == "bird", but for drone detection we use all detections
# and filter by a custom label if a fine-tuned model is available.
# For this assignment we treat every detection as a potential drone and
# allow the confidence threshold to control quality.
#
# To swap in a drone-specific model:
#   MODEL_PATH = "path/to/drone_yolov8n.pt"

MODEL_PATH = os.getenv("DRONE_MODEL_PATH", "yolov8n.pt")  # downloaded on first run
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))

print(f"[INFO] Loading model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print("[INFO] Model loaded successfully.")

# COCO class IDs to treat as "drone" candidates when using a general model.
# 0 = person included for demo; remove if you only want aerial objects.
# For a dedicated drone model, set DRONE_CLASS_IDS = None to use all classes.
DRONE_CLASS_IDS = None  # None = accept all classes from the model


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def decode_image(file_bytes: bytes) -> np.ndarray:
    """Decode raw bytes to an OpenCV BGR image."""
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Ensure it is a valid JPEG/PNG.")
    return img


def run_detection(img: np.ndarray, conf_threshold: float) -> dict:
    """Run YOLO inference and return structured results."""
    results = model.predict(source=img, conf=conf_threshold, verbose=False)

    bounding_boxes = []
    confidence_scores = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0].item())

            # Filter by class if DRONE_CLASS_IDS is specified
            if DRONE_CLASS_IDS is not None and cls_id not in DRONE_CLASS_IDS:
                continue

            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            conf = round(float(box.conf[0].item()), 4)
            label = model.names[cls_id]

            bounding_boxes.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "label": label,
                    "class_id": cls_id,
                }
            )
            confidence_scores.append(conf)

    return {
        "bounding_boxes": bounding_boxes,
        "confidence_scores": confidence_scores,
        "total_drones_detected": len(bounding_boxes),
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Health"])
def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/detect", tags=["Detection"])
async def detect_drones(file: UploadFile = File(...)):
    """
    Detect drones in an uploaded sky image.

    - **file**: JPEG or PNG image file

    Returns:
    - `bounding_boxes`: list of detected objects with coordinates and labels
    - `confidence_scores`: confidence value for each detection
    - `total_drones_detected`: integer count of detections
    """
    # Validate file type
    allowed_types = {"image/jpeg", "image/png", "image/jpg"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Use JPEG or PNG.",
        )

    # Read and decode image
    try:
        file_bytes = await file.read()
        img = decode_image(file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Run detection
    try:
        detection_result = run_detection(img, conf_threshold=CONFIDENCE_THRESHOLD)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")

    return JSONResponse(content=detection_result)

from fastapi.responses import HTMLResponse

@app.get("/", response_class=HTMLResponse, tags=["Home"])
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Drone Detection API</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 60px auto; padding: 20px; background: #f5f5f5; }
            .card { background: white; padding: 40px; border-radius: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
            h1 { color: #1a1a2e; }
            .badge { background: #00b4d8; color: white; padding: 4px 12px; border-radius: 20px; font-size: 13px; }
            .endpoint { background: #f0f4ff; padding: 12px 16px; border-radius: 8px; margin: 10px 0; font-family: monospace; }
            .btn { display: inline-block; margin-top: 20px; padding: 12px 24px; background: #0077b6; color: white; border-radius: 8px; text-decoration: none; font-weight: bold; }
        </style>
    </head>
    <body>
        <div class="card">
            <h1>Drone Count Detection API <span class="badge">v1.0.0</span></h1>
            <p>A FastAPI service that detects drones in sky images using YOLOv8.</p>
            <h3>Endpoints</h3>
            <div class="endpoint">POST &nbsp;<b>/detect</b> — Upload a sky image, get drone detections</div>
            <div class="endpoint">GET &nbsp;&nbsp;<b>/health</b> — Check if the API is running</div>
            <div class="endpoint">GET &nbsp;&nbsp;<b>/docs</b> &nbsp;— Interactive Swagger UI</div>
            <a class="btn" href="/docs">Open API Docs →</a>
        </div>
    </body>
    </html>
    """

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
