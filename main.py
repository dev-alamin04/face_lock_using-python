"""
Face Recognition Microservice
--------------------------------
FastAPI service that exposes two endpoints:
  POST /encode  -> takes a face image, returns a face embedding (encoding)
  POST /verify  -> takes a face image + a stored embedding, returns match result

Designed to be called from a Laravel backend via HTTP.
"""

import logging
import os
import shutil
import time
import uuid
from typing import List

import numpy as np
from deepface import DeepFace
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import settings

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(settings.LOG_FILE),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("face-recognition-service")

app = FastAPI(
    title="Face Recognition Service",
    description="Internal microservice for face encoding and verification",
    version="1.0.0",
)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}
MAX_FILE_SIZE_BYTES = settings.MAX_UPLOAD_MB * 1024 * 1024


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------
class EncodeResponse(BaseModel):
    success: bool
    encoding: List[float]
    model: str
    processing_time_ms: float


class VerifyResponse(BaseModel):
    success: bool
    match: bool
    distance: float
    threshold: float
    processing_time_ms: float


# ---------------------------------------------------------------------------
# Auth check
# ---------------------------------------------------------------------------
def require_api_key(x_api_key: str = None) -> None:
    if x_api_key is None or x_api_key != settings.API_KEY:
        logger.warning("Unauthorized request rejected (bad or missing API key)")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_upload_to_temp(file: UploadFile) -> str:
    """Validate and save an uploaded file to a temp path. Returns the path."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {file.content_type}. Only JPEG/PNG allowed.",
        )

    os.makedirs(settings.TEMP_DIR, exist_ok=True)
    ext = ".jpg" if file.content_type in ("image/jpeg", "image/jpg") else ".png"
    temp_path = os.path.join(settings.TEMP_DIR, f"{uuid.uuid4()}{ext}")

    size = 0
    with open(temp_path, "wb") as buffer:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_FILE_SIZE_BYTES:
                buffer.close()
                os.remove(temp_path)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File too large. Max {settings.MAX_UPLOAD_MB}MB allowed.",
                )
            buffer.write(chunk)

    return temp_path


def cleanup_file(path: str) -> None:
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError as e:
        logger.error(f"Failed to remove temp file {path}: {e}")


def get_face_embedding(image_path: str) -> List[float]:
    """Run DeepFace to extract a single face embedding. Raises HTTPException on failure."""
    try:
        results = DeepFace.represent(
            img_path=image_path,
            model_name=settings.MODEL_NAME,
            detector_backend=settings.DETECTOR_BACKEND,
            enforce_detection=True,
        )
    except ValueError as e:
        # DeepFace raises ValueError when no face (or bad face) is detected
        logger.warning(f"No face detected: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No face detected in the image. Please retake the photo.",
        )
    except Exception as e:
        logger.error(f"Unexpected error during face encoding: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Face processing failed. Please try again.",
        )

    if len(results) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No face detected in the image.",
        )

    if len(results) > 1:
        logger.warning("Multiple faces detected in a single image")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Multiple faces detected. Please submit an image with only one face.",
        )

    return results[0]["embedding"]


def euclidean_distance(a: List[float], b: List[float]) -> float:
    vec_a = np.array(a, dtype=np.float64)
    vec_b = np.array(b, dtype=np.float64)
    if vec_a.shape != vec_b.shape:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Stored encoding is incompatible (dimension mismatch). Re-register the face.",
        )
    return float(np.linalg.norm(vec_a - vec_b))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "ok", "model": settings.MODEL_NAME}


@app.post("/encode", response_model=EncodeResponse)
async def encode_face(
    file: UploadFile = File(...),
    x_api_key: str = Form(None),
):
    require_api_key(x_api_key)
    start = time.time()

    temp_path = save_upload_to_temp(file)
    try:
        embedding = get_face_embedding(temp_path)
    finally:
        cleanup_file(temp_path)

    elapsed_ms = round((time.time() - start) * 1000, 2)
    logger.info(f"Encoded face successfully in {elapsed_ms}ms")

    return EncodeResponse(
        success=True,
        encoding=embedding,
        model=settings.MODEL_NAME,
        processing_time_ms=elapsed_ms,
    )


@app.post("/verify", response_model=VerifyResponse)
async def verify_face(
    file: UploadFile = File(...),
    stored_encoding: str = Form(...),
    x_api_key: str = Form(None),
):
    require_api_key(x_api_key)
    start = time.time()

    # Parse stored encoding (expects a JSON array string, e.g. "[0.12, -0.5, ...]")
    import json

    try:
        parsed_encoding = json.loads(stored_encoding)
        if not isinstance(parsed_encoding, list):
            raise ValueError("not a list")
    except (ValueError, TypeError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="stored_encoding must be a valid JSON array of numbers.",
        )

    temp_path = save_upload_to_temp(file)
    try:
        new_embedding = get_face_embedding(temp_path)
    finally:
        cleanup_file(temp_path)

    distance = euclidean_distance(new_embedding, parsed_encoding)
    is_match = distance < settings.MATCH_THRESHOLD

    elapsed_ms = round((time.time() - start) * 1000, 2)
    logger.info(
        f"Verify result: match={is_match}, distance={distance:.4f}, "
        f"threshold={settings.MATCH_THRESHOLD}, took {elapsed_ms}ms"
    )

    return VerifyResponse(
        success=True,
        match=is_match,
        distance=round(distance, 4),
        threshold=settings.MATCH_THRESHOLD,
        processing_time_ms=elapsed_ms,
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    logger.error(f"Unhandled exception on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"success": False, "detail": "Internal server error"},
    )
