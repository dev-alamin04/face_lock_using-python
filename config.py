"""
Centralized configuration, loaded from environment variables (.env file).
"""
import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    # Security
    API_KEY: str = os.getenv("API_KEY", "change-me-in-env")

    # Model config
    MODEL_NAME: str = os.getenv("MODEL_NAME", "Facenet")  # Facenet, ArcFace, VGG-Face, etc.
    DETECTOR_BACKEND: str = os.getenv("DETECTOR_BACKEND", "opencv")  # opencv, mtcnn, retinaface

    # Matching threshold — LOWER distance = more similar.
    # Facenet + euclidean_l2 typical threshold ~ 10 (raw embedding, not normalized).
    # You MUST tune this against your own test images before going to production.
    MATCH_THRESHOLD: float = float(os.getenv("MATCH_THRESHOLD", "10.0"))

    # File handling
    TEMP_DIR: str = os.getenv("TEMP_DIR", "/tmp/face-service")
    MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "5"))

    # Logging
    LOG_FILE: str = os.getenv("LOG_FILE", "/var/log/face-service/app.log")


settings = Settings()
