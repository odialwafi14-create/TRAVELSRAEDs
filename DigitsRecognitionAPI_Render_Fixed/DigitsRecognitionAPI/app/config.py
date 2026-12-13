from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Digits Recognition API")
    environment: str = os.getenv("APP_ENV", "development").lower()
    api_keys: tuple[str, ...] = tuple(x.strip() for x in os.getenv("API_KEYS", os.getenv("API_KEY", "")).split(",") if x.strip())
    inference_backend: str = os.getenv("INFERENCE_BACKEND", "torch").lower()
    model_path: Path = Path(os.getenv("MODEL_PATH", "models/best_model.pt"))
    onnx_path: Path = Path(os.getenv("ONNX_PATH", "models/model.onnx"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", "2097152"))
    max_image_width: int = int(os.getenv("MAX_IMAGE_WIDTH", "2000"))
    max_image_height: int = int(os.getenv("MAX_IMAGE_HEIGHT", "2000"))
    max_concurrent_inference: int = int(os.getenv("MAX_CONCURRENT_INFERENCE", "2"))
    inference_wait_seconds: float = float(os.getenv("INFERENCE_WAIT_SECONDS", "3"))
    min_sequence_score: float = float(os.getenv("MIN_SEQUENCE_SCORE", "0.60"))
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

    def validate(self) -> None:
        if self.max_upload_bytes <= 0:
            raise ValueError("MAX_UPLOAD_BYTES must be positive")
        if self.max_concurrent_inference <= 0 or self.rate_limit_per_minute <= 0:
            raise ValueError("Concurrency and rate-limit settings must be positive")
        if not 0.0 <= self.min_sequence_score <= 1.0:
            raise ValueError("MIN_SEQUENCE_SCORE must be between 0 and 1")
        if self.inference_backend not in {"torch", "onnx"}:
            raise ValueError("INFERENCE_BACKEND must be torch or onnx")
        if self.environment == "production" and (not self.api_keys or any(len(key) < 24 or "REPLACE_WITH" in key for key in self.api_keys)):
            raise ValueError("In production, configure API_KEY or API_KEYS with secrets of at least 24 characters")


settings = Settings()
settings.validate()
