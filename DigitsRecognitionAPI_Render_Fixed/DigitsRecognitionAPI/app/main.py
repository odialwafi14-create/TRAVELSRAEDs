from __future__ import annotations
import logging
import threading
import time
import hashlib
import hmac
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.image_utils import decode_image, InvalidImage
from app.inference import TorchInferenceEngine, OnnxInferenceEngine, ModelLoadError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("digits_api")


class RecognitionResponse(BaseModel):
    request_id: str
    client_request_id: Optional[str] = None
    status: str
    text: Optional[str] = None
    length: int = 0
    confidence: Optional[float] = Field(default=None, description="Mean token probability; heuristic, not calibrated")
    processing_time_ms: float
    message: Optional[str] = None


class RateLimiter:
    """Simple per-process limiter. Use a shared gateway/Redis limiter for multi-replica deployments."""
    def __init__(self, limit: int, window_seconds: int = 60):
        self.limit, self.window = limit, window_seconds
        self.events = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            queue = self.events[key]
            while queue and now - queue[0] >= self.window:
                queue.popleft()
            if len(queue) >= self.limit:
                return False
            queue.append(now)
            return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = None
    app.state.inference_slots = threading.BoundedSemaphore(settings.max_concurrent_inference)
    app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
    if settings.inference_backend == "onnx":
        if settings.onnx_path.is_file():
            try:
                app.state.engine = OnnxInferenceEngine(settings.onnx_path)
                logger.info("ONNX model loaded successfully from %s", settings.onnx_path)
            except ModelLoadError:
                logger.exception("ONNX model could not be loaded")
        else:
            logger.warning("INFERENCE_BACKEND=onnx but ONNX model is missing")
    elif settings.model_path.is_file():
        try:
            app.state.engine = TorchInferenceEngine(settings.model_path)
            logger.info("PyTorch model loaded successfully from %s", settings.model_path)
        except ModelLoadError:
            logger.exception("PyTorch model file exists but could not be loaded")
    else:
        logger.warning("No trained model found. Recognition endpoint will return 503 until training is completed.")
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", description="API for six-digit synthetic image recognition", lifespan=lifespan)


@app.middleware("http")
async def simple_rate_limit(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > settings.max_upload_bytes + 100_000:
            return JSONResponse(status_code=413, content={"detail": "request_too_large"})
        client_ip = request.client.host if request.client else "unknown"
        presented = request.headers.get("x-api-key", "")
        valid_key = any(hmac.compare_digest(presented, candidate) for candidate in settings.api_keys) if settings.api_keys else False
        principal = hashlib.sha256(presented.encode()).hexdigest() if valid_key else client_ip
        limiter = getattr(request.app.state, "limiter", None)
        if limiter and not limiter.allow(principal):
            return JSONResponse(status_code=429, content={"detail": "rate_limit_exceeded"}, headers={"Retry-After": "60"})
    return await call_next(request)


def verify_api_key(provided: Optional[str]):
    if settings.api_keys:
        if not provided or not any(hmac.compare_digest(provided, candidate) for candidate in settings.api_keys):
            raise HTTPException(status_code=401, detail="invalid_api_key")


@app.get("/")
async def root():
    return {"service": settings.app_name, "version": app.version, "docs": "/docs", "health": "/health"}


@app.get("/live")
async def live():
    return {"status": "alive"}


@app.get("/health")
async def health(request: Request):
    ready = request.app.state.engine is not None
    return JSONResponse(status_code=200 if ready else 503,
                        content={"status": "ready" if ready else "model_not_ready", "model_loaded": ready})


@app.post("/api/v1/recognize", response_model=RecognitionResponse)
async def recognize(
    request: Request,
    file: UploadFile = File(..., description="Authorized synthetic digit image (PNG, JPEG or WEBP)"),
    x_api_key: Optional[str] = Header(default=None),
    x_client_request_id: Optional[str] = Header(default=None),
):
    started = time.perf_counter()
    verify_api_key(x_api_key)
    request_id = str(uuid.uuid4())
    client_request_id = x_client_request_id[:128] if x_client_request_id else None

    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > settings.max_upload_bytes + 100_000:
        raise HTTPException(status_code=413, detail="request_too_large")
    if file.content_type and file.content_type.lower() not in {"image/png", "image/jpeg", "image/webp", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="unsupported_media_type")
    data = await file.read(settings.max_upload_bytes + 1)
    await file.close()
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="file_too_large")
    try:
        image = decode_image(data, settings.max_image_width, settings.max_image_height)
    except InvalidImage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    engine = request.app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="model_not_ready_train_model_first")

    slots = request.app.state.inference_slots
    acquired = await run_in_threadpool(slots.acquire, True, settings.inference_wait_seconds)
    if not acquired:
        raise HTTPException(status_code=503, detail="inference_capacity_busy")
    try:
        text, score = await run_in_threadpool(engine.predict, image)
    except Exception as exc:
        logger.exception("Inference failed; request_id=%s", request_id)
        raise HTTPException(status_code=500, detail="inference_failed") from exc
    finally:
        slots.release()

    if len(text) != 6 or not text.isascii() or not text.isdigit() or score < settings.min_sequence_score:
        status, text_value, message = "uncertain", None, "The model could not produce a six-digit result above the configured score threshold."
    else:
        status, text_value, message = "success", text, None
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    return RecognitionResponse(request_id=request_id, client_request_id=client_request_id,
                               status=status, text=text_value, length=len(text_value) if text_value else 0,
                               confidence=round(score, 4), processing_time_ms=elapsed, message=message)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled application error")
    return JSONResponse(status_code=500, content={"detail": "internal_server_error"})
