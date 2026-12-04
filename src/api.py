from fastapi import FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from .config import settings
from .inference import InferenceEngine
from .schemas import HealthCheckResponse, InspectionResponse

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/bmp", "image/webp", "application/octet-stream"}

app = FastAPI(
    title="Manufacturing Vision Pro API",
    description="Visual inspection microservice: detects scratches, stains and pits on metal surfaces.",
    version=settings.VERSION,
    debug=settings.DEBUG_MODE,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

engine = InferenceEngine()


async def _read_image(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload a JPEG, PNG, BMP or WebP image.")
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, f"Image is larger than {settings.MAX_UPLOAD_MB} MB.")
    return content


def _predict(content: bytes, filename: str) -> dict:
    try:
        return engine.predict(content, filename)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model not loaded. Train it first.") from exc
    except Exception as exc:
        logger.exception(f"Inference failed for {filename}")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal processing error.") from exc


@app.get("/", tags=["System"])
def root():
    return {"service": "Manufacturing Vision Pro", "version": settings.VERSION, "docs": "/docs"}


@app.get("/health", response_model=HealthCheckResponse, tags=["System"])
def health_check():
    ready = engine.model is not None
    return {
        "status": "operational" if ready else "degraded",
        "device": settings.DEVICE,
        "model_loaded": ready,
        "classes": list(engine.model.names.values()) if ready else [],
    }


@app.post("/inspect", response_model=InspectionResponse, tags=["Inference"])
async def inspect_part(file: UploadFile = File(...)):
    """Returns PASS / REJECT and every detected defect with its box and confidence."""
    content = await _read_image(file)
    return _predict(content, file.filename or "upload")


@app.post("/inspect/annotated", tags=["Inference"], responses={200: {"content": {"image/png": {}}}})
async def inspect_annotated(file: UploadFile = File(...)):
    """Same as /inspect, but returns the image with boxes drawn. The decision is in the X-Inspection-* headers."""
    content = await _read_image(file)
    result = _predict(content, file.filename or "upload")
    png = engine.annotate(content, result["detections"])
    return Response(
        png,
        media_type="image/png",
        headers={
            "X-Inspection-Status": result["status"],
            "X-Inspection-Count": str(result["count"]),
            "X-Inspection-Time-ms": str(result["inference_time_ms"]),
        },
    )
