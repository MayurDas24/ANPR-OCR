
import os
import re
import uuid
import threading
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import numpy as np

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    BackgroundTasks,
)
from fastapi.responses import FileResponse

from src.detector.onnx_detector import ONNXPlateDetector
from src.ocr.awiros_dual_head import AwirosDualHeadOCR
from src.video.processor import process_video


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DETECTOR_PATH = (
    PROJECT_ROOT / "models" / "detector" / "plates-n960-v2.onnx"
)

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "api_jobs"

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_VIDEO_FILE_SIZE = 500 * 1024 * 1024

DETECTOR_IMAGE_SIZE = 960
DETECTOR_CONFIDENCE = float(os.getenv("ANPR_CONF", "0.25"))
OCR_DEVICE = os.getenv("ANPR_DEVICE", "gpu")

CROP_PADDING_RATIO = 0.03

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

detector = None
ocr = None

# Protect shared detector/OCR instances from concurrent inference.
inference_lock = threading.Lock()

# In-memory job registry. Jobs are lost if the API process restarts.
jobs = {}
jobs_lock = threading.Lock()


# ============================================================
# INDIAN REGISTRATION FORMAT VALIDATION
# ============================================================

STANDARD_PLATE_PATTERN = re.compile(
    r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$"
)

BH_PLATE_PATTERN = re.compile(
    r"^\d{2}BH\d{4}[A-Z]{1,2}$"
)


def normalize_registration(text):
    if not text:
        return ""

    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def validate_registration(text):
    normalized = normalize_registration(text)

    valid = bool(
        STANDARD_PLATE_PATTERN.fullmatch(normalized)
        or BH_PLATE_PATTERN.fullmatch(normalized)
    )

    return {
        "normalized": normalized,
        "valid_format": valid,
    }


# ============================================================
# IMAGE CROPPING
# ============================================================

def crop_plate(image, box):
    height, width = image.shape[:2]

    x1, y1, x2, y2 = map(float, box)

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = box_width * CROP_PADDING_RATIO
    pad_y = box_height * CROP_PADDING_RATIO

    x1 = max(0, int(np.floor(x1 - pad_x)))
    y1 = max(0, int(np.floor(y1 - pad_y)))
    x2 = min(width, int(np.ceil(x2 + pad_x)))
    y2 = min(height, int(np.ceil(y2 + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return None, None

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None, None

    return crop, (x1, y1, x2, y2)


# ============================================================
# JOB HELPERS
# ============================================================

def update_job(job_id, **updates):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(updates)


def get_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)

        if job is None:
            return None

        return dict(job)


def run_video_job(job_id, input_path, output_dir):
    """
    Runs in FastAPI's background task threadpool.

    Shared models are protected by inference_lock so image
    and video requests cannot use the OCR model simultaneously.
    """

    update_job(
        job_id,
        status="processing",
        message="Video processing started.",
    )

    try:
        if detector is None or ocr is None:
            raise RuntimeError("ANPR models are not initialized.")

        with inference_lock:
            result = process_video(
                input_path=Path(input_path),
                output_dir=Path(output_dir),
                detector=detector,
                ocr=ocr,
            )

        update_job(
            job_id,
            status="completed",
            message="Video processing completed successfully.",
            result=result,
        )

    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            message="Video processing failed.",
            error=str(exc),
        )

        print(f"Video job {job_id} failed: {exc}")


def job_response(job):
    result = job.get("result")

    response = {
        "job_id": job["job_id"],
        "status": job["status"],
        "message": job.get("message"),
        "created_at": job.get("created_at"),
    }

    if job.get("error"):
        response["error"] = job["error"]

    if result:
        response["statistics"] = {
            "processed_frames": result.get("processed_frames"),
            "total_detections": result.get("total_detections"),
            "unique_plate_tracks": result.get("unique_plate_tracks"),
            "ocr_failures": result.get("ocr_failures"),
        }

        response["downloads"] = {
            "annotated_video": f"/jobs/{job['job_id']}/video",
            "events_csv": f"/jobs/{job['job_id']}/csv",
            "summary_json": f"/jobs/{job['job_id']}/summary",
            "trajectories_csv": f"/jobs/{job['job_id']}/trajectories",
        }

    return response


def get_job_file(job_id, file_key):
    job = get_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    if job["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Job is not completed. Current status: {job['status']}",
        )

    result = job.get("result") or {}
    path_value = result.get(file_key)

    if not path_value:
        raise HTTPException(
            status_code=404,
            detail="Requested output is not available.",
        )

    path = Path(path_value).resolve()

    # Only serve files located inside the job output directory.
    job_directory = (OUTPUT_ROOT / job_id).resolve()

    if job_directory not in path.parents:
        raise HTTPException(
            status_code=403,
            detail="Invalid output path.",
        )

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Output file not found.",
        )

    return path


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector, ocr

    if not DETECTOR_PATH.exists():
        raise RuntimeError(
            f"Detector model not found: {DETECTOR_PATH}"
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("\nInitializing IndoAI ANPR pipeline...")

    detector = ONNXPlateDetector(
        str(DETECTOR_PATH),
        image_size=DETECTOR_IMAGE_SIZE,
        confidence=DETECTOR_CONFIDENCE,
    )

    print("ONNX plate detector initialized.")

    ocr = AwirosDualHeadOCR(
        device=OCR_DEVICE,
        selection="none",
    )

    print("Original Awiros OCR initialized.")
    print("\nIndoAI ANPR pipeline is ready.\n")

    yield

    detector = None
    ocr = None

    print("ANPR pipeline shut down.")


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="IndoAI ANPR API",
    description=(
        "Indian number plate detection, recognition, "
        "vehicle tracking and CCTV video processing."
    ),
    version="2.2.0",
    lifespan=lifespan,
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "project": "IndoAI ANPR",
        "version": "2.2.0",
        "status": "running",
        "docs": "/docs",
        "endpoints": {
            "image_prediction": "/predict",
            "video_processing": "/predict/video",
            "health": "/health",
        },
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    ready = detector is not None and ocr is not None

    return {
        "status": "healthy" if ready else "not_ready",
        "detector": {
            "model": DETECTOR_PATH.name,
            "ready": detector is not None,
            "runtime": "ONNX Runtime",
            "image_size": DETECTOR_IMAGE_SIZE,
        },
        "ocr": {
            "model": "Awiros original safetensors",
            "ready": ocr is not None,
            "device": OCR_DEVICE,
            "heads": ["CTC", "NRTR"],
            "checkpoint": "original pretrained weights",
        },
        "video_processing": {
            "enabled": True,
            "supported_formats": sorted(ALLOWED_VIDEO_EXTENSIONS),
            "maximum_upload_mb": MAX_VIDEO_FILE_SIZE // (1024 * 1024),
        },
    }


# ============================================================
# IMAGE PREDICTION — EXISTING ENDPOINT
# ============================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if detector is None or ocr is None:
        raise HTTPException(
            status_code=503,
            detail="ANPR models are not initialized.",
        )

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail="Please upload an image file.",
        )

    contents = await file.read()

    try:
        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Empty file.",
            )

        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 10 MB upload limit.",
            )

        encoded = np.frombuffer(contents, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unsupported image.",
            )

        height, width = frame.shape[:2]

        with inference_lock:
            detections = detector.detect(frame)

            if not detections:
                return {
                    "status": "success",
                    "message": "No number plates detected.",
                    "image": {
                        "filename": file.filename,
                        "width": width,
                        "height": height,
                    },
                    "number_of_plates": 0,
                    "plates": [],
                    "model": {
                        "detector": DETECTOR_PATH.name,
                        "ocr": "Awiros original",
                    },
                }

            crops = []
            crop_metadata = []

            for detection in detections:
                crop, coordinates = crop_plate(
                    frame,
                    detection["box"],
                )

                if crop is None:
                    continue

                crops.append(crop)
                crop_metadata.append({
                    "box": coordinates,
                    "detection_confidence": float(
                        detection["confidence"]
                    ),
                })

            if not crops:
                return {
                    "status": "success",
                    "message": "Detected regions could not be cropped.",
                    "image": {
                        "filename": file.filename,
                        "width": width,
                        "height": height,
                    },
                    "number_of_plates": 0,
                    "plates": [],
                }

            plates = []

            for crop, metadata in zip(crops, crop_metadata):
                prediction = ocr.predict(crop)

                ctc_text = str(
                    prediction["ctc"]["text"]
                ).strip().upper()

                nrtr_text = str(
                    prediction["nrtr"]["text"]
                ).strip().upper()

                ctc_validation = validate_registration(ctc_text)
                nrtr_validation = validate_registration(nrtr_text)

                plates.append({
                    "bounding_box": {
                        "x1": metadata["box"][0],
                        "y1": metadata["box"][1],
                        "x2": metadata["box"][2],
                        "y2": metadata["box"][3],
                    },
                    "detection_confidence": round(
                        metadata["detection_confidence"], 4
                    ),
                    "ocr": {
                        "ctc": {
                            "text": ctc_text,
                            "confidence": float(
                                prediction["ctc"]["confidence"]
                            ),
                            "normalized": ctc_validation["normalized"],
                            "valid_format": ctc_validation["valid_format"],
                        },
                        "nrtr": {
                            "text": nrtr_text,
                            "confidence": float(
                                prediction["nrtr"]["confidence"]
                            ),
                            "normalized": nrtr_validation["normalized"],
                            "valid_format": nrtr_validation["valid_format"],
                        },
                    },
                    "heads_agree": (
                        ctc_validation["normalized"]
                        == nrtr_validation["normalized"]
                    ),
                })

        return {
            "status": "success",
            "image": {
                "filename": file.filename,
                "width": width,
                "height": height,
            },
            "number_of_plates": len(plates),
            "plates": plates,
            "model": {
                "detector": DETECTOR_PATH.name,
                "detector_runtime": "ONNX Runtime",
                "detector_image_size": DETECTOR_IMAGE_SIZE,
                "detector_confidence_threshold": DETECTOR_CONFIDENCE,
                "ocr": "Awiros Dual-Head Original",
                "ocr_checkpoint": "original pretrained weights",
                "ocr_device": OCR_DEVICE,
            },
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()


# ============================================================
# VIDEO UPLOAD AND PROCESSING
# ============================================================

@app.post("/predict/video", status_code=202)
async def predict_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    if detector is None or ocr is None:
        raise HTTPException(
            status_code=503,
            detail="ANPR models are not initialized.",
        )

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported video format. Supported formats: "
                + ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            ),
        )

    job_id = str(uuid.uuid4())
    job_directory = OUTPUT_ROOT / job_id
    output_directory = job_directory / "results"
    original_filename = Path(file.filename or f"input{suffix}").name
    safe_filename = "".join(
        char for char in original_filename
        if char not in '<>:"/\\|?*'
    )

    if not safe_filename or safe_filename in {".", ".."}:
        safe_filename = f"input{suffix}"

    input_path = job_directory / safe_filename

    job_directory.mkdir(parents=True, exist_ok=False)
    output_directory.mkdir(parents=True, exist_ok=True)

    total_size = 0

    try:
        with input_path.open("wb") as destination:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_VIDEO_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 500 MB upload limit.",
                    )

                destination.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Empty video file.",
            )

        # Basic container validation before scheduling processing.
        capture = cv2.VideoCapture(str(input_path))
        valid_video = capture.isOpened()
        frame_count = (
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if valid_video else 0
        )
        capture.release()

        if not valid_video or frame_count <= 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unreadable video file.",
            )

        from datetime import datetime, timezone

        with jobs_lock:
            jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "message": "Video uploaded and queued for processing.",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "input_filename": Path(file.filename).name,
                "input_size_bytes": total_size,
                "input_frames": frame_count,
                "result": None,
                "error": None,
            }

        background_tasks.add_task(
            run_video_job,
            job_id,
            str(input_path),
            str(output_directory),
        )

        return {
            "status": "accepted",
            "message": "Video uploaded successfully. Processing has been queued.",
            "job_id": job_id,
            "job_status_url": f"/jobs/{job_id}",
            "input": {
                "filename": Path(file.filename).name,
                "size_bytes": total_size,
                "frames": frame_count,
            },
        }

    except HTTPException:
        if input_path.exists():
            input_path.unlink()
        raise

    except Exception as exc:
        if input_path.exists():
            input_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=f"Video upload failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()


# ============================================================
# JOB STATUS
# ============================================================

@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    job = get_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Job not found.",
        )

    return job_response(job)


# ============================================================
# DOWNLOAD ANNOTATED VIDEO
# ============================================================

@app.get("/jobs/{job_id}/video")
def download_video(job_id: str):
    path = get_job_file(job_id, "video")

    return FileResponse(
        path,
        media_type="video/mp4",
        filename=path.name,
    )


# ============================================================
# DOWNLOAD EVENTS CSV
# ============================================================

@app.get("/jobs/{job_id}/csv")
def download_events_csv(job_id: str):
    path = get_job_file(job_id, "csv")

    return FileResponse(
        path,
        media_type="text/csv",
        filename=path.name,
    )


# ============================================================
# DOWNLOAD SUMMARY JSON
# ============================================================

@app.get("/jobs/{job_id}/summary")
def download_summary_json(job_id: str):
    path = get_job_file(job_id, "json")

    return FileResponse(
        path,
        media_type="application/json",
        filename=path.name,
    )


# ============================================================
# DOWNLOAD TRACK TRAJECTORIES CSV
# ============================================================

@app.get("/jobs/{job_id}/trajectories")
def download_trajectories_csv(job_id: str):
    path = get_job_file(job_id, "trajectories")

    return FileResponse(
        path,
        media_type="text/csv",
        filename=path.name,
    )
