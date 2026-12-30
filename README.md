# IndoAI — Indian Vehicle Automatic Number Plate Recognition (ANPR)

**Computer Vision | Number Plate Detection | OCR | Video Analytics**

## 1. Project Overview

This project implements an Indian vehicle Automatic Number Plate Recognition (ANPR) inference pipeline.

The system detects vehicle registration plates in images and videos, extracts plate regions, performs OCR, and produces structured recognition results.

The current API implementation uses:

- YOLO-based number plate detector exported to ONNX.
- Awiros dual-head OCR model using CTC and NRTR recognition heads.
- PaddlePaddle for OCR inference.
- ONNX Runtime for detector inference.
- OpenCV for image and video processing.
- FastAPI for image and asynchronous video inference.

**Important:** The active implementation uses the Awiros OCR model. The older CCT OCR model is not the OCR model loaded by the current API.

## 2. System Architecture

### Image inference

```text
Input Image
    |
    v
YOLO ONNX Plate Detector
    |
    v
Plate Bounding Boxes
    |
    v
Plate Crop Extraction
    |
    v
Image Preprocessing
    |
    v
Awiros Dual-Head OCR
    |                 |
    v                 v
   CTC              NRTR
    |                 |
    +--------+--------+
             |
             v
     Recognition / Voting
             |
             v
    Normalized Plate Text
             |
             v
      JSON API Response
```

### Video inference

```text
Video Upload
     |
     v
FastAPI Upload Endpoint
     |
     v
Background Processing Job
     |
     v
Frame Sampling
     |
     v
Plate Detection
     |
     v
Tracking and OCR Scheduling
     |
     v
Multi-frame Recognition
     |
     v
Duplicate Track Merging
     |
     v
Annotated Video + CSV + JSON
```

## 3. Models

### 3.1 Plate detector

Active model:

`models/detector/plates-n960-v2.onnx`

Associated model file:

`models/detector/plates-n960-v2.pt`

Configuration:

- Task: Number plate object detection
- Classes: 1 (`plate`)
- Input image size: 960
- API confidence threshold: 0.25 by default
- ONNX Runtime execution providers: TensorRT, CUDA and CPU were available in the tested environment.

The API supports changing the confidence threshold through the `ANPR_CONF` environment variable.

Example:

```powershell
$env:ANPR_CONF = "0.25"
```

Provider availability does not necessarily mean that every inference operation executes on the GPU. Check the runtime logs and execution-provider configuration when validating deployment hardware.

### 3.2 OCR model

Active OCR model directory:

`models/ocr/awiros-anpr-ocr/`

Important files:

- `model.safetensors` — model weights
- `en_dict.txt` — character dictionary
- `LICENSE` — supplied model licence
- `TechnicalReport.pdf` — supplied technical documentation

Implementation:

`src/ocr/awiros_dual_head.py`

The implementation uses two recognition heads:

- CTC
- NRTR

The model is initialized using PaddlePaddle. Recognition results are combined through the implemented multi-observation voting and recognition logic.

The API defaults to GPU OCR through:

```powershell
$env:ANPR_DEVICE = "gpu"
```

For a CPU configuration:

```powershell
$env:ANPR_DEVICE = "cpu"
```

The model directory and its required supporting files must be preserved.

## 4. Runtime Environment

The successfully tested Windows environment used:

| Component | Version |
|---|---|
| Python | 3.11.9 |
| PaddlePaddle GPU | 3.3.0 |
| ONNX Runtime GPU | 1.26.0 |
| FastAPI | 0.168.3 |
| Uvicorn | 0.58.0 |
| OpenCV | 5.1.0 |
| NumPy | 2.4.1 |
| Safetensors | 0.7.0 |
| Pydantic | 2.14.4 |
| Python Multipart | 0.0.37 |

PaddlePaddle reported CUDA support enabled and selected device `gpu:0`.

The ONNX Runtime environment reported these available providers:

- TensorRTExecutionProvider
- CUDAExecutionProvider
- CPUExecutionProvider

## 5. Installation and Setup

### Prerequisites

- Windows environment
- Python 3.11.9
- Compatible NVIDIA GPU and CUDA runtime for GPU OCR
- Required model files
- Compatible PaddlePaddle GPU installation

### Create and activate the virtual environment

```powershell
python -m venv .venv-awiros

.\.venv-awiros\Scripts\Activate.ps1
```

### Install runtime dependencies

```powershell
python -m pip install -r requirements.txt
```

### Install PaddlePaddle GPU separately

PaddlePaddle GPU is intentionally not included in the generic requirements file.

Install the compatible PaddlePaddle GPU 3.3.0 package using the official PaddlePaddle installation instructions for the target CUDA environment:

https://www.paddlepaddle.org.cn/

The exact installation command must be selected according to the target machine's CUDA and driver compatibility.

### Verify core imports

```powershell
python -c "import paddle, onnxruntime, cv2, numpy, fastapi, safetensors; print('Paddle:', paddle.__version__); print('Paddle CUDA:', paddle.is_compiled_with_cuda()); print('ONNX Runtime:', onnxruntime.__version__); print('Providers:', onnxruntime.get_available_providers()); print('OpenCV:', cv2.__version__)"
```

## 6. Starting the API

From the project root:

```powershell
.\.venv-awiros\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The API documentation is available at:

`http://127.0.0.1:8000/docs`

For network-accessible deployment, configure the host, firewall and authentication appropriately. The local command above binds only to localhost.

## 7. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Model and service health |
| POST | `/predict` | Image inference |
| POST | `/predict/video` | Upload video for asynchronous processing |
| GET | `/jobs/{job_id}` | Check video job status |
| GET | `/jobs/{job_id}/video` | Download annotated video |
| GET | `/jobs/{job_id}/csv` | Download events CSV |
| GET | `/jobs/{job_id}/summary` | Download summary JSON |
| GET | `/jobs/{job_id}/trajectories` | Download trajectories CSV |

### Image inference

Endpoint:

`POST /predict`

Upload an image using the multipart form field:

`file`

The endpoint performs image-based detection and recognition and returns a JSON response.

### Video inference

Endpoint:

`POST /predict/video`

Upload a video using the multipart form field:

`file`

A successful submission returns HTTP `202 Accepted` and a job identifier.

The processing job runs asynchronously.

### Check job status

```text
GET /jobs/{job_id}
```

The client should poll this endpoint until the job reports completion or failure.

### Download results

After successful processing, retrieve:

```text
GET /jobs/{job_id}/video
GET /jobs/{job_id}/csv
GET /jobs/{job_id}/summary
GET /jobs/{job_id}/trajectories
```

Supported video formats in the API include MP4, AVI, MKV and MOV.

Maximum video upload size: 500 MB.

**Operational note:** The current job registry is in memory. Job status lookup is not persistent across API process restarts. Downloaded output files remain on disk unless separately cleaned up.

## 8. Video Output Structure

Video processing results are stored under:

```text
outputs/
└── api_jobs/
    └── <job_id>/
        └── results/
            ├── <video_name>_annotated.mp4
            ├── <video_name>_events.csv
            ├── <video_name>_summary.json
            └── <video_name>_trajectories.csv
```

### Output descriptions

| File | Description |
|---|---|
| Annotated MP4 | Video with detection and tracking annotations |
| Events CSV | Structured recognition and event records |
| Summary JSON | Processing summary and recognition results |
| Trajectories CSV | Track-level trajectory information |

The exact fields are defined by the current video processor implementation.

## 9. Integration Testing

The following end-to-end API workflow was successfully tested locally:

1. Started the FastAPI service.
2. Verified API documentation and health endpoints.
3. Uploaded `multi_vehicle.mp4` through `/predict/video`.
4. Received HTTP `202 Accepted` and a job ID.
5. Monitored the job through the status endpoint.
6. Confirmed successful completion.
7. Verified the annotated video and all three structured output files.
8. Confirmed that the result download endpoints were available.

### Recorded integration test

| Metric | Result |
|---|---:|
| Input resolution | 1280 × 720 |
| Original video frames | 930 |
| Processed frames | 310 |
| Frame sampling stride | 3 |
| Plate detections | 273 |
| OCR calls | 58 |
| OCR calls skipped | 215 |
| OCR runtime failures | 0 |
| Final tracks | 4 |
| Processing time | 176.29 seconds |

These are results from a particular integration test video, not general performance guarantees.

Zero OCR runtime failures means the OCR calls completed without reported runtime exceptions. It does not establish recognition accuracy.

### Example recognition results

The integration test produced these plate recognition outputs:

| Plate text | OCR vote score | Review required |
|---|---:|---|
| KA02MN1826 | 0.7106 | No |
| KA02MN1829 | 0.5327 | Yes |
| KA02MH7256 | 1.0000 | No |
| KA02MM9091 | 0.7558 | No |

The vote score is not a calibrated probability of correctness. Recognition agreement between OCR heads is not equivalent to ground-truth accuracy.

## 10. Detector Evaluation

An earlier V1/V2 detector comparison was conducted on an 82-image validation set.

| Metric | V1 | V2 |
|---|---:|---:|
| Precision | 77.14% | 87.78% |
| Recall | 94.19% | 91.86% |
| F1 | 84.82% | 89.77% |
| False positives | 24 | 11 |
| False negatives | 5 | 7 |

Evaluation settings:

- Image size: 960
- Detection confidence: 0.25
- NMS IoU: 0.70
- Ground-truth matching IoU: 0.50

A separate confidence threshold sweep identified 0.40 as the best tested V2 threshold for F1 on that validation set.

The current API default remains 0.25. The validation threshold and API default are therefore not the same.

These results are validation-set measurements, not independent production performance results.

## 11. Known Limitations

1. General OCR exact-match and character-level accuracy have not been established on a sufficiently large, independently verified Indian plate benchmark.
2. Recognition quality depends on plate image resolution, blur, lighting, angle and occlusion.
3. Multi-line and unusual registration layouts may require additional handling.
4. OCR voting scores should not be interpreted as probabilities.
5. Format validation does not guarantee that the recognized registration number is correct.
6. The in-memory job registry does not persist job status through API restarts.
7. Real-world camera testing across diverse environments is still required.
8. Deployment on Jetson and TensorRT hardware requires separate validation.
9. Dataset provenance and commercial-use permissions must be reviewed before commercial deployment.

## 12. Model and Dataset Licensing

The V2 detector training dataset included the original Indian plate dataset and an additional NPDS dataset.

The additional dataset was declared CC BY 4.0 by its publisher. Underlying image provenance and commercial-use permissions should be reviewed before commercial deployment.

Preserve all required attribution and licence records.

The supplied Awiros OCR model includes its own licence file under:

`models/ocr/awiros-anpr-ocr/LICENSE`

Review the applicable model and dataset licences before redistribution or commercial use.

## 13. Deployment Notes

The local Windows GPU runtime and asynchronous video API integration have been tested.

The Dockerfile currently requires updating and validation against the active ONNX detector and Awiros OCR implementation. It should not be treated as a verified deployment configuration.

Before production deployment, validate:

- Target hardware and CUDA compatibility.
- Model and dataset redistribution permissions.
- Authentication and upload security.
- Persistent job tracking and storage management.
- OCR accuracy against independently labelled real-world data.
- Performance under expected concurrent workloads.
- Monitoring, logging and failure recovery.

## 14. Repository Structure

```text
ANPR-Improvement/
├── models/
│   ├── detector/
│   │   └── plates-n960-v2.onnx
│   └── ocr/
│       └── awiros-anpr-ocr/
│           ├── model.safetensors
│           └── en_dict.txt
├── src/
│   ├── api/
│   │   └── main.py
│   ├── detector/
│   ├── ocr/
│   │   └── awiros_dual_head.py
│   └── video/
│       └── processor.py
├── datasets/
├── scripts/
├── tests/
├── outputs/
├── reports/
├── requirements.txt
├── Dockerfile
└── README.md
```

Additional source, model and dataset files are retained in their respective directories.

---

**Project status:** Local end-to-end video API integration has been successfully demonstrated. Production readiness and general OCR accuracy remain subject to further validation.


## Model Weights — External Setup

Model weights are intentionally excluded from this public repository.
They are not redistributed through GitHub.

### Required model files

| Component | Required file | Location |
|---|---|---|
| Plate detector | plates-n960-v2.onnx | models/detector/ |
| OCR recognizer | model.safetensors | models/ocr/awiros-anpr-ocr/ |

### Setup

1. Obtain the authorized model files from the respective model owners or
   approved internal storage.
2. Create the following directories if they do not exist:

   models/detector/
   models/ocr/awiros-anpr-ocr/

3. Place each model file at its exact expected path.

Expected structure:

    models/
      detector/
        plates-n960-v2.onnx
      ocr/
        awiros-anpr-ocr/
          model.safetensors
          test.py
          en_dict.txt
          PaddleOCR/

4. Verify that both files exist before starting the API.

PowerShell verification:

    Test-Path models/detector/plates-n960-v2.onnx
    Test-Path models/ocr/awiros-anpr-ocr/model.safetensors

Both commands should return True.

### Important

The API cannot perform complete ANPR inference without these model files.
Do not upload private model weights, customer data, or restricted datasets
to this public repository.

## PaddleOCR Source Dependency

This project uses PaddleOCR source code from the official repository.

Upstream repository:
https://github.com/PaddlePaddle/PaddleOCR

Pinned commit:
5cf92330404ea5860077b488557bdce2268e980e

After cloning this project, run:

    git clone https://github.com/PaddlePaddle/PaddleOCR.git models/ocr/awiros-anpr-ocr/PaddleOCR

    git -C models/ocr/awiros-anpr-ocr/PaddleOCR checkout 5cf92330404ea5860077b488557bdce2268e980e

The PaddleOCR source directory is intentionally excluded from this repository.
Its licence is retained in PADDLEOCR-LICENSE.

