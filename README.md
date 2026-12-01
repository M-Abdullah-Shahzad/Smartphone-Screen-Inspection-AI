# Smartphone Screen Inspection AI

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python) ![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-success) ![API](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)

An experimental computer-vision pipeline for inspecting smartphone images. It detects and crops a phone, localizes and rectifies the screen, segments visible defects, then produces a decision with supporting measurements.

## Pipeline architecture

```mermaid
flowchart TD
 A[Input image] --> B[Image quality assessment]
 B --> C[Phone detection and crop]
 C --> D[Screen localization]
 D --> E[Perspective normalization]
 E --> F[Defect segmentation]
 F --> G[Mask and zone analysis]
 G --> H[Decision engine]
 H --> I[Inspection report and API response]
```

## Capabilities
- Phone detection and padded crop.
- Screen localization and perspective normalization.
- Scratch, oil and stain segmentation.
- Confidence filtering and image-quality checks.
- Defect area, connected components, centroids and screen zones.
- Plain-language inspection decisions with technical details.
- FastAPI service and browser interface.
- Optional gamma and CLAHE enhancement for dark screens.

## Test-set results

The following values are taken from the committed evaluation JSON reports and use the **held-out test split**. They are not validation-set scores.

| Pipeline stage | Precision | Recall | mAP@50 | mAP@50–95 | Inference / image |
|---|---:|---:|---:|---:|---:|
| Phone detection | 70.9% | 65.0% | 55.7% | 32.6% | 80.2 ms |
| Screen segmentation | 75.7% | 86.7% | 81.2% | 55.6% | 182.7 ms |
| Defect segmentation | **85.7%** | **79.0%** | **80.1%** | 50.6% | **141.0 ms** |

**Measurement context:** Windows 10, Python 3.11.15, PyTorch 2.13.0 CPU build, Ultralytics 8.4.127, CUDA unavailable. The inference figures are per-model test inference timings reported by Ultralytics; they are **not end-to-end pipeline latency** and will vary with hardware and input conditions.

Evaluation artifacts:
- [Phone detector test metrics](reports/phone_baseline_report.json)
- [Screen segmentation metrics](reports/screen_detection_metrics.json)
- [Defect segmentation metrics](reports/defect_segmentation_metrics.json)
- [Pipeline smoke-test summary](reports/pipeline_summary.json)

### Per-class defect results

| Defect class | Precision | Recall | mAP@50 |
|---|---:|---:|---:|
| Scratch | 95.4% | 84.4% | 89.7% |
| Oil | 96.0% | 100.0% | 97.2% |
| Stain | 65.7% | 52.6% | 53.4% |

The stain class is the main weakness in the current defect test results. Phone localization also needs improvement before production use.

### Reproducibility and demo assets

Model checkpoints and source datasets are not distributed in this repository. The committed JSON reports preserve evaluation metrics and environment metadata, but **they are not sufficient to reproduce inference**. Obtain the corresponding licensed datasets and trained checkpoints separately, place the weights at the paths specified in `configs/pipeline.yaml`, and update that configuration if needed.

No before/after image gallery is currently included in the tracked repository. Add only sample images that are cleared for public redistribution, with the original input, predicted overlay and a short caption for each case. Do not use private customer/device images or fabricate example outputs.


## Repository layout
- `src/phone` — phone detection and evaluation.
- `src/screen` — screen localization, normalization and training.
- `src/defect` — defect data preparation, training and fine-tuning.
- `src/pipeline` — end-to-end inference and decision logic.
- `src/evaluation` — evaluation summaries.
- `src/api` — FastAPI service and browser interface.
- `configs` — model paths and thresholds.
- `reports` — compact evaluation reports.

## Requirements and installation
Use Python 3.11 or newer.

```bash
git clone https://github.com/M-Abdullah-Shahzad/Smartphone-Screen-Inspection-AI.git
cd Smartphone-Screen-Inspection-AI
python -m venv .venv
```

Activate:

```powershell
# Windows
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install core and API dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements_api.txt
```

## Model weights and data
Model checkpoints are not committed. Place weights at the paths configured in `configs/pipeline.yaml`, or update the configuration to match your local files. Obtain datasets and weights separately and check their licenses.

## Run inference

Single image:

```bash
python src/pipeline/run_pipeline.py --input path/to/photo.jpg --output-dir runs/pipeline
```

Folder:

```bash
python src/pipeline/run_pipeline.py --input-dir path/to/images --output-dir runs/pipeline
```

Add `--save-annotated` to save defect overlays.

## Run API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. The documented endpoints include `GET /health`, `POST /predict` and `GET /`.

## Test cases and validation
Use the repository's evaluation scripts and reports for quantitative model assessment. Suggested end-to-end checks:

| Test | Expected result |
|---|---|
| Valid phone image | Pipeline returns a structured inspection result |
| No phone present | Detection/validation reports no valid phone |
| Dark or low-quality image | Quality check or enhancement path is exercised |
| Defect-free screen | No defect region is reported above configured thresholds |
| Defect image | Segmentation masks and measurements are returned |
| Missing checkpoint | Clear model/configuration error |
| API health | `GET /health` returns service status |

These are test scenarios, not claims that they were executed in this update.

## Limitations
This is an experimental inspection system, not a certified quality-control instrument. Results depend on model weights, image conditions, dataset coverage and thresholds. Validate on representative real-world devices before operational use.

## License
Check repository and dataset/pretrained-weight licensing before redistribution or commercial use.
