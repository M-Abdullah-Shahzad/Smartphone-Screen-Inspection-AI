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

## Baseline evaluation
The repository README's baseline reports list the following test-set metrics:

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Phone detector | 0.709 | 0.650 | 0.557 | 0.326 |
| Screen segmentation | 0.757 | 0.867 | 0.812 | 0.556 |
| Defect segmentation | 0.857 | 0.790 | 0.801 | 0.506 |

These are reported baseline evaluation values, not guarantees for new images. The stain class and phone localization require further validation.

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
