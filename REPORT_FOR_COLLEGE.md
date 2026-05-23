# Mini Project Report: Automated TB Detection from Chest X‑rays

## Project Title
Medical Report Generation from Radiographs for Tuberculosis Detection

## Author
[Your Name]

## Date
4 May 2026

## Abstract
This project implements an end-to-end prototype for automated tuberculosis (TB) screening from chest X-ray images. It trains a deep neural network (DenseNet121) to detect TB, produces explainable Grad-CAM visualizations, generates structured radiology-style reports (text + PDF), and provides a Streamlit-based web interface for demo, history tracking, and analytics. The system is intended for academic demonstration and decision-support only.

## Objectives
- Build a binary TB classifier with actionable confidence and severity buckets.
- Provide explainability using Grad-CAM and region-level focus detection.
- Generate radiology-style reports (.txt and .pdf) with findings and recommendations.
- Create a Streamlit demo UI with patient inputs, prediction history, and analytics.
- Validate model performance on held-out data and provide deployment instructions.

## Project Structure (key files)
- `app/streamlit_app.py` — Streamlit UI, main demo logic, Grad-CAM display, report export.
- `src/model.py` — Model definitions and `build_model()` factory (DenseNet/ResNet/EfficientNet variants).
- `src/train.py` — Training loop for model fine-tuning.
- `src/evaluate.py` — Evaluation utilities to compute metrics and save `evaluation_metrics.json`.
- `src/gradcam.py` — Grad-CAM implementation and heatmap overlay helpers.
- `src/report_generator.py` — Report text and PDF creation logic.
- `src/clinical_assistant.py` — Clinical rules: severity mapping, risk scoring, history, analytics.
- `outputs/models/best_model.pt` — Best model checkpoint after training.
- `outputs/reports/evaluation_metrics.json` — Evaluation metrics (accuracy, precision, recall, AUC, threshold).

## Environment & Dependencies
Python environment (conda) used in this project: `face-rec-m4`.
Primary dependencies (see `requirements.txt`):
```

torch>=2.2.0
torchvision>=0.17.0
albumentations>=1.4.0
opencv-python-headless>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
scipy>=1.11.0
matplotlib>=3.7.0
seaborn>=0.13.0
streamlit>=1.31.0
plotly>=5.18.0
tqdm>=4.66.0
requests>=2.31.0
Pillow>=10.0.0
fpdf2>=2.7.0
reportlab>=4.0.0
```

## Dataset
Sources used in the project:
- Shenzhen Hospital Chest X-ray Dataset (`data/raw/shenzhen`)
- Montgomery County Chest X-ray Dataset (`data/raw/montgomery`)
- Optional: user-provided images under `data/raw/custom/` — structure:
	- `data/raw/custom/normal/*.png`
	- `data/raw/custom/tb/*.png`

Processed artifacts are stored under `data/processed/` (manifest, train/val/test CSVs).

## Preprocessing
- Resize to 224×224 pixels (model input)
- Image normalization with ImageNet mean/std: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- Training-time augmentations: random rotations, flips and contrast adjustments via Albumentations

## Model Architecture
- Base backbone: DenseNet121 (transfer learning from ImageNet)
- Classifier head: dropout + single linear output (sigmoid for binary TB probability)
- Alternate backbones supported: ResNet50, EfficientNet-B0 (via `src/model.py`)

## Training Setup
- Loss: Binary Cross-Entropy with logits (BCEWithLogitsLoss)
- Optimizer: Adam (common default) or SGD (user-selectable in `src/train.py`)
- Batch size used in evaluation runs: 16 (configurable)
- Epochs: configurable; final checkpoint saved at `outputs/models/best_model.pt`

## Evaluation Results (from `outputs/reports/evaluation_metrics.json`)
- Accuracy: 97.33%
- Precision: 90.45%
- Recall (Sensitivity): 98.17%
- F1 score: 94.15%
- AUC-ROC: 99.62%
- Optimal decision threshold (Youden's J): 0.6723

## Explainability
- Grad-CAM heatmaps are produced per prediction (`src/gradcam.py`) and optionally overlaid on the original X-ray.
- The Grad-CAM is analyzed to determine focus region (upper/mid/lower lung thirds) and included in the report.

## Streamlit Demo
- Primary interface: `app/streamlit_app.py` — provides upload, sample selector, patient info input, model settings, and report generation.
- Features: severity buckets (Normal/Mild/Moderate/Severe), risk scoring, image quality checks, history, model comparison, analytics, PDF reports.

## How to run (quick)
1. Activate conda env and install deps:
```bash
conda activate face-rec-m4
pip install -r requirements.txt
```
2. Launch the demo:
```bash
streamlit run app/streamlit_app.py
```
3. Open `http://127.0.0.1:8501` in your browser.

## Results & Discussion
- The trained DenseNet121 achieved high sensitivity (98.17%), which is important for screening — fewer false negatives.
- Precision (90.45%) is also strong, indicating relatively low false positives in the held-out evaluation.
- The model's predicted probabilities are well-separated (normal mean ~0.0065, TB mean ~0.998 in validation subset), indicating a confident classifier on the test distribution used.

## Limitations
- This is a research/demo prototype; not validated in clinical workflows or across diverse populations.
- Potential dataset bias (source datasets are limited geographically) and differences in acquisition protocols may impact generalization.
- Grad-CAM is heuristic and not a guaranteed localization of pathology; clinical correlation is required.

## Ethical considerations
- System intended only for decision support and educational/demo use. Do not deploy for clinical diagnosis without regulatory approvals and prospective validation.

## Future Work
- Add cross-site validation and external test sets.
- Add multi-label detection for common chest pathologies (pneumonia, consolidation, nodules).
- Integrate DICOM support and handle higher resolutions with patch-based inference.

## References
- Dataset papers: Shenzhen and Montgomery chest X-ray datasets (cite in final submission)
- DenseNet paper: Huang et al., 2017
- Grad-CAM paper: Selvaraju et al., 2017

## Appendix
- Key artifacts:
	- Model checkpoint: `outputs/models/best_model.pt`
	- Evaluation metrics: `outputs/reports/evaluation_metrics.json`
	- Prediction history: `outputs/history.csv`

---

_End of report — replace `[Your Name]` above with your details before submission._
