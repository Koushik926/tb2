# Medical Report Generation from Radiographs for Tuberculosis Detection

## Project Overview

This mini project demonstrates an end-to-end AI pipeline for chest X-ray tuberculosis (TB) screening and automated report generation.

The system features **14 healthcare-focused capabilities**:

1. **Multi-class severity classification** - Normal / Mild TB / Moderate TB / Severe TB
2. **Patient risk assessment** - Low/Medium/High risk based on model + clinical inputs (smoking, symptoms)
3. **Image quality checks** - Resolution validation (min 256px) + blur detection (Laplacian variance threshold)
4. **Explainability** - Grad-CAM heatmaps with upper/mid/lower lung region focus detection
5. **Structured reports** - Professional radiology-style sections (Patient Info, Scan Summary, Findings, Impression, Risk, Recommendation)
6. **Report export** - Both `.txt` and `.pdf` formats with embedded Grad-CAM visualization
7. **Prediction history** - Persistent CSV storage with date/time, prediction, confidence, risk level
8. **Model comparison** - Side-by-side analysis of two checkpoints with agreement metrics and prediction deltas
9. **Performance metrics** - Sidebar display of accuracy, precision, recall, F1, AUC from evaluation
10. **Clinical UI theme** - Professional medical dashboard styling with summary cards and colored badges
11. **Sample image selector** - Dropdown to choose from pre-loaded X-rays (no manual upload needed)
12. **AI explanation bot** - Rule-based Q&A assistant for prediction transparency
13. **Advanced statistics dashboard** - Prediction distribution charts, risk level breakdown, confidence statistics
14. **History analytics** - Aggregate metrics from prediction log with visual charts

Key capabilities:
- Classify radiographs into **Normal / Mild TB / Moderate TB / Severe TB**,
- Highlight salient regions using Grad-CAM,
- Estimate patient risk using symptoms and smoking status,
- Perform image quality checks (resolution + blur),
- Generate a structured radiology-style report,
- Export reports as `.txt` and `.pdf`,
- Maintain a prediction history dashboard,
- Export prediction history as CSV,
- Compare two model checkpoints side-by-side,
- Provide a short AI explanation assistant in the UI,
- Show a compact clinical summary strip for presentation,
- Display advanced prediction statistics and analytics,
- Present all outputs in a Streamlit web interface.

> **Academic use only**: This is a demonstration prototype and not a clinical diagnostic device.

## Dataset Used

The project uses publicly available TB chest X-ray datasets:

1. **Shenzhen Hospital Chest X-ray Dataset**
2. **Montgomery County Chest X-ray Dataset**

You can also add your own dataset (optional):
- Put files under `data/raw/custom/`
- Preferred structure:
   - `data/raw/custom/normal/*.png`
   - `data/raw/custom/tb/*.png`
- Filename convention also supported:
   - `*_0.png` = Normal
   - `*_1.png` = TB

When present, `data/raw/custom/` is automatically merged during dataset preparation.

Processed data outputs:
- `data/processed/manifest.csv`
- `data/processed/train.csv`
- `data/processed/val.csv`
- `data/processed/test.csv`

A built-in demo image is available at:
- `data/sample_images/sample_xray.png`

## Model Architecture

Primary model:
- **DenseNet121** (transfer learning, ImageNet pretrained)

Alternatives supported:
- ResNet50
- EfficientNet-B0

Classifier head:
- Global average pooled features
- Dropout + linear output
- Sigmoid probability for binary TB detection

Explainability:
- **Grad-CAM** heatmap
- Heatmap + transparent overlay visualization

## Training Results

Artifacts generated after training and evaluation:
- Model checkpoint: `outputs/models/best_model.pt`
- Training history: `outputs/models/train_history.json`
- Curves: `outputs/models/training_curves.png`
- Evaluation metrics: `outputs/reports/evaluation_metrics.json`
- Confusion matrix: `outputs/reports/confusion_matrix.png`
- ROC curve: `outputs/reports/roc_curve.png`
- PR curve: `outputs/reports/pr_curve.png`

Example evaluation (current run):
- Accuracy: 85.8%
- Precision: 93.75%
- Recall: 76.3%
- F1: 84.1%
- AUC-ROC: 0.8975

## How to Run

### 1) Activate environment

Recommended:

```bash
conda activate face-rec-m4
cd /Users/rkoushik/TB2
```

### 2) Install dependencies (if needed)

```bash
pip install -r requirements.txt
```

### 3) Train model

```bash
python src/train.py --architecture densenet121 --epochs 20 --batch-size 16 --num-workers 0
```

If you added custom data under `data/raw/custom/`, no extra flags are required.

Quick smoke training:

```bash
python src/train.py --epochs 1 --batch-size 8 --num-workers 0 --cpu
```

### 4) Evaluate model

```bash
python src/evaluate.py --model-name best_model.pt --num-workers 0
```

### 5) Launch demo app

```bash
streamlit run app/streamlit_app.py
```

## Demo Instructions

1. Open `http://localhost:8501`.
2. Use either:
   - **Upload chest X-ray**, or
   - **Load Sample X-ray** (no manual upload needed).
3. Review the left panel for:
   - uploaded image,
   - prediction badge (Normal / Mild / Moderate / Severe),
   - threshold-based binary decision,
   - confidence score,
   - risk level,
   - inference time.
4. Review the right panel for:
   - Original X-ray,
   - Grad-CAM heatmap,
   - Transparent overlay.
5. View **Why this prediction?** section for confidence explanations with Grad-CAM focus region.
6. Check the **Model Comparison** section (if a secondary model exists) for side-by-side metrics.
7. Interact with the **Explain this result** Q&A bot for transparency.
8. Browse the **Prediction History Dashboard** with CSV export.
9. Review **Advanced Prediction Analytics** for aggregate statistics:
   - Total predictions, Normal/TB breakdown
   - Average confidence scores and distributions
   - Risk level distribution chart
10. Read the generated **Radiology Report** section:
    - Patient Information,
    - Scan Summary,
    - Findings,
    - Impression,
    - Confidence Score,
    - Risk Level,
    - Predicted Class,
    - Grad-CAM Focus Region,
    - Why this prediction?,
    - Recommendation.
11. Download report as `.txt` or `.pdf`.

---

For mini-project presentation, keep these folders ready:
- `outputs/models/`
- `outputs/reports/`
- `outputs/heatmaps/`
