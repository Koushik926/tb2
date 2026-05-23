"""Streamlit app for TB detection + report generation."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clinical_assistant import (  # noqa: E402
    append_prediction_history,
    bot_explanation,
    classify_tb_severity,
    compute_prediction_statistics,
    derive_risk_level,
    explanation_text,
    get_sample_images,
    load_prediction_history,
    quality_check_image,
)
from src.gradcam import GradCAM, overlay_heatmap_on_image  # noqa: E402
from src.model import build_model  # noqa: E402
from src.report_generator import generate_report, infer_cam_focus, save_report_as_pdf  # noqa: E402

def load_trained_model(model_path: Path):
    checkpoint = torch.load(model_path, map_location="cpu")
    architecture = checkpoint.get("architecture", "densenet121")
    image_size = checkpoint.get("image_size", 224)

    model = build_model(architecture=architecture, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, image_size


def discover_secondary_models(primary_model_path: Path) -> list[Path]:
    """Feature 8: detect optional checkpoints for model comparison mode."""
    model_dir = primary_model_path.parent
    candidates = sorted(model_dir.glob("*.pt"))
    return [p for p in candidates if p != primary_model_path]


def load_performance_metrics(project_root: Path) -> dict[str, float] | None:
    """Load evaluation metrics for sidebar display.

    Prefers reports/evaluation_metrics.json, falls back to outputs/reports.
    """
    candidates = [
        project_root / "reports" / "evaluation_metrics.json",
        project_root / "outputs" / "reports" / "evaluation_metrics.json",
    ]
    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as fp:
                return json.load(fp)
    return None


def load_model_metadata(model_path: Path, project_root: Path) -> dict[str, Any]:
    """Collect model and training metadata for optional display."""
    checkpoint = torch.load(model_path, map_location="cpu")
    history_path = project_root / "outputs" / "models" / "train_history.json"
    manifest_path = project_root / "data" / "processed" / "manifest.csv"

    history = {}
    if history_path.exists():
        with history_path.open("r", encoding="utf-8") as fp:
            history = json.load(fp)

    epochs = len(history.get("train_loss", []))
    train_auc_values = history.get("train_auc", [])
    val_auc_values = history.get("val_auc", [])

    dataset_size = None
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fp:
            dataset_size = max(sum(1 for _ in fp) - 1, 0)

    return {
        "model_architecture": checkpoint.get("architecture", "densenet121"),
        "training_epochs": epochs if epochs > 0 else "N/A",
        "dataset_size": dataset_size if dataset_size is not None else "N/A",
        "training_auc": round(max(train_auc_values), 4) if train_auc_values else "N/A",
        "validation_auc": round(max(val_auc_values), 4) if val_auc_values else "N/A",
    }


def preprocess_for_inference(image_rgb: np.ndarray, image_size: int) -> torch.Tensor:
    transform = A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    tensor = transform(image=image_rgb)["image"].unsqueeze(0)
    return tensor


def cam_to_heatmap_rgb(cam_map: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Convert normalized CAM map into a visible RGB heatmap image."""
    h, w = target_shape
    cam_resized = cv2.resize(cam_map, (w, h))
    heatmap = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)


def run_inference(model, gradcam: GradCAM, image_rgb: np.ndarray, image_size: int) -> dict[str, Any]:
    """Run model prediction + Grad-CAM and return all display-ready outputs."""
    start = time.perf_counter()

    input_tensor = preprocess_for_inference(image_rgb, image_size=image_size)
    with torch.no_grad():
        logits = model(input_tensor)
        prob = float(torch.sigmoid(logits).item())

    cam_map = gradcam(input_tensor)
    overlay = overlay_heatmap_on_image(image_rgb, cam_map, alpha=0.4)
    heatmap = cam_to_heatmap_rgb(cam_map, target_shape=image_rgb.shape[:2])
    focus_label, focus_means = compute_cam_focus(cam_map)

    elapsed = time.perf_counter() - start

    return {
        "probability": prob,
        "cam_map": cam_map,
        "heatmap": heatmap,
        "overlay": overlay,
        "focus_label": focus_label,
        "focus_means": focus_means,
        "inference_time": elapsed,
    }


def compute_cam_focus(cam_map: np.ndarray) -> tuple[str, tuple[float, float, float]]:
    h = cam_map.shape[0]
    thirds = [cam_map[: h // 3, :], cam_map[h // 3 : 2 * h // 3, :], cam_map[2 * h // 3 :, :]]
    means = tuple(float(x.mean()) for x in thirds)
    return infer_cam_focus(means), means


def save_report(report_text: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    out_path.write_text(report_text, encoding="utf-8")
    return out_path


def make_gauge(probability: float):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={"text": "TB Probability (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "darkred"},
                "steps": [
                    {"range": [0, 45], "color": "lightgreen"},
                    {"range": [45, 75], "color": "khaki"},
                    {"range": [75, 100], "color": "salmon"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def render_result_badge(label: str) -> None:
    """Render color-coded classification badge (Feature 2)."""
    color_map = {
        "Normal": "#2e7d32",
        "Mild TB": "#f9a825",
        "Moderate TB": "#ef6c00",
        "Severe TB": "#c62828",
    }
    bg = color_map.get(label, "#263238")
    st.markdown(
        f"""
        <div style="
            display:inline-block;
            padding:8px 14px;
            border-radius:8px;
            background:{bg};
            color:white;
            font-weight:700;
            font-size:16px;
            margin-bottom:10px;
        ">{label}</div>
        """,
        unsafe_allow_html=True,
    )


def get_input_image(project_root: Path) -> tuple[np.ndarray | None, str]:
    """Feature 11: handle uploaded image or sample image loading."""
    st.subheader("🩻 X-ray Input")
    st.caption("Upload a chest X-ray or load one of the included sample images.")

    input_mode = st.radio(
        "Choose input source",
        ["Upload X-ray", "Use Sample X-ray"],
        horizontal=True,
        label_visibility="collapsed",
        key="input_mode_radio",
    )

    uploaded = None
    sample_files = get_sample_images(project_root)
    selected_sample_path = None

    if input_mode == "Upload X-ray":
        uploaded = st.file_uploader(
            "Upload chest X-ray",
            type=["png", "jpg", "jpeg"],
            key="xray_uploader",
            help="Select a chest X-ray image to analyze.",
        )
        if uploaded is not None:
            st.success(f"Uploaded: {uploaded.name}")
            st.session_state.pop("sample_image_path", None)
    else:
        if sample_files:
            selected_sample_path = st.selectbox(
                "Choose a sample image",
                options=sample_files,
                format_func=lambda p: p.name,
                help="Pick a sample X-ray and click 'Load Sample X-ray'.",
                key="sample_image_selectbox",
            )
            if st.button("Load Sample X-ray", key="load_sample_button"):
                st.session_state["sample_image_path"] = str(selected_sample_path)
                st.success(f"Loaded sample: {selected_sample_path.name}")
        else:
            st.warning("No sample images found in data/sample_images/ or data/raw/sample_images/")

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        if pil_img.mode == "RGBA":
            bg = Image.new("RGB", pil_img.size, (255, 255, 255))
            bg.paste(pil_img, mask=pil_img.split()[3])
            pil_img = bg
        gray = pil_img.convert("L")
        image_np = np.array(gray)
        return cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB), f"Uploaded: {uploaded.name}"

    sample_path = st.session_state.get("sample_image_path")
    if sample_path and Path(sample_path).exists():
        image_np = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
        if image_np is not None:
            return cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB), f"Sample: {Path(sample_path).name}"

    return None, ""


def render_sidebar(project_root: Path, model_path: Path) -> float:
    """Render sidebar with model performance metrics, threshold slider, and metadata.

    Returns the selected classification threshold.
    """
    metrics = load_performance_metrics(project_root)

    st.sidebar.header("⚙️ Detection Settings")
    st.sidebar.markdown(
        """
**Classification Threshold** controls the sensitivity vs specificity trade-off:
- **Lower** → detects more TB cases (higher sensitivity, fewer missed TB)
- **Higher** → more conservative (fewer false alarms)

Tip: start near the **Optimal threshold (Youden's J)** shown below.
        """
    )

    default_threshold = 0.25
    if metrics is not None and metrics.get("optimal_threshold") is not None:
        raw = float(metrics["optimal_threshold"])
        raw = min(max(raw, 0.10), 0.90)
        default_threshold = round(raw / 0.05) * 0.05

    threshold = st.sidebar.slider(
        "TB Detection Threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(default_threshold),
        step=0.05,
        format="%.2f",
        help="Probability above this value is classified as TB Detected.",
    )

    st.sidebar.header("📊 Model Performance")

    if metrics is None:
        st.sidebar.info("Run evaluation to populate performance metrics.")
    else:
        optimal_threshold = metrics.get("optimal_threshold")
        if optimal_threshold:
            st.sidebar.info(f"Optimal threshold (Youden's J): {optimal_threshold:.2f}")
        st.sidebar.metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
        st.sidebar.metric("Precision", f"{metrics.get('precision', 0) * 100:.2f}%")
        st.sidebar.metric("Recall (Sensitivity)", f"{metrics.get('recall', 0) * 100:.2f}%")
        st.sidebar.metric("Specificity", f"{metrics.get('specificity', 0) * 100:.2f}%")
        st.sidebar.metric("F1 Score", f"{metrics.get('f1', 0) * 100:.2f}%")
        st.sidebar.metric("AUC-ROC", f"{metrics.get('auc_roc', 0):.4f}")

    history_path = project_root / "outputs" / "models" / "train_history.json"
    if history_path.exists():
        with history_path.open() as fp:
            history = json.load(fp)
        num_epochs = len(history.get("train_loss", []))
        if num_epochs < 5:
            st.sidebar.warning(
                f"⚠️ Model trained for only **{num_epochs} epoch(s)**. "
                "Accuracy on real images will be limited. "
                "Re-train with `--epochs 20` for best results."
            )

    if st.sidebar.checkbox("Show Model Metadata"):
        metadata = load_model_metadata(model_path, project_root)
        st.sidebar.json(metadata)

    return threshold


def render_patient_info_form() -> dict[str, Any]:
    """Feature 1: patient information module in sidebar."""
    st.sidebar.header("🧑‍⚕️ Patient Information")
    age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=35, step=1)
    gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
    smoking = st.sidebar.selectbox("Smoking Status", ["No", "Yes"])
    symptoms = st.sidebar.multiselect("Symptoms", ["cough", "fever", "weight loss"], default=[])
    return {
        "Age": age,
        "Gender": gender,
        "Smoking Status": smoking,
        "Symptoms": ", ".join(symptoms) if symptoms else "None",
        "symptoms_list": symptoms,
    }


def render_metrics_panel(metrics: dict[str, float] | None) -> None:
    """Feature 9: show model metrics in main UI using formatted text + chart."""
    st.subheader("📈 Model Performance Snapshot")
    if metrics is None:
        st.info("Evaluation metrics file not found. Run evaluation to view metrics here.")
        return

    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
    cols[1].metric("Precision", f"{metrics.get('precision', 0) * 100:.2f}%")
    cols[2].metric("Recall", f"{metrics.get('recall', 0) * 100:.2f}%")
    cols[3].metric("F1 Score", f"{metrics.get('f1', 0) * 100:.2f}%")
    cols[4].metric("AUC", f"{metrics.get('auc_roc', 0):.4f}")

    labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    values = [
        metrics.get("accuracy", 0),
        metrics.get("precision", 0),
        metrics.get("recall", 0),
        metrics.get("f1", 0),
    ]
    fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=["#1e88e5", "#43a047", "#fb8c00", "#8e24aa"])])
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=10, b=10), yaxis=dict(range=[0, 1], title="Score"))
    st.plotly_chart(fig, use_container_width=True)


def apply_clinical_theme() -> None:
    """Apply lightweight visual polish for presentation-grade UI."""
    st.markdown(
        """
        <style>
            .main .block-container {padding-top: 1.4rem;}
            .tb-card {
                border: 1px solid #e3e8ef;
                border-radius: 12px;
                padding: 10px 14px;
                background: linear-gradient(180deg, #f8fbff 0%, #ffffff 100%);
                margin-bottom: 10px;
            }
            .tb-card-title {font-size: 0.85rem; color: #607d8b; margin-bottom: 4px;}
            .tb-card-value {font-size: 1.05rem; font-weight: 700; color: #0d47a1;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_clinical_summary_cards(
    severity: str,
    binary_decision: str,
    risk_level: str,
    inference_time: float,
) -> None:
    """Top-level compact summary cards for quick demo storytelling."""
    cards = st.columns(4)
    payload = [
        ("Severity", severity),
        ("Binary Decision", binary_decision),
        ("Risk Level", risk_level),
        ("Inference Time", f"{inference_time:.2f} s"),
    ]
    for col, (title, value) in zip(cards, payload):
        col.markdown(
            f"<div class='tb-card'><div class='tb-card-title'>{title}</div><div class='tb-card-value'>{value}</div></div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="TB Radiograph AI", page_icon="🫁", layout="wide")
    apply_clinical_theme()

    st.title("🫁 Medical Report Generation from Radiographs for TB Detection")
    st.write(
        "Upload a chest X-ray image to detect tuberculosis, visualize Grad-CAM, and generate an automated report."
    )

    model_path = PROJECT_ROOT / "outputs" / "models" / "best_model.pt"
    if not model_path.exists():
        st.error("Model checkpoint not found. Please train the model first.")
        st.stop()

    threshold = render_sidebar(PROJECT_ROOT, model_path)
    patient_info = render_patient_info_form()
    compare_models = st.sidebar.toggle("Compare Models", value=False)

    model, image_size = load_trained_model(model_path)
    gradcam = GradCAM(model, model.target_layer)

    model_b = None
    image_size_b = image_size
    model_b_label = ""
    if compare_models:
        secondary_models = discover_secondary_models(model_path)
        if secondary_models:
            model_b_path = st.sidebar.selectbox(
                "Model B",
                options=secondary_models,
                format_func=lambda p: p.name,
            )
            model_b, image_size_b = load_trained_model(Path(model_b_path))
            model_b_label = Path(model_b_path).name
        else:
            st.sidebar.info("No secondary model checkpoint found in outputs/models.")

    image_rgb, source_label = get_input_image(PROJECT_ROOT)

    if image_rgb is None:
        st.info("Upload a CXR image or click 'Load Sample X-ray' to run a demo inference.")
        return

    # Feature 5: image quality check before prediction.
    quality = quality_check_image(image_rgb)
    if quality["warning"]:
        st.warning("Low quality image may affect prediction accuracy.")
        st.caption("; ".join(quality["reasons"]))
    with st.expander("Image Quality Details"):
        st.json(
            {
                "resolution": f"{quality['width']}x{quality['height']}",
                "blur_score": round(quality["blur_score"], 2),
                "low_resolution": quality["low_resolution"],
                "blurry": quality["blurry"],
            }
        )

    result = run_inference(model, gradcam, image_rgb=image_rgb, image_size=image_size)
    prob = result["probability"]
    heatmap = result["heatmap"]
    overlay = result["overlay"]
    focus_label = result["focus_label"]
    focus_means = result["focus_means"]
    inference_time = result["inference_time"]

    # Feature 2: severity buckets.
    severity_label = classify_tb_severity(prob)

    # Feature 1: derived risk level.
    risk_level = derive_risk_level(
        tb_probability=prob,
        smoking_status=patient_info["Smoking Status"],
        symptoms=patient_info["symptoms_list"],
    )

    # Feature 3: confidence explanation text.
    confidence_expl = explanation_text(prob, focus_label, severity_label)

    report = generate_report(
        tb_probability=prob,
        cam_focus=focus_label,
        patient_information={
            "Age": patient_info["Age"],
            "Gender": patient_info["Gender"],
            "Smoking Status": patient_info["Smoking Status"],
            "Symptoms": patient_info["Symptoms"],
        },
        severity_label=severity_label,
        risk_level=risk_level,
        confidence_explanation=confidence_expl,
    )
    report_text = report.to_text()
    # Keep multi-class severity independent, and show threshold-based binary decision separately.
    pred_label = severity_label
    binary_decision = "TB Detected" if prob >= threshold else "Normal"

    heatmap_dir = PROJECT_ROOT / "outputs" / "heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = heatmap_dir / f"heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    latest_overlay_path = heatmap_dir / "latest_overlay.png"
    cv2.imwrite(str(heatmap_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(latest_overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    report_dir = PROJECT_ROOT / "outputs" / "reports"
    saved_report_path = save_report(report_text, report_dir)
    saved_pdf_path = save_report_as_pdf(
        report_text,
        report_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        report_data=report,
        gradcam_image_path=latest_overlay_path,
    )

    # Feature 6: persist prediction history as CSV.
    history_path = PROJECT_ROOT / "outputs" / "history.csv"
    signature = (
        f"{source_label}_{round(prob, 4)}_{risk_level}_{patient_info['Age']}_"
        f"{patient_info['Smoking Status']}_{patient_info['Symptoms']}"
    )
    if st.session_state.get("last_history_signature") != signature:
        append_prediction_history(history_path, pred_label, prob, risk_level)
        st.session_state["last_history_signature"] = signature

    # Professional layout and outputs.
    render_clinical_summary_cards(pred_label, binary_decision, risk_level, inference_time)
    render_metrics_panel(load_performance_metrics(PROJECT_ROOT))

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Input and Prediction")
        if source_label:
            st.caption(source_label)
        st.image(image_rgb, caption="Uploaded Chest X-ray", width=400)

        render_result_badge(pred_label)
        st.metric("Confidence Score", f"{prob * 100:.2f}%")
        st.metric("Binary Decision (Threshold)", binary_decision)
        st.metric("Risk Level", risk_level)
        st.metric("Inference Time", f"{inference_time:.2f} seconds")
        st.caption(f"Decision threshold: **{threshold:.2f}** — adjust in sidebar")
        st.plotly_chart(make_gauge(prob), use_container_width=True)

        st.json(
            {
                "tb_probability": round(prob, 4),
                "severity": severity_label,
                "risk_level": risk_level,
                "cam_focus": focus_label,
                "cam_focus_means": [round(x, 4) for x in focus_means],
            }
        )

    with right_col:
        st.subheader("Grad-CAM Visualization")
        # Feature 4: original + heatmap + transparent overlay.
        c1, c2, c3 = st.columns(3)
        c1.image(image_rgb, caption="Original X-ray", width=400)
        c2.image(heatmap, caption="Grad-CAM Heatmap", width=400)
        c3.image(overlay, caption="Overlay (Transparent)", width=400)

    # Feature 3: confidence explanation panel.
    st.subheader("Why this prediction?")
    st.markdown(f"- **TB probability:** {prob * 100:.2f}%")
    st.markdown(f"- **Grad-CAM focus region:** {focus_label} lung")
    st.info(confidence_expl)

    # Feature 8: optional model comparison.
    if compare_models:
        st.subheader("🧪 Model Comparison")
        if model_b is None:
            st.caption("Model B unavailable. Add another `.pt` file in outputs/models for side-by-side comparison.")
        else:
            gradcam_b = GradCAM(model_b, model_b.target_layer)
            result_b = run_inference(model_b, gradcam_b, image_rgb=image_rgb, image_size=image_size_b)
            prob_b = result_b["probability"]
            severity_b = classify_tb_severity(prob_b)

            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown("**Model A (Current)**")
                st.metric("Prediction", severity_label)
                st.metric("TB Probability", f"{prob * 100:.2f}%")
                st.caption(f"Binary: {'TB Detected' if prob >= threshold else 'Normal'} @ threshold {threshold:.2f}")
            with cc2:
                st.markdown(f"**Model B ({model_b_label})**")
                st.metric("Prediction", severity_b)
                st.metric("TB Probability", f"{prob_b * 100:.2f}%")
                st.caption(f"Binary: {'TB Detected' if prob_b >= threshold else 'Normal'} @ threshold {threshold:.2f}")

            delta = prob - prob_b
            agree = "Yes" if severity_label == severity_b else "No"
            st.info(
                f"Agreement on severity class: **{agree}** · "
                f"Probability delta (A-B): **{delta:+.3f}**"
            )

    # Feature 12: rule-based explanation bot.
    st.subheader("🤖 Explain this result")
    user_q = st.text_input("Ask a question about this prediction", placeholder="Why is this classified as Severe TB?")
    if user_q:
        st.success(bot_explanation(user_q, pred_label, focus_label, risk_level))

    # Feature 6: prediction history dashboard.
    st.subheader("🗂️ Prediction History Dashboard")
    history_df = load_prediction_history(history_path)
    st.dataframe(history_df.tail(20), use_container_width=True)
    c_hist_1, c_hist_2 = st.columns([1, 3])
    with c_hist_1:
        if st.button("Clear History"):
            history_path.unlink(missing_ok=True)
            st.success("Prediction history cleared.")
            st.rerun()
    with c_hist_2:
        st.caption("History is stored in outputs/history.csv")

    if not history_df.empty:
        st.download_button(
            "Download History (.csv)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="history.csv",
            mime="text/csv",
        )

    # Feature 13: Advanced statistics dashboard
    st.subheader("📊 Advanced Prediction Analytics")
    stats = compute_prediction_statistics(history_df)
    
    if stats["total_predictions"] > 0:
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Predictions", stats["total_predictions"])
        with col2:
            st.metric("Normal Cases", f"{stats['normal_predictions']} ({stats['normal_percentage']:.1f}%)")
        with col3:
            st.metric("TB Cases", f"{stats['tb_predictions']} ({stats['tb_percentage']:.1f}%)")
        with col4:
            st.metric("Avg Confidence", f"{stats['avg_confidence']:.3f}")
        
        # Risk distribution chart
        if any(stats["risk_distribution"].values()):
            col_chart = st.columns(1)[0]
            risk_labels = list(stats["risk_distribution"].keys())
            risk_values = list(stats["risk_distribution"].values())
            fig = go.Figure(data=[
                go.Bar(x=risk_labels, y=risk_values, marker_color=['#2ecc71', '#f39c12', '#e74c3c'])
            ])
            fig.update_layout(
                title="Risk Level Distribution (All Predictions)",
                xaxis_title="Risk Level",
                yaxis_title="Count",
                height=350,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.caption("Statistics based on prediction history (outputs/history.csv)")
    else:
        st.info("📌 No predictions in history yet. Make a prediction above to see analytics.")

    st.subheader("Generated Radiology Report")
    st.text(report_text)
    st.success(f"Saved report to: {saved_report_path} and {saved_pdf_path}")

    st.download_button(
        "Download Report (.txt)",
        data=report_text.encode("utf-8"),
        file_name=saved_report_path.name,
        mime="text/plain",
    )

    with open(saved_pdf_path, "rb") as fp:
        st.download_button(
            "Download Report (.pdf)",
            data=fp.read(),
            file_name=saved_pdf_path.name,
            mime="application/pdf",
        )


if __name__ == "__main__":
    main()
