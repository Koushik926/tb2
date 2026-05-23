from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


def add_box(ax, xy, width, height, text, *, fontsize=11, fc="#F7F9FC", ec="#1F3B73", lw=1.8):
    rect = Rectangle(xy, width, height, linewidth=lw, edgecolor=ec, facecolor=fc, joinstyle="round")
    ax.add_patch(rect)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="#102A43",
        wrap=True,
    )
    return rect


def add_arrow(ax, start, end, *, color="#2F4B7C", lw=2.0, arrowstyle="->"):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
        mutation_scale=16,
        linewidth=lw,
        color=color,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(arrow)
    return arrow


def create_figure1(path="figure1_architecture.png"):
    fig, ax = plt.subplots(figsize=(18, 12), dpi=220)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12)
    ax.axis("off")

    # Left: training / data preparation pipeline
    left_x, left_w = 0.8, 3.35
    mid_x, mid_w = 5.15, 4.1
    right_x, right_w = 10.0, 3.9
    far_x, far_w = 14.35, 2.9
    box_h = 1.0

    ax.text(2.5, 11.55, "Training & Data Preparation", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#102A43")
    ax.text(7.2, 11.55, "Model Training Artifacts", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#102A43")
    ax.text(11.95, 11.55, "Inference / Reporting Runtime", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#102A43")
    ax.text(15.8, 11.55, "UI / Outputs", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#102A43")

    # Left column: dataset preparation
    b1 = add_box(ax, (left_x, 9.9), left_w, box_h, "data/raw/\nShenzhen, Montgomery,\ncustom images", fontsize=10.6)
    b2 = add_box(ax, (left_x, 8.2), left_w, box_h, "src/dataset_loader.py\nbuild_dataset_artifacts()", fontsize=10.2)
    b3 = add_box(ax, (left_x, 6.5), left_w, box_h, "data/processed/\nmanifest.csv\ntrain.csv\nval.csv\ntest.csv", fontsize=10.0)
    add_arrow(ax, (left_x + left_w / 2, 9.9), (left_x + left_w / 2, 9.2), lw=2.2)
    add_arrow(ax, (left_x + left_w / 2, 8.2), (left_x + left_w / 2, 7.5), lw=2.2)

    # Middle-left: training pipeline
    b4 = add_box(ax, (mid_x, 9.9), mid_w, box_h, "src/preprocessing.py\ncreate_dataloaders()", fontsize=10.8)
    b5 = add_box(ax, (mid_x, 8.2), mid_w, box_h, "src/train.py\nrun_epoch() + Adam +\nBCEWithLogitsLoss", fontsize=10.0)
    b6 = add_box(ax, (mid_x, 6.5), mid_w, box_h, "src/model.py\nbuild_model() → TBClassifier\n(DenseNet121 / ResNet50 / EfficientNet-B0)", fontsize=9.6)
    b7 = add_box(ax, (mid_x, 4.8), mid_w, box_h, "outputs/models/\nbest_model.pt\ntrain_history.json\ntraining_curves.png", fontsize=9.6)
    add_arrow(ax, (mid_x + mid_w / 2, 9.9), (mid_x + mid_w / 2, 9.2), lw=2.2)
    add_arrow(ax, (mid_x + mid_w / 2, 8.2), (mid_x + mid_w / 2, 7.5), lw=2.2)
    add_arrow(ax, (mid_x + mid_w / 2, 6.5), (mid_x + mid_w / 2, 5.8), lw=2.2)

    # Middle-right: inference / reporting runtime
    b8 = add_box(ax, (right_x, 9.9), right_w, box_h, "app/streamlit_app.py\nget_input_image()", fontsize=10.2)
    b9 = add_box(ax, (right_x, 8.2), right_w, box_h, "quality_check_image()\npreprocess_for_inference()", fontsize=9.8)
    b10 = add_box(ax, (right_x, 6.5), right_w, box_h, "load_trained_model()\n→ model.py\n→ GradCAM(src/gradcam.py)", fontsize=9.5)
    b11 = add_box(ax, (right_x, 4.8), right_w, box_h, "generate_report()\ninfer_cam_focus()\nsave_report_as_pdf()", fontsize=9.4)
    add_arrow(ax, (right_x + right_w / 2, 9.9), (right_x + right_w / 2, 9.2), lw=2.2)
    add_arrow(ax, (right_x + right_w / 2, 8.2), (right_x + right_w / 2, 7.5), lw=2.2)
    add_arrow(ax, (right_x + right_w / 2, 6.5), (right_x + right_w / 2, 5.8), lw=2.2)

    # Far-right: outputs and auxiliary modules
    b12 = add_box(ax, (far_x, 9.9), far_w, box_h, "Grad-CAM\noverlay_heatmap_on_image()", fontsize=9.2)
    b13 = add_box(ax, (far_x, 8.2), far_w, box_h, "outputs/heatmaps/\nlatest_overlay.png", fontsize=9.4)
    b14 = add_box(ax, (far_x, 6.5), far_w, box_h, "outputs/reports/\nreport_*.txt\nreport_*.pdf", fontsize=9.4)
    b15 = add_box(ax, (far_x, 4.8), far_w, box_h, "outputs/history.csv\nPrediction history", fontsize=9.6)

    # Cross-module arrows / data flow
    add_arrow(ax, (left_x + left_w, 7.0), (mid_x, 7.0), lw=2.0)
    add_arrow(ax, (mid_x + mid_w, 10.4), (right_x, 10.4), lw=2.0)
    add_arrow(ax, (right_x + right_w, 10.4), (far_x, 10.4), lw=2.0)
    add_arrow(ax, (right_x + right_w, 8.7), (far_x, 8.7), lw=2.0)
    add_arrow(ax, (right_x + right_w, 7.0), (far_x, 7.0), lw=2.0)
    add_arrow(ax, (right_x + right_w, 5.3), (far_x, 5.3), lw=2.0)

    # Patient data side channel
    patient = add_box(ax, (0.8, 3.1), 3.2, 1.0, "Patient Data\nAge, gender, smoking, symptoms", fontsize=10.2)
    add_arrow(ax, (4.0, 3.6), (10.0, 3.6), lw=2.2)
    ax.text(7.0, 3.85, "feeds risk scoring + report text", fontsize=9.8, color="#7A4E00", fontweight="bold")
    add_arrow(ax, (11.0, 3.6), (11.0, 4.8), lw=2.0)

    # Runtime outputs annotation
    ax.text(
        12.0,
        2.0,
        "Runtime outputs: prediction, Grad-CAM heatmap, overlay image, radiology report, PDF/TXT, prediction history",
        ha="center",
        va="center",
        fontsize=10.2,
        color="#334E68",
        fontweight="bold",
    )

    ax.text(9.0, 11.95, "Figure 1 — System Architecture (Code-Driven)", ha="center", va="center", fontsize=16, fontweight="bold", color="#102A43")

    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_figure2(path="figure2_workflow.png"):
    fig, ax = plt.subplots(figsize=(14, 16), dpi=220)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 20)
    ax.axis("off")

    box_w, box_h = 8.8, 1.05
    x = 2.6
    ys = [17.8, 16.0, 14.2, 12.4, 10.6, 8.8, 7.0, 5.2, 3.4, 1.6]
    labels = [
        "Start",
        "User opens Streamlit app / uploads or selects a chest X-ray",
        "Quality check_image() and preprocess_for_inference()",
        "load_trained_model() and model.py inference",
        "GradCAM.__call__() and overlay_heatmap_on_image()",
        "classify_tb_severity() and derive_risk_level()",
        "generate_report() and infer_cam_focus()",
        "save_report() + save_report_as_pdf() + append_prediction_history()",
        "Display outputs in streamlit_app.py\n(prediction, heatmap, report, metrics)",
        "End",
    ]

    boxes = []
    for y, label in zip(ys, labels):
        boxes.append(add_box(ax, (x, y), box_w, box_h, label, fontsize=11.0))

    for i in range(len(boxes) - 1):
        xmid = x + box_w / 2
        add_arrow(ax, (xmid, ys[i]), (xmid, ys[i + 1] + box_h), lw=2.2)

    # Side notes for actual code artifacts
    side1 = add_box(ax, (0.7, 12.6), 1.6, 1.0, "src/\nclinical_assistant.py", fontsize=8.8)
    side2 = add_box(ax, (11.6, 12.6), 1.7, 1.0, "src/\nreport_generator.py", fontsize=8.8)
    side3 = add_box(ax, (0.7, 7.3), 1.6, 1.0, "outputs/\nheatmaps/", fontsize=8.8)
    side4 = add_box(ax, (11.6, 7.3), 1.7, 1.0, "outputs/\nreports/ + history.csv", fontsize=8.8)

    add_arrow(ax, (2.3, 13.1), (2.6, 13.1), lw=1.6)
    add_arrow(ax, (11.4, 13.1), (11.4, 13.1), lw=0.1)
    add_arrow(ax, (2.3, 7.8), (2.6, 7.8), lw=1.6)

    ax.text(7.0, 19.1, "Figure 2 — Workflow / Execution Flow (Code-Driven)", ha="center", va="center", fontsize=16, fontweight="bold", color="#102A43")
    ax.text(7.0, 0.55, "The sequence follows app/streamlit_app.py and its calls into src/*.py modules.", ha="center", va="center", fontsize=9.6, color="#334E68")

    plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    create_figure1()
    create_figure2()
    print("Saved figure1_architecture.png and figure2_workflow.png")
