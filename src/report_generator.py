"""Rule-based radiology report generation module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import textwrap
from typing import Any

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


@dataclass
class ReportResult:
    patient_information: dict[str, Any]
    scan_summary: str
    findings: str
    impression: str
    tb_probability: float
    severity_label: str
    risk_level: str
    cam_focus_region: str
    confidence_explanation: str
    recommendation: str

    def to_text(self) -> str:
        patient_block = "\n".join(
            [f"- {k}: {v}" for k, v in self.patient_information.items()]
        ) or "- Not provided"

        return (
            "Patient Chest Radiograph Analysis\n\n"
            f"Patient Information\n{patient_block}\n\n"
            f"Scan Summary\n{self.scan_summary}\n\n"
            f"Findings\n{self.findings}\n\n"
            f"Impression\n{self.impression}\n\n"
            f"Confidence Score\n{self.tb_probability * 100:.2f}%\n\n"
            f"Risk Level\n{self.risk_level}\n\n"
            f"Predicted Class\n{self.severity_label}\n\n"
            f"Grad-CAM Focus Region\n{self.cam_focus_region}\n\n"
            f"Why this prediction?\n{self.confidence_explanation}\n\n"
            f"Recommendation\n{self.recommendation}\n"
        )


def _region_description(cam_focus: str) -> str:
    if cam_focus == "upper":
        return "upper lung region"
    if cam_focus == "mid":
        return "mid-lung region"
    if cam_focus == "lower":
        return "lower lung region"
    return "bilateral lung fields"


def generate_report(
    tb_probability: float,
    cam_focus: str = "diffuse",
    patient_information: dict[str, Any] | None = None,
    severity_label: str = "TB Detected",
    risk_level: str = "Medium",
    confidence_explanation: str | None = None,
) -> ReportResult:
    region = _region_description(cam_focus)
    focus_region_label = region.title()
    patient_information = patient_information or {}

    if tb_probability >= 0.75:
        findings = f"Chest radiograph shows abnormal opacity predominantly in the {region}."
        impression = "Imaging findings are highly suggestive of pulmonary tuberculosis."
        recommendation = "Urgent microbiological confirmation (e.g., sputum GeneXpert/culture) and specialist referral are recommended."
    elif tb_probability >= 0.45:
        findings = f"Mild-to-moderate suspicious opacity is noted in the {region}."
        impression = "Findings are suspicious for possible pulmonary tuberculosis."
        recommendation = "Clinical correlation and confirmatory diagnostic testing are advised."
    else:
        findings = "No focal radiographic features strongly suggestive of active pulmonary tuberculosis are seen."
        impression = "Current image is more consistent with no radiographic evidence of active TB."
        recommendation = "If symptoms persist or risk factors are present, consider follow-up imaging and laboratory confirmation."

    scan_summary = (
        f"TB probability {tb_probability * 100:.2f}% with principal activation in the "
        f"{focus_region_label.lower()}."
    )
    if confidence_explanation is None:
        confidence_explanation = (
            f"Model attention is strongest in the {focus_region_label.lower()}, supporting "
            f"the {severity_label.lower()} prediction."
        )

    return ReportResult(
        patient_information=patient_information,
        scan_summary=scan_summary,
        findings=findings,
        impression=impression,
        tb_probability=tb_probability,
        severity_label=severity_label,
        risk_level=risk_level,
        cam_focus_region=focus_region_label,
        confidence_explanation=confidence_explanation,
        recommendation=recommendation,
    )


def infer_cam_focus(cam_map_mean: tuple[float, float, float]) -> str:
    """Infer rough CAM focus from (upper, mid, lower) mean activation."""
    upper, mid, lower = cam_map_mean
    best = max([(upper, "upper"), (mid, "mid"), (lower, "lower")], key=lambda x: x[0])[1]
    return best


def save_report_as_pdf(
    report_text: str,
    output_path: str | Path,
    report_data: ReportResult | None = None,
    gradcam_image_path: str | Path | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not HAS_REPORTLAB:
        # Fallback: save as text file with .pdf extension or .txt
        with open(str(output_path).replace('.pdf', '.txt'), 'w') as f:
            f.write(report_text)
        return Path(str(output_path).replace('.pdf', '.txt'))

    c = canvas.Canvas(str(output_path), pagesize=letter)
    width, height = letter
    y = height - 48
    line_height = 16

    if report_data is None:
        c.setFont("Helvetica", 11)
        for raw_line in report_text.splitlines():
            line = raw_line.rstrip("\n")
            if y < 50:
                c.showPage()
                c.setFont("Helvetica", 11)
                y = height - 50

            if line.strip() == "":
                y -= line_height // 2
                continue

            c.drawString(50, y, line)
            y -= line_height
    else:
        # Header
        c.setFillColor(colors.HexColor("#0d47a1"))
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, y, "AI Tuberculosis Screening Report")
        y -= 12
        c.setStrokeColor(colors.HexColor("#0d47a1"))
        c.line(50, y, width - 50, y)
        y -= 24

        def section(title: str, lines: list[str]) -> None:
            nonlocal y
            if y < 90:
                c.showPage()
                y = height - 50
            c.setFillColor(colors.black)
            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, y, title)
            y -= 16
            c.setFont("Helvetica", 10.5)
            for line in lines:
                wrapped_lines = textwrap.wrap(str(line), width=95) or [""]
                for wrapped in wrapped_lines:
                    if y < 60:
                        c.showPage()
                        y = height - 50
                        c.setFont("Helvetica", 10.5)
                    c.drawString(60, y, wrapped)
                    y -= 14
            y -= 4

        section(
            "Patient Information",
            [f"{k}: {v}" for k, v in report_data.patient_information.items()] or ["Not provided"],
        )
        section("Scan Summary", [report_data.scan_summary])
        section("Findings", [report_data.findings])
        section("Impression", [report_data.impression])
        section("Confidence Score", [f"{report_data.tb_probability * 100:.2f}%"])
        section("Risk Level", [report_data.risk_level])
        section("Predicted Class", [report_data.severity_label])
        section("Grad-CAM Focus Region", [report_data.cam_focus_region])
        section("Why this prediction?", [report_data.confidence_explanation])
        section("Recommendation", [report_data.recommendation])

        if gradcam_image_path is not None and Path(gradcam_image_path).exists():
            if y < 220:
                c.showPage()
                y = height - 50
            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, y, "Embedded Grad-CAM")
            y -= 12
            try:
                reader = ImageReader(str(gradcam_image_path))
                c.drawImage(reader, 50, max(y - 190, 50), width=250, height=180, preserveAspectRatio=True)
                y -= 200
            except Exception:
                c.setFont("Helvetica", 10)
                c.drawString(60, y, "Unable to embed Grad-CAM image.")
                y -= 14

    c.save()
    return output_path
