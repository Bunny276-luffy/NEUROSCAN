"""
ReportLab PDF Diagnostic Report Generator.
Renders:
- Prediction summary & 3-Zone Conformal Risk Control (CRC) thresholds, areas, FNR bound & overlay PNG
- Aleatoric Entropy vs Epistemic Mutual Information decomposition + Abstention / Queue badge
- UP-Radiomics per-feature mean ± std, CV%, and Stable vs Filtered: Boundary-Unstable table
- Research-only disclaimer footer
"""
from __future__ import annotations

import base64
import io
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


class ReportGenerator:
    """Generates PDF diagnostic reports for NEUROSCAN."""

    def generate_pdf_report(self, payload: Dict[str, Any]) -> io.BytesIO:
        # Accept either {results: {...}, radiomics: [...]} or raw results dict
        results = payload.get("results", payload)
        radiomics: List[Dict[str, Any]] = payload.get("radiomics", [])
        up_rad: Dict[str, Any] = payload.get("up_radiomics", {})

        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        # Header
        c.setFont("Helvetica-Bold", 18)
        c.setFillColor(colors.HexColor("#0f172a"))
        c.drawString(46, height - 46, "NEUROSCAN — Uncertainty-Aware MRI Analysis Report")
        c.setFont("Helvetica", 9)
        c.setFillColor(colors.HexColor("#b91c1c"))
        c.drawString(
            46,
            height - 62,
            "RESEARCH & EDUCATIONAL PROTOTYPE ONLY — NOT CLINICALLY VALIDATED FOR DIAGNOSIS",
        )
        c.setStrokeColor(colors.HexColor("#cbd5e1"))
        c.line(46, height - 70, width - 46, height - 70)

        y = height - 92

        # 1. Inference Results
        pred = results.get("prediction", {})
        meta = results.get("metadata", {})
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont("Helvetica-Bold", 12)
        c.drawString(46, y, "1. Inference Summary")
        y -= 16
        c.setFont("Helvetica", 10)
        has_tumor = bool(pred.get("has_tumor", False))
        c.setFillColor(colors.HexColor("#dc2626") if has_tumor else colors.HexColor("#059669"))
        c.drawString(
            58,
            y,
            f"Finding: {'Candidate Lesion Detected' if has_tumor else 'No Significant Lesion Detected'}",
        )
        c.setFillColor(colors.black)
        y -= 14
        c.drawString(
            58,
            y,
            f"Organ: {meta.get('organ', 'BRAIN')} | Context: {meta.get('context_mode', 'N/A')} | "
            f"Peak Prob: {pred.get('tumor_probability', 0)}% | Confidence: {pred.get('confidence_score', 0)}%",
        )
        y -= 14
        c.drawString(
            58,
            y,
            f"Model: {meta.get('model_used', 'N/A')} | Time: {meta.get('inference_time_ms', 0)} ms | "
            f"Modality: {meta.get('modality', 'Unknown')} | Age: {meta.get('patient_age', 'Unknown')}",
        )
        y -= 22

        # 2. Uncertainty Decomposition & Abstention
        unc = results.get("uncertainty", {})
        c.setFont("Helvetica-Bold", 12)
        c.drawString(46, y, "2. Aleatoric vs. Epistemic Uncertainty & Selective Abstention")
        y -= 16
        c.setFont("Helvetica", 10)
        c.drawString(
            58,
            y,
            f"Predictive Entropy (Total): {unc.get('total', 0)}% | "
            f"Aleatoric Entropy (Data Noise): {unc.get('aleatoric', 0)}% | "
            f"Epistemic MI (Model Gap): {unc.get('epistemic', 0)}%",
        )
        y -= 14
        if unc.get("abstain") or unc.get("is_high_uncertainty"):
            c.setFillColor(colors.HexColor("#d97706"))
            c.drawString(
                58,
                y,
                f"ABSTAINED -> RADIOLOGIST REVIEW QUEUE "
                f"(Item #{unc.get('review_queue_id', 'pending')}) — High Epistemic Uncertainty",
            )
            c.setFillColor(colors.black)
        else:
            c.setFillColor(colors.HexColor("#059669"))
            c.drawString(58, y, "Status: Below epistemic abstention threshold — Automated summary released.")
            c.setFillColor(colors.black)
        y -= 22

        # 3. 3-Zone Conformal Risk Control (CRC)
        crc = results.get("conformal", {})
        c.setFont("Helvetica-Bold", 12)
        c.drawString(46, y, "3. 3-Zone Conformal Risk Control (CRC) Tumor Margins")
        y -= 16
        c.setFont("Helvetica", 10)
        thresholds = crc.get("thresholds", {})
        areas = crc.get("zone_areas_px", {})
        c.drawString(
            58,
            y,
            f"Target Coverage: {crc.get('coverage', 0.9) * 100:.0f}% (alpha={crc.get('alpha', 0.10)}) | "
            f"lambda_hat: {crc.get('lambda_hat', 'N/A')} | "
            f"Calibrated: {'Yes' if crc.get('calibrated') else 'No'} | "
            f"Est. FNR: {float(crc.get('estimated_fnr', 0)) * 100:.2f}%",
        )
        y -= 14
        c.setFillColor(colors.HexColor("#dc2626"))
        c.drawString(
            58,
            y,
            f"Definite Core (Red, p >= {thresholds.get('core', 0.70)}): {areas.get('core', 0)} px",
        )
        c.setFillColor(colors.HexColor("#d97706"))
        c.drawString(
            235,
            y,
            f"Expected Mean (Amber, p >= {thresholds.get('mean', 0.50)}): {areas.get('mean', 0)} px",
        )
        c.setFillColor(colors.HexColor("#059669"))
        c.drawString(
            420,
            y,
            f"Outer Safety (Emerald): {areas.get('outer', 0)} px",
        )
        c.setFillColor(colors.black)
        y -= 14

        # Render embedded 3-zone overlay PNG if available
        overlay_b64 = crc.get("overlay_png_base64") or results.get("visualizations", {}).get("overlay_png_base64")
        if overlay_b64:
            try:
                raw_png = base64.b64decode(overlay_b64)
                img_reader = ImageReader(io.BytesIO(raw_png))
                box_size = 115
                c.setFillColor(colors.HexColor("#0f172a"))
                c.rect(58, y - box_size - 4, box_size, box_size, fill=1, stroke=1)
                c.drawImage(img_reader, 58, y - box_size - 4, width=box_size, height=box_size, mask="auto")
                c.setFillColor(colors.HexColor("#334155"))
                c.setFont("Helvetica", 8)
                c.drawString(185, y - 28, "Nested Mask Guarantee: Core <= Mean <= Outer Safety")
                c.drawString(185, y - 42, f"Scalar Conformal Interval: [{crc.get('lower_bound', 0)*100:.1f}%, {crc.get('upper_bound', 0)*100:.1f}%]")
                c.drawString(185, y - 56, f"Outer Threshold (1 - lambda_hat): {thresholds.get('outer', 'N/A')}")
                c.drawString(185, y - 70, f"Margin Band Area (Outer \\ Core): {areas.get('margin_band', 0)} px")
                c.drawString(185, y - 84, f"Prediction Set: {', '.join(crc.get('prediction_set', [])) or 'N/A'}")
                y -= box_size + 22
            except Exception:
                y -= 10
        else:
            y -= 10

        # 4. UP-Radiomics Feature Stability Table
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 12)
        ret_pct = up_rad.get("retention_percent")
        title_rad = "4. UP-Radiomics Stability Filtering (CV <= 10%)"
        if ret_pct is not None:
            title_rad += f" — Retained: {ret_pct:.1f}%"
        c.drawString(46, y, title_rad)
        y -= 16

        if not radiomics and up_rad.get("feature_list"):
            radiomics = up_rad["feature_list"]

        if radiomics:
            c.setFont("Helvetica-Bold", 8.5)
            c.drawString(52, y, "Feature")
            c.drawString(185, y, "Mean ± Std")
            c.drawString(320, y, "CV %")
            c.drawString(385, y, "Stability Status")
            y -= 11
            c.setFont("Helvetica", 8.5)
            for feat in radiomics[:12]:
                label = str(feat.get("label") or feat.get("name", ""))
                mean_v = feat.get("mean", feat.get("value", 0.0))
                std_v = feat.get("std", 0.0)
                cv_v = feat.get("cv_percent", 0.0)
                stable = feat.get("stable", True)
                status = str(feat.get("status", "Stable" if stable else "Filtered: Boundary-Unstable"))

                c.setFillColor(colors.black)
                c.drawString(52, y, label[:28])
                c.drawString(185, y, f"{float(mean_v):.4f} ± {float(std_v):.4f}")
                c.drawString(320, y, f"{float(cv_v):.2f}%")
                c.setFillColor(colors.HexColor("#059669") if stable else colors.HexColor("#dc2626"))
                c.drawString(385, y, status)
                c.setFillColor(colors.black)
                y -= 12
                if y < 60:
                    break
        else:
            c.setFont("Helvetica-Oblique", 9)
            c.drawString(58, y, "No radiomics payload supplied with report request.")

        # Footer
        c.setFont("Helvetica-Oblique", 8)
        c.setStrokeColor(colors.gray)
        c.line(46, 48, width - 46, 48)
        c.setFillColor(colors.HexColor("#475569"))
        c.drawString(
            46,
            34,
            "Generated by NEUROSCAN. Research & educational prototype only — not intended for primary clinical diagnosis.",
        )

        c.showPage()
        c.save()
        buffer.seek(0)
        return buffer


report_generator = ReportGenerator()
