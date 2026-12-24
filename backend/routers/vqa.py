"""
Visual Question Answering (VQA) Router.
Grounds responses strictly in the numeric scan context (CRC 3-zone margins,
Aleatoric vs Epistemic MI uncertainty, UP-Radiomics, and abstention status).
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

try:
    import anthropic  # type: ignore[import-not-found]
except ImportError:
    anthropic = None  # optional dependency

router = APIRouter()


class DicomMetadata(BaseModel):
    patient_age: str = "Unknown"
    modality: str = "Unknown"
    slice_thickness: str = "Unknown"
    dicom_valid: bool = False


class ScanContext(BaseModel):
    tumor_probability: float = Field(..., ge=0, le=100)
    epistemic_uncertainty: float = Field(..., ge=0, le=100)
    aleatoric_uncertainty: float = Field(..., ge=0, le=100)
    total_uncertainty: float = Field(..., ge=0, le=100)
    has_tumor: bool
    confidence_score: float = Field(..., ge=0, le=100)
    bounding_boxes: List[List[float]] = []
    dicom_metadata: DicomMetadata = Field(default_factory=DicomMetadata)
    organ: str = "BRAIN"
    abstain: bool = False
    crc_coverage: Optional[float] = None
    crc_estimated_fnr: Optional[float] = None
    up_radiomics_retention_percent: Optional[float] = None


class VQARequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    scan_context: ScanContext


class VQAResponse(BaseModel):
    answer: str
    confidence: str
    disclaimer: str


def _build_system_prompt(ctx: ScanContext) -> str:
    boxes_text = (
        f"{len(ctx.bounding_boxes)} region(s) detected"
        if ctx.bounding_boxes
        else "No bounding boxes detected"
    )
    crc_line = (
        f"{ctx.crc_coverage * 100:.0f}% target coverage, est. FNR {ctx.crc_estimated_fnr * 100:.2f}%"
        if ctx.crc_coverage is not None and ctx.crc_estimated_fnr is not None
        else "Not provided"
    )
    return f"""You are NeuroScan's clinical research AI assistant. Answer questions
STRICTLY based on the numerical scan context below.
Do not invent or extrapolate beyond provided values.

=== SCAN CONTEXT ===
Organ Scanned          : {ctx.organ}
Tumor Detected         : {"YES" if ctx.has_tumor else "NO"}
Peak Tumor Probability : {ctx.tumor_probability:.1f}%
Model Confidence       : {ctx.confidence_score:.1f}%
Epistemic MI           : {ctx.epistemic_uncertainty:.2f}% (model knowledge gap)
Aleatoric Entropy      : {ctx.aleatoric_uncertainty:.2f}% (data/image ambiguity)
Total Predictive Ent.  : {ctx.total_uncertainty:.2f}%
Abstained to Queue     : {"YES" if ctx.abstain else "NO"}
CRC 3-Zone Margin      : {crc_line}
UP-Radiomics Retention : {ctx.up_radiomics_retention_percent if ctx.up_radiomics_retention_percent is not None else "N/A"}%
Lesion Regions         : {boxes_text}
Patient Age            : {ctx.dicom_metadata.patient_age}
Modality               : {ctx.dicom_metadata.modality}
Slice Thickness        : {ctx.dicom_metadata.slice_thickness}
=== END CONTEXT ===

Rules:
1. Answer concisely in 2-4 sentences.
2. Highlight radiologist review if Abstained to Queue is YES.
3. Never recommend treatment — research prototype only."""


def _offline_grounded_answer(ctx: ScanContext) -> str:
    finding = "a candidate lesion was detected" if ctx.has_tumor else "no significant lesion was detected"
    abstain_note = (
        "Because epistemic Mutual Information exceeded the abstention threshold, this scan was routed to the Radiologist Review Queue. "
        if ctx.abstain
        else "Epistemic Mutual Information remained below the abstention threshold. "
    )
    crc_note = (
        f"The 3-Zone Conformal Risk Control safety margin targets {ctx.crc_coverage * 100:.0f}% coverage "
        f"(estimated FNR: {ctx.crc_estimated_fnr * 100:.2f}%). "
        if ctx.crc_coverage is not None and ctx.crc_estimated_fnr is not None
        else ""
    )
    rad_note = (
        f"UP-Radiomics retained {ctx.up_radiomics_retention_percent:.1f}% of features under the CV <= 10% stability criterion."
        if ctx.up_radiomics_retention_percent is not None
        else ""
    )
    return (
        f"[OFFLINE GROUNDED SUMMARY — Research Prototype Only] "
        f"For this {ctx.organ} scan, {finding} with a peak probability of {ctx.tumor_probability:.1f}% "
        f"(confidence {ctx.confidence_score:.1f}%). "
        f"Epistemic Mutual Information is {ctx.epistemic_uncertainty:.2f}% versus aleatoric entropy of "
        f"{ctx.aleatoric_uncertainty:.2f}%. {abstain_note}{crc_note}{rad_note}"
    ).strip()


@router.post("/vqa/stream")
async def vqa_stream(request: VQARequest) -> StreamingResponse:
    """Streams an answer token-by-token using Server-Sent Events."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    def generate():
        if not api_key or api_key == "your_anthropic_api_key_here" or anthropic is None:
            text = _offline_grounded_answer(request.scan_context)
            for word in text.split(" "):
                yield f"data: {json.dumps({'chunk': word + ' '})}\n\n"
                time.sleep(0.015)
            yield "data: [DONE]\n\n"
            return

        try:
            client = anthropic.Anthropic(api_key=api_key)
            system_prompt = _build_system_prompt(request.scan_context)
            with client.messages.stream(
                model="claude-sonnet-4-20250514",
                max_tokens=512,
                system=system_prompt,
                messages=[{"role": "user", "content": request.question}],
            ) as stream:
                for text in stream.text_stream:
                    yield f"data: {json.dumps({'chunk': text})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'chunk': f'[ERROR] {exc}'})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/vqa", response_model=VQAResponse)
async def vqa_sync(request: VQARequest) -> VQAResponse:
    """Non-streaming VQA endpoint with offline grounded fallback."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key or api_key == "your_anthropic_api_key_here" or anthropic is None:
        return VQAResponse(
            answer=_offline_grounded_answer(request.scan_context),
            confidence="Offline (context-grounded summary)",
            disclaimer=(
                "Research & Educational Prototype Only — not clinically validated for diagnosis. "
                "Always consult a qualified radiologist."
            ),
        )

    client = anthropic.Anthropic(api_key=api_key)
    system_prompt = _build_system_prompt(request.scan_context)
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=512,
        system=system_prompt,
        messages=[{"role": "user", "content": request.question}],
    )
    answer_text: str = message.content[0].text  # type: ignore[index]

    ep = request.scan_context.epistemic_uncertainty
    confidence_label = (
        "Low — high epistemic MI (review queued)"
        if request.scan_context.abstain or ep > 15
        else "Moderate" if ep > 5 else "High"
    )
    return VQAResponse(
        answer=answer_text,
        confidence=confidence_label,
        disclaimer=(
            "AI-generated response grounded in scan metrics only — not a clinical diagnosis. "
            "Always consult a qualified radiologist."
        ),
    )
