"""DICOM metadata parser with graceful fallback when pydicom is not installed."""
from __future__ import annotations

import io

try:
    import pydicom  # type: ignore[import-not-found]
except ImportError:
    pydicom = None


class DICOMParser:
    def extract_metadata(self, scan_bytes: bytes) -> dict:
        if pydicom is None:
            is_dcm = len(scan_bytes) >= 132 and scan_bytes[128:132] == b"DICM"
            return {
                "patient_age": "Not Available",
                "modality": "DICOM (pydicom not installed)" if is_dcm else "Standard Upload Protocol",
                "slice_thickness": "N/A",
                "dicom_valid": False,
            }
        try:
            dicom_data = pydicom.dcmread(io.BytesIO(scan_bytes), force=True)
            patient_age = str(getattr(dicom_data, "PatientAge", "Unknown"))
            modality = str(getattr(dicom_data, "Modality", "Unknown"))
            slice_thickness = getattr(dicom_data, "SliceThickness", "Unknown")
            if slice_thickness != "Unknown":
                slice_thickness = f"{slice_thickness} mm"
            return {
                "patient_age": patient_age,
                "modality": modality,
                "slice_thickness": str(slice_thickness),
                "dicom_valid": True,
            }
        except Exception as exc:
            return {
                "patient_age": "Not Available",
                "modality": "Standard Upload Protocol",
                "slice_thickness": "N/A",
                "dicom_valid": False,
                "error": str(exc),
            }


dicom_parser = DICOMParser()
