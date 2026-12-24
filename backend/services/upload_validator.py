"""Magic-byte file validation and path-traversal protection."""
from __future__ import annotations

import os

MAGIC = {
    b"\x89PNG\r\n\x1a\n": "png",
    b"\x89PNG": "png",
    b"\xff\xd8\xff": "jpeg",
    b"II*\x00": "tiff",
    b"MM\x00*": "tiff",
}
MAX_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


def validate_upload(data: bytes, filename: str = "") -> dict:
    """
    Validate uploaded scan bytes via magic signature, max size, and safe filename.
    Raises ValueError on invalid uploads.
    """
    if not data:
        raise ValueError("Uploaded file is empty.")
    if len(data) > MAX_SIZE_BYTES:
        raise ValueError("File exceeds maximum allowed size (50 MB).")

    # Path traversal check
    if filename:
        norm = filename.replace("\\", "/")
        if ".." in norm or "/" in norm or "\x00" in norm:
            raise ValueError("Invalid filename (path traversal rejected).")

    kind = None
    for magic_bytes, detected_kind in MAGIC.items():
        if data.startswith(magic_bytes):
            kind = detected_kind
            break

    # DICOM magic bytes at offset 128
    if kind is None and len(data) >= 132 and data[128:132] == b"DICM":
        kind = "dicom"
    elif kind is None and data.startswith(b"DICM"):
        kind = "dicom"

    if kind is None:
        raise ValueError(
            "Unsupported or spoofed file type (magic-byte check failed). "
            "Accepted formats: PNG, JPEG, TIFF, DICOM."
        )

    ext = os.path.splitext(filename)[1].lower() if filename else ""
    return {"valid": True, "type": kind, "size": len(data), "extension": ext}
