"""Conservative baseline that extracts fields from OCR tokens and boxes."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "PROVINSI": ("PROVINSI",),
    "KABUPATEN_KOTA": ("KOTA", "KABUPATEN/KOTA", "KABUPATEN", "KOTA/KABUPATEN"),
    "NIK": ("NIK",),
    "NAMA": ("NAMA",),
    "TEMPAT_TANGGAL_LAHIR": ("TEMPAT TANGGAL LAHIR", "TEMPAT/TANGGAL LAHIR"),
    "JENIS_KELAMIN": ("JENIS KELAMIN",),
    "GOL_DARAH": ("GOL DARAH", "GOL. DARAH"),
    "ALAMAT": ("ALAMAT",),
    "RT_RW": ("RT/RW", "RT RW"),
    "KELURAHAN": ("KELURAHAN/DESA", "KELURAHAN", "DESA"),
    "KECAMATAN": ("KECAMATAN",),
    "AGAMA": ("AGAMA",),
    "STATUS_KAWIN": ("STATUS PERKAWINAN",),
    "PEKERJAAN": ("PEKERJAAN",),
    "KEWARGANEGARAAN": ("KEWARGANEGARAAN",),
    "BERLAKU": ("BERLAKU HINGGA", "BERLAKU"),
    "KOTA_DIKELUARKAN": ("KOTA", "TEMPAT PENERBITAN"),
    "TANGGAL_DIKELUARKAN": ("TANGGAL KTP DIKELUARKAN", "TANGGAL PENERBITAN"),
}

VALUE_VALIDATORS: dict[str, re.Pattern[str]] = {
    "NIK": re.compile(r"(?<!\d)\d{16}(?!\d)"),
    "RT_RW": re.compile(r"\b\d{1,3}\s*/\s*\d{1,3}\b"),
    "TEMPAT_TANGGAL_LAHIR": re.compile(
        r"\b\d{1,2}[-/ ](?:\d{1,2}|JAN|FEB|MAR|APR|MEI|JUN|JUL|AGU|SEP|OKT|NOV|DES)[-/ ]\d{2,4}\b",
        re.IGNORECASE,
    ),
}


def _normalize(text: str) -> str:
    return " ".join(text.upper().replace(":", " ").split())


def _valid_box(box: Any) -> bool:
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(isinstance(value, (int, float)) for value in box)
        and box[2] >= box[0]
        and box[3] >= box[1]
    )


def _same_row(left: list[float], right: list[float], tolerance: float = 0.025) -> bool:
    left_height = max(1.0, left[3] - left[1])
    right_height = max(1.0, right[3] - right[1])
    return abs((left[1] + left[3]) / 2 - (right[1] + right[3]) / 2) <= max(
        left_height, right_height, tolerance
    )


def extract_fields(tokens: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract likely values from [{text,bbox,confidence?}], without logging OCR."""
    clean = [
        token for token in tokens
        if isinstance(token.get("text"), str) and _valid_box(token.get("bbox"))
    ]
    clean.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    result: dict[str, Any] = {field: None for field in FIELD_ALIASES}
    confidences: dict[str, float] = {}

    for index, token in enumerate(clean):
        label = _normalize(token["text"]).strip(" .")
        matched_field = next(
            (field for field, aliases in FIELD_ALIASES.items()
             if any(label == _normalize(alias) for alias in aliases)),
            None,
        )
        if not matched_field:
            continue

        # Join tokens on the same OCR line to support split value and label blocks.
        row = [
            item for item in clean[index + 1:]
            if _same_row(token["bbox"], item["bbox"])
            and item["bbox"][0] >= token["bbox"][0]
        ]
        row.sort(key=lambda item: item["bbox"][0])
        value = " ".join(item["text"].strip() for item in row).strip(" :-")
        if not value:
            continue

        validator = VALUE_VALIDATORS.get(matched_field)
        if validator:
            match = validator.search(value)
            if match:
                value = match.group(0)
            else:
                continue
        elif matched_field == "JENIS_KELAMIN":
            match = re.search(r"\b(LAKI-LAKI|PEREMPUAN)\b", value, re.I)
            if not match:
                continue
            value = match.group(1).upper()
        elif matched_field == "GOL_DARAH":
            match = re.search(r"\b(AB|A|B|O)\b", value, re.I)
            if not match:
                continue
            value = match.group(1).upper()

        result[matched_field] = value
        values_confidence = [item.get("confidence") for item in row]
        usable = [float(score) for score in values_confidence if isinstance(score, (int, float))]
        if usable:
            confidences[matched_field] = sum(usable) / len(usable)

    result["confidence"] = confidences
    return result
