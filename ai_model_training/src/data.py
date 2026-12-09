"""Annotation loading, validation, deterministic document splits, and features."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any


FIELDS = (
    "PROVINSI", "KABUPATEN_KOTA", "NIK", "NAMA", "TEMPAT_TANGGAL_LAHIR",
    "JENIS_KELAMIN", "GOL_DARAH", "ALAMAT", "RT_RW", "KELURAHAN",
    "KECAMATAN", "AGAMA", "STATUS_KAWIN", "PEKERJAAN", "KEWARGANEGARAAN",
    "BERLAKU", "KOTA_DIKELUARKAN", "TANGGAL_DIKELUARKAN",
)
LABELS = ["O"] + [tag for field in FIELDS for tag in (f"B-{field}", f"I-{field}")]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
HASH_BUCKETS = 2048


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}") from error
            validate_document(document, line_number)
            documents.append(document)
    return documents


def validate_document(document: Any, line_number: int = 0) -> None:
    where = f"line {line_number}: " if line_number else ""
    if not isinstance(document, dict):
        raise ValueError(where + "each JSONL record must be an object")
    if not isinstance(document.get("document_id"), str) or not document["document_id"].strip():
        raise ValueError(where + "document_id is required")
    if document.get("source_type") not in {"synthetic", "real"}:
        raise ValueError(where + "source_type must be synthetic or real")
    size = document.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or any(not isinstance(x, (int, float)) or x <= 0 for x in size):
        raise ValueError(where + "image_size must be [width, height] in pixels")
    tokens = document.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError(where + "tokens must be a non-empty list")
    for token_index, token in enumerate(tokens):
        if not isinstance(token, dict) or not isinstance(token.get("text"), str) or not token["text"].strip():
            raise ValueError(where + f"token {token_index} needs non-empty text")
        box = token.get("bbox")
        if not isinstance(box, list) or len(box) != 4 or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in box):
            raise ValueError(where + f"token {token_index} bbox must be pixel [x1,y1,x2,y2]")
        width, height = size
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(where + f"token {token_index} bbox is outside image_size")
        confidence = token.get("confidence")
        if confidence is not None and (not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1):
            raise ValueError(where + f"token {token_index} confidence must be between 0 and 1")
        label = token.get("label")
        if label not in LABEL_TO_ID:
            raise ValueError(where + f"token {token_index} needs a supported BIO label")
        if label.startswith("I-"):
            field = label[2:]
            if token_index == 0 or tokens[token_index - 1].get("label") not in {f"B-{field}", f"I-{field}"}:
                raise ValueError(where + f"token {token_index} has I-{field} without preceding same-field B/I")


def document_splits(documents: list[dict[str, Any]], seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    if len(documents) < 3:
        raise ValueError("At least 3 annotated documents are needed for train/validation/test splits")
    ids = [document["document_id"] for document in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("document_id values must be unique; grouped variants need an explicit shared group id")
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    test_count = max(1, round(count * 0.15))
    validation_count = max(1, round(count * 0.15))
    train_count = count - validation_count - test_count
    if train_count < 1:
        raise ValueError("Not enough documents to produce non-empty 70/15/15 splits")
    return {
        "train": shuffled[:train_count],
        "validation": shuffled[train_count:train_count + validation_count],
        "test": shuffled[train_count + validation_count:],
    }


def token_features(document: dict[str, Any]) -> list[list[float]]:
    """Fixed FNV-1a character n-gram vector plus normalized xyxy and OCR score."""
    image_width, image_height = document["image_size"]
    features: list[list[float]] = []
    for token in document["tokens"]:
        text = f"^{token['text'].casefold()}$"
        vector = [0.0] * HASH_BUCKETS
        grams = [text[index:index + size] for size in (1, 2, 3) for index in range(max(0, len(text) - size + 1))]
        for gram in grams:
            value = 2166136261
            for byte in gram.encode("utf-8"):
                value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
            bucket = value % HASH_BUCKETS
            vector[bucket] += 1.0 if value & 1 else -1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        vector = [value / norm for value in vector]
        x1, y1, x2, y2 = token["bbox"]
        vector.extend([x1 / image_width, y1 / image_height, x2 / image_width, y2 / image_height, float(token.get("confidence", 0.0))])
        features.append(vector)
    return features


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
