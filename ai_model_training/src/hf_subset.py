"""Bounded Hugging Face Dataset Viewer access for a small flat-subset preview."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image


DATASET_ID = "cloverx-id/indonesian-id-card-dummy"
DATASET_REVISION = "872d9996ef00c205457b5745e74ca74646eb017f"
ROWS_API = "https://datasets-server.huggingface.co/rows"


def fetch_rows(limit: int, offset: int = 0, timeout: int = 60) -> tuple[list[dict[str, Any]], int]:
    """Fetch no more than 100 row metadata records; no image bytes are fetched here."""
    if not 1 <= limit <= 100:
        raise ValueError("Preview limit must be between 1 and 100")
    if offset < 0:
        raise ValueError("offset cannot be negative")
    response = requests.get(
        ROWS_API,
        params={"dataset": DATASET_ID, "config": "flat", "split": "train", "offset": offset, "length": limit},
        timeout=timeout,
    )
    if response.status_code == 429:
        raise RuntimeError("Hugging Face rate-limited the preview request; wait and rerun this cell")
    response.raise_for_status()
    payload = response.json()
    rows = [wrapped["row"] for wrapped in payload.get("rows", [])]
    if len(rows) > limit:
        raise RuntimeError("Dataset Viewer returned more rows than the configured preview limit")
    return rows, int(payload.get("num_rows_total", 0))


def bbox_xyxy(field: dict[str, Any]) -> list[float] | None:
    """Read flat XYXY boxes or convert a four-corner polygon to its enclosing XYXY box."""
    box = field.get("bounding_box_tight", field.get("bounding_box"))
    if isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(value, (int, float)) for value in box):
        return [float(value) for value in box]
    polygon = field.get("bounding_box_3d")
    if isinstance(polygon, (list, tuple)) and polygon and all(isinstance(point, (list, tuple)) and len(point) >= 2 for point in polygon):
        xs = [float(point[0]) for point in polygon]
        ys = [float(point[1]) for point in polygon]
        return [min(xs), min(ys), max(xs), max(ys)]
    return None


def parse_annotations(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = row.get("annotations_json")
    if not isinstance(raw, str):
        raise ValueError("Row is missing string annotations_json")
    data = json.loads(raw)
    text_fields = data.get("text_fields")
    if not isinstance(text_fields, dict):
        raise ValueError("annotations_json.text_fields is missing or invalid")
    parsed: dict[str, dict[str, Any]] = {}
    width, height = int(row["image_width"]), int(row["image_height"])
    for key, value in text_fields.items():
        if not isinstance(value, dict):
            continue
        text = value.get("text", "")
        box = bbox_xyxy(value)
        if not isinstance(text, str) or not text.strip() or box is None:
            continue
        x1, y1, x2, y2 = box
        valid = 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        parsed[key] = {
            "text": text.strip(),
            "bbox": box,
            "semantic_label": value.get("label"),
            "valid_bbox": valid,
        }
    return parsed


def infer_schema(rows: list[dict[str, Any]]) -> dict[str, str]:
    schema: dict[str, str] = {}
    for row in rows:
        for key, value in row.items():
            if key == "image":
                kind = "Image({src,width,height})"
            elif key not in schema or schema[key] == "null":
                kind = type(value).__name__
            else:
                kind = schema[key]
            if key not in schema or schema[key] == "null":
                schema[key] = kind
    return schema


def estimate_storage(row_count: int, parquet_bytes: int, declared_rows: int, free_bytes: int, max_bytes: int) -> dict[str, int | bool]:
    if row_count < 1 or declared_rows < 1 or parquet_bytes < 1:
        raise ValueError("Storage estimate requires positive dataset metadata")
    average_row_bytes = parquet_bytes / declared_rows
    estimate = int(average_row_bytes * row_count)
    return {
        "rows_requested": row_count,
        "average_parquet_bytes_per_row": int(average_row_bytes),
        "estimated_parquet_bytes_for_subset": estimate,
        "preview_image_budget_bytes": max_bytes,
        "free_local_bytes": free_bytes,
        "within_preview_budget": estimate <= max_bytes and free_bytes >= max_bytes,
    }


def download_preview_images(
    rows: list[dict[str, Any]],
    output_dir: Path,
    max_total_bytes: int = 32 * 1024 * 1024,
    max_image_bytes: int = 8 * 1024 * 1024,
    chunk_bytes: int = 64 * 1024,
) -> list[Path]:
    """Stream only configured preview images and enforce declared and actual byte limits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    consumed = 0
    for index, row in enumerate(rows):
        image_info = row.get("image")
        url = image_info.get("src") if isinstance(image_info, dict) else None
        if not isinstance(url, str):
            raise ValueError(f"Preview row {index} does not have an image URL")
        host = urlparse(url).hostname or ""
        if not (host == "huggingface.co" or host.endswith(".huggingface.co")):
            raise ValueError("Refusing to fetch image from a non-Hugging Face host")
        target = output_dir / f"flat_preview_{index:03d}.image"
        image_bytes = 0
        try:
            with requests.get(url, stream=True, timeout=90) as response:
                response.raise_for_status()
                declared_size = response.headers.get("Content-Length")
                if declared_size is not None:
                    declared_size_int = int(declared_size)
                    if declared_size_int > max_image_bytes or consumed + declared_size_int > max_total_bytes:
                        raise ValueError("Preview image size exceeds configured storage limit; nothing further downloaded")
                with target.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=chunk_bytes):
                        if not chunk:
                            continue
                        image_bytes += len(chunk)
                        if image_bytes > max_image_bytes or consumed + image_bytes > max_total_bytes:
                            raise ValueError("Preview stream exceeded configured storage limit")
                        output.write(chunk)
            with Image.open(target) as image:
                image.verify()
            consumed += image_bytes
            paths.append(target)
        except Exception:
            target.unlink(missing_ok=True)
            raise
    return paths


def image_storage_preflight(path: Path, max_bytes: int) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free
