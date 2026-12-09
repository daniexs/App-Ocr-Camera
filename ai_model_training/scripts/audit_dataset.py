"""Audit public Hugging Face repository metadata without downloading dataset rows."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from huggingface_hub import HfApi


PRIMARY = "cloverx-id/indonesian-id-card-dummy"
ORIGINAL = "cloverxion/KTP-INDONESIA-INDONESIAN-ID-CARD-DUMMY-24K"
SERVER = "https://datasets-server.huggingface.co"


def get_json(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "ktp-colab-metadata-audit/0.1"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code == 429 and attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            return {"_error": f"HTTP {error.code}"}
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                return {"_error": type(error).__name__}
            time.sleep(2 ** attempt)
    return {"_error": "retry limit reached"}


def audit() -> dict[str, Any]:
    api = HfApi()
    siblings = []
    repo_error = None
    revision = None
    license_name = "cc-by-4.0"
    tags: list[str] = []
    try:
        info = api.dataset_info(PRIMARY, files_metadata=True)
        revision = info.sha
        license_name = (info.card_data or {}).get("license") or license_name
        tags = info.tags or []
        for sibling in info.siblings or []:
            siblings.append({"path": sibling.rfilename, "size": sibling.size})
    except Exception as error:  # Colab may hit transient hub/network throttling.
        repo_error = type(error).__name__

    split_url = f"{SERVER}/splits?{urlencode({'dataset': PRIMARY})}"
    parquet_url = f"{SERVER}/parquet?{urlencode({'dataset': PRIMARY})}"
    splits_data = get_json(split_url)
    parquet_data = get_json(parquet_url)
    shard_groups: dict[str, dict[str, int]] = {}
    for shard in parquet_data.get("parquet_files", []):
        group = shard_groups.setdefault(shard.get("config", "unknown"), {"shards": 0, "bytes": 0})
        group["shards"] += 1
        group["bytes"] += int(shard.get("size") or 0)

    return {
        "primary_repo": PRIMARY,
        "original_repo": ORIGINAL,
        "primary_url": f"https://huggingface.co/datasets/{PRIMARY}",
        "original_url": f"https://huggingface.co/datasets/{ORIGINAL}",
        "revision": revision,
        "license": license_name,
        "tags": tags,
        "repo_files": siblings,
        "configs_and_splits": splits_data.get("splits", []),
        "metadata_api_errors": {
            "repo": repo_error,
            "splits": splits_data.get("_error"),
            "parquet": parquet_data.get("_error"),
        },
        "parquet_by_config": shard_groups,
        "dataset_rows_downloaded": 0,
        "image_files_downloaded": 0,
        "audit_scope": "Repository and conversion metadata only. No row, annotation, or image content downloaded.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/hf_dataset_audit.json"))
    args = parser.parse_args()
    report = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if report["metadata_api_errors"]["splits"] or report["metadata_api_errors"]["parquet"]:
        print("Metadata audit saved with API limitations; check metadata_api_errors.")
    else:
        print(f"Metadata audit saved: {len(report['configs_and_splits'])} split entries, no rows/images downloaded.")


if __name__ == "__main__":
    main()
