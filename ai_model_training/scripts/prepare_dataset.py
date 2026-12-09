"""Validate token BIO JSONL and create reproducible document-level 70/15/15 splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import document_splits, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("datasets/annotations/ktp_tokens.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.annotations.is_file():
        raise SystemExit(f"Annotation file not found: {args.annotations}. Training requires reviewed token BIO labels; YOLO boxes alone are insufficient.")
    documents = read_jsonl(args.annotations)
    splits = document_splits(documents, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, records in splits.items():
        target = args.output_dir / f"{split_name}.jsonl"
        target.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
        print(f"{split_name}: {len(records)} documents -> {target}")
    print(f"Validated {len(documents)} annotated documents. No OCR text was printed.")


if __name__ == "__main__":
    main()
