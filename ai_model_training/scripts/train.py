"""Train the BiLSTM after token-level BIO annotations have been reviewed."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from src.data import FIELDS, LABELS, LABEL_TO_ID, document_splits, read_jsonl, token_features
from src.model import KtpBiLstm
from src.rule_based import extract_fields


def collate_documents(docs: list[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    feature_rows = [torch.tensor(token_features(doc), dtype=torch.float32) for doc in docs]
    label_rows = [torch.tensor([LABEL_TO_ID[token["label"]] for token in doc["tokens"]], dtype=torch.long) for doc in docs]
    lengths = torch.tensor([len(row) for row in label_rows], dtype=torch.long)
    features = pad_sequence(feature_rows, batch_first=True).to(device)
    labels = pad_sequence(label_rows, batch_first=True, padding_value=-100).to(device)
    return features, labels, lengths


def evaluate(model: KtpBiLstm, docs: list[dict], device: torch.device, batch_size: int) -> tuple[float, dict]:
    model.eval()
    tp = [0] * len(LABELS); fp = [0] * len(LABELS); fn = [0] * len(LABELS)
    loss_sum = 0.0; token_count = 0
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
    with torch.no_grad():
        for start in range(0, len(docs), batch_size):
            batch = docs[start:start + batch_size]
            x, y, lengths = collate_documents(batch, device)
            logits = model(x, lengths)
            loss_sum += float(loss_fn(logits.reshape(-1, len(LABELS)), y.reshape(-1))) * int(lengths.sum())
            for row, length in enumerate(lengths.tolist()):
                predictions = logits[row, :length].argmax(-1).tolist()
                truth = y[row, :length].tolist()
                for expected, predicted in zip(truth, predictions):
                    if expected == predicted:
                        tp[expected] += 1
                    else:
                        fp[predicted] += 1; fn[expected] += 1
                token_count += length
    field_metrics = {}
    for field in LABELS[1:]:
        if not field.startswith("B-"):
            continue
        ids = {LABEL_TO_ID[field], LABEL_TO_ID["I-" + field[2:]]}
        true_positive = sum(tp[index] for index in ids)
        false_positive = sum(fp[index] for index in ids)
        false_negative = sum(fn[index] for index in ids)
        if true_positive + false_positive + false_negative:
            precision = true_positive / max(1, true_positive + false_positive)
            recall = true_positive / max(1, true_positive + false_negative)
            field_metrics[field[2:]] = {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(1e-12, precision + recall)}
    return loss_sum / max(1, token_count), field_metrics


def fields_from_bio(tokens: list[dict], labels: list[str]) -> dict[str, str]:
    fields: dict[str, list[str]] = {}
    active: str | None = None
    for token, label in zip(tokens, labels):
        if label == "O":
            active = None
        elif label.startswith("B-"):
            active = label[2:]
            fields.setdefault(active, []).append(token["text"])
        elif label.startswith("I-") and active == label[2:]:
            fields.setdefault(active, []).append(token["text"])
        else:
            active = None
    return {field: " ".join(words).strip().casefold() for field, words in fields.items()}


def exact_field_metrics(model: KtpBiLstm, docs: list[dict], device: torch.device, batch_size: int) -> dict:
    model.eval()
    field_correct: dict[str, int] = {}
    field_total: dict[str, int] = {}
    documents_exact = 0
    baseline_correct: dict[str, int] = {}
    baseline_total: dict[str, int] = {}
    baseline_documents_exact = 0
    baseline_document_count = 0
    with torch.no_grad():
        for start in range(0, len(docs), batch_size):
          batch = docs[start:start + batch_size]
          x, _, lengths = collate_documents(batch, device)
          logits = model(x, lengths)
          for row, (doc, length) in enumerate(zip(batch, lengths.tolist())):
            predicted = [LABELS[index] for index in logits[row, :length].argmax(-1).tolist()]
            expected = fields_from_bio(doc["tokens"], [token["label"] for token in doc["tokens"]])
            actual = fields_from_bio(doc["tokens"], predicted)
            doc_matches = actual == expected
            for field in FIELDS:
                expected_value = expected.get(field, "")
                field_total[field] = field_total.get(field, 0) + 1
                match = actual.get(field, "") == expected_value
                field_correct[field] = field_correct.get(field, 0) + int(match)
            documents_exact += int(doc_matches)

            baseline_input = [
                {"text": token["text"], "bbox": token["bbox"], "confidence": token.get("confidence")}
                for token in doc["tokens"]
            ]
            baseline = extract_fields(baseline_input)
            baseline_matches = True
            baseline_fields = 0
            for field in FIELDS:
                expected_value = expected.get(field, "")
                baseline_key = field
                if field in {"TEMPAT_LAHIR", "TANGGAL_LAHIR"}:
                    continue
                baseline_value = baseline.get(baseline_key)
                baseline_value = " ".join(str(baseline_value or "").split()).casefold()
                baseline_total[field] = baseline_total.get(field, 0) + 1
                match = baseline_value == expected_value
                baseline_correct[field] = baseline_correct.get(field, 0) + int(match)
                baseline_matches &= match
                baseline_fields += 1
            if baseline_fields:
                baseline_document_count += 1
                baseline_documents_exact += int(baseline_matches)
    return {
        "model_per_field_exact_accuracy": {field: field_correct.get(field, 0) / count for field, count in field_total.items()},
        "model_document_exact_match": documents_exact / max(1, len(docs)),
        "rule_baseline_per_field_exact_accuracy": {field: baseline_correct.get(field, 0) / count for field, count in baseline_total.items()},
        "rule_baseline_document_exact_match_on_comparable_fields": baseline_documents_exact / max(1, baseline_document_count),
        "rule_baseline_document_count_with_comparable_fields": baseline_document_count,
        "document_count": len(docs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("datasets/annotations/ktp_tokens.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from output-dir/last.pt")
    args = parser.parse_args()
    if not args.annotations.is_file():
        raise SystemExit("Missing token BIO annotations. Create and review datasets/annotations/ktp_tokens.jsonl first.")
    docs = read_jsonl(args.annotations)
    splits = document_splits(docs, args.seed)
    if len(docs) < 20:
        raise SystemExit("At least 20 annotated documents are required for a minimally meaningful training/validation/test run.")
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KtpBiLstm(2048 + 5, len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    best_loss = float("inf"); stale_epochs = 0; start_epoch = 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "training_history.jsonl"
    if args.resume:
        latest_path = args.output_dir / "last.pt"
        if not latest_path.is_file():
            raise SystemExit(f"Cannot resume: checkpoint not found: {latest_path}")
        latest = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(latest["state_dict"])
        optimizer.load_state_dict(latest["optimizer_state_dict"])
        start_epoch = int(latest["epoch"])
        best_loss = float(latest["best_validation_loss"])
        stale_epochs = int(latest["stale_epochs"])
        print(f"Resuming after epoch {start_epoch}")
    for epoch in range(start_epoch, args.epochs):
        model.train(); random.shuffle(splits["train"]); train_loss = 0.0; n_tokens = 0
        for start in range(0, len(splits["train"]), args.batch_size):
            batch = splits["train"][start:start + args.batch_size]
            x, y, lengths = collate_documents(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths)
            loss = criterion(logits.reshape(-1, len(LABELS)), y.reshape(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            valid_tokens = int(lengths.sum())
            train_loss += float(loss) * valid_tokens; n_tokens += valid_tokens
        val_loss, val_f1 = evaluate(model, splits["validation"], device, args.batch_size)
        record = {"epoch": epoch + 1, "train_loss": train_loss / max(1, n_tokens), "validation_loss": val_loss, "validation_field_metrics": val_f1}
        with history_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        print(f"epoch {epoch + 1}/{args.epochs}: train_loss={record['train_loss']:.4f}, validation_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss; stale_epochs = 0
            torch.save({"state_dict": model.state_dict(), "labels": LABELS, "feature_size": 2048 + 5, "hidden_size": 96, "seed": args.seed}, args.output_dir / "best.pt")
        else:
            stale_epochs += 1
        latest = {
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch + 1,
            "best_validation_loss": best_loss,
            "stale_epochs": stale_epochs,
            "seed": args.seed,
        }
        temporary_checkpoint = args.output_dir / "last.pt.tmp"
        torch.save(latest, temporary_checkpoint)
        temporary_checkpoint.replace(args.output_dir / "last.pt")
        if stale_epochs >= 5:
            break
    checkpoint = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, test_metrics = evaluate(model, splits["test"], device, args.batch_size)
    report = {"test_loss": test_loss, "field_token_metrics": test_metrics, "exact_field_metrics": exact_field_metrics(model, splits["test"], device, args.batch_size), "test_documents": len(splits["test"])}
    (args.output_dir / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Training complete. Checkpoint and metrics saved in {args.output_dir}.")


if __name__ == "__main__":
    main()
