"""Generate the documented Colab workflow notebooks from versioned templates."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.strip().splitlines(keepends=True)}


def notebook(title: str, cells: list[dict]) -> dict:
    return {
        "cells": [markdown(f"# {title}\n\nNotebook ini bagian dari workflow Colab. Jalankan dari atas ke bawah; jangan jalankan tahap yang meminta data/checkpoint sampai prasyarat tersedia.")] + cells,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    env = [
        markdown("## Source, dependency, GPU, dan Google Drive\n\nNotebook tidak meminta atau menyimpan credential. Clone repo public dengan URL HTTPS. Untuk repo private, lakukan clone melalui sesi Colab yang sudah Anda autentikasi; jangan menaruh token pada URL atau cell."),
        code('''from pathlib import Path
import os, subprocess, sys

SOURCE_BRANCH = "aiDev"
project_root = Path("/content/ai_model_training")
if not project_root.exists():
    repo_root = Path("/content/ktp-repo")
    if not repo_root.exists():
        repo_url = input("HTTPS GitHub URL repo (tanpa token): ").strip()
        if not repo_url.startswith("https://github.com/"):
            raise ValueError("Gunakan URL HTTPS GitHub; jangan masukkan credential ke notebook.")
        subprocess.run(["git", "clone", "--depth", "1", "--branch", SOURCE_BRANCH, repo_url, str(repo_root)], check=True)
    project_root = repo_root / "ai_model_training"
if not project_root.is_dir():
    raise FileNotFoundError(f"Folder source tidak ditemukan: {project_root}")
os.chdir(project_root)
print("Project:", project_root)

subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements-colab.txt"], check=True)
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))'''),
        markdown("### Drive hanya untuk checkpoint dan laporan\n\nDataset cache/preprocessing berada di `/content` (VM lokal Colab). Jangan baca ribuan file dataset langsung dari Drive."),
        code('''from google.colab import drive
drive.mount("/content/drive")

work_dir = Path("/content/ktp_ai_work")
drive_root = Path("/content/drive/MyDrive/KTP_AI")
run_dir = drive_root / "runs/ktp_token_classifier_v0_1_0"
checkpoint_dir = run_dir / "checkpoints"
for directory in [work_dir, work_dir / "hf_cache", checkpoint_dir, run_dir / "exports", drive_root / "reports", run_dir / "logs"]:
    directory.mkdir(parents=True, exist_ok=True)
print("Temporary work:", work_dir)
print("Persistent Drive output:", drive_root)'''),
    ]

    audit = [
        markdown("## Audit metadata, tanpa mengunduh record atau gambar\n\nScript memeriksa info repository, config/split, serta metadata shard Parquet. API Hugging Face dapat rate-limit; audit menyimpan error metadata bila terjadi dan tidak mengambil data row."),
        code('''import subprocess, sys
subprocess.run([sys.executable, "scripts/audit_dataset.py", "--output", str(drive_root / "reports/hf_dataset_audit.json")], check=True)
import json
report = json.loads((drive_root / "reports/hf_dataset_audit.json").read_text())
print(json.dumps({k: report[k] for k in ["primary_repo", "revision", "license", "configs_and_splits", "parquet_by_config", "metadata_api_errors", "dataset_rows_downloaded", "image_files_downloaded"]}, indent=2))'''),
        markdown("Dataset card dan ringkasan audit ada di `reports/dataset_audit.md`. Audit repository bukan pemeriksaan konsistensi semua gambar/anotasi."),
    ]

    prepare = [
        markdown("## Prasyarat\n\nDataset parser dan OCR/ground-truth alignment adalah tahap berikutnya. Notebook ini tidak mengunduh dataset otomatis. Setelah pipeline alignment menghasilkan JSONL BIO lokal, validasi lalu buat split berdasarkan document ID."),
        code('''from pathlib import Path
annotation_path = Path("datasets/annotations/ktp_tokens.jsonl")
if not annotation_path.is_file():
    print("Belum ada anotasi token BIO. Tahap dataset preparation belum dapat dijalankan; tidak ada data yang diunduh.")
else:
    subprocess.run([sys.executable, "scripts/prepare_dataset.py", "--annotations", str(annotation_path), "--output-dir", str(work_dir / "splits")], check=True)
    print("Split lokal Colab tersimpan di", work_dir / "splits")'''),
    ]

    baseline = [
        markdown("## Rule-based baseline\n\nBaseline rule-based menerima teks OCR, bbox pixel XYXY, dan confidence. Evaluasi komparatif baru dijalankan setelah OCR alignment menghasilkan token input dan ground-truth split yang sama. Tidak ada contoh atau metrik hasil yang dibuat otomatis."),
        code('''from pathlib import Path
sample_path = Path("datasets/annotations/ocr_aligned_test.jsonl")
if not sample_path.is_file():
    print("Menunggu output alignment/OCR test dari tahap dataset pipeline. Baseline belum dijalankan.")
else:
    print("Input tersedia:", sample_path, "; evaluator baseline disiapkan pada tahap dataset pipeline berikutnya.")'''),
    ]

    train = [
        markdown("## Training dan resume\n\nTraining tidak otomatis dimulai saat notebook dibuka. Pastikan anotasi dan split tervalidasi. Checkpoint `last.pt` dan log tersimpan per epoch di Drive; `--resume` melanjutkan sampai total epoch yang diminta."),
        code('''from pathlib import Path
annotation_path = Path("datasets/annotations/ktp_tokens.jsonl")
split_dir = work_dir / "splits"
checkpoint_dir = run_dir / "checkpoints"
if not all((split_dir / f"{name}.jsonl").is_file() for name in ["train", "validation", "test"]):
    print("Split belum tersedia. Jalankan notebook 03 setelah tahap alignment selesai.")
else:
    command = [sys.executable, "scripts/train.py", "--annotations", str(annotation_path), "--output-dir", str(checkpoint_dir), "--epochs", "30"]
    if (checkpoint_dir / "last.pt").is_file():
        command.append("--resume")
    subprocess.run(command, check=True)'''),
    ]

    evaluate = [
        markdown("## Laporan evaluasi\n\nGunakan test split sekali untuk laporan akhir. Jangan memilih hyperparameter dari test set."),
        code('''metrics_path = checkpoint_dir / "test_metrics.json"
if not metrics_path.is_file():
    print("Belum ada metrik test; training/evaluation belum dijalankan.")
else:
    metrics = json.loads(metrics_path.read_text())
    print(json.dumps(metrics, indent=2))'''),
    ]

    export = [
        markdown("## ONNX export\n\nEkspor hanya dapat dilakukan setelah checkpoint terlatih tersedia. Skrip akan membandingkan output PyTorch dan ONNX Runtime. Keberhasilan validasi teknis belum berarti model siap deploy."),
        code('''best_checkpoint = checkpoint_dir / "best.pt"
if not best_checkpoint.is_file():
    print("Checkpoint best.pt belum tersedia; tidak ada ekspor yang dilakukan.")
else:
    subprocess.run([sys.executable, "scripts/export_onnx.py", "--checkpoint", str(best_checkpoint), "--output", str(run_dir / "exports/ktp_token_classifier.onnx")], check=True)'''),
    ]

    shared_setup = code('''from pathlib import Path
import json, os, subprocess, sys

SOURCE_BRANCH = "aiDev"
project_root = Path("/content/ai_model_training")
if not project_root.exists():
    repo_root = Path("/content/ktp-repo")
    if not repo_root.exists():
        repo_url = input("HTTPS GitHub URL repo (tanpa token): ").strip()
        if not repo_url.startswith("https://github.com/"):
            raise ValueError("Gunakan URL HTTPS GitHub; jangan masukkan credential ke notebook.")
        subprocess.run(["git", "clone", "--depth", "1", "--branch", SOURCE_BRANCH, repo_url, str(repo_root)], check=True)
    project_root = repo_root / "ai_model_training"
os.chdir(project_root)
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements-colab.txt"], check=True)

from google.colab import drive
drive.mount("/content/drive")
work_dir = Path("/content/ktp_ai_work")
drive_root = Path("/content/drive/MyDrive/KTP_AI")
run_dir = drive_root / "runs/ktp_token_classifier_v0_1_0"
checkpoint_dir = run_dir / "checkpoints"
for directory in [work_dir, work_dir / "hf_cache", checkpoint_dir, run_dir / "exports", drive_root / "reports", run_dir / "logs"]:
    directory.mkdir(parents=True, exist_ok=True)
import torch
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))''')
    for cells in (audit, prepare, baseline, train, evaluate, export):
        cells.insert(0, shared_setup)

    contents = {
        "01_environment_setup.ipynb": notebook("Environment setup", env),
        "02_dataset_audit.ipynb": notebook("Hugging Face dataset audit", audit),
        "03_dataset_preparation.ipynb": notebook("Dataset preparation", prepare),
        "04_baseline_training.ipynb": notebook("Rule-based baseline", baseline),
        "05_custom_model_training.ipynb": notebook("Custom model training", train),
        "06_model_evaluation.ipynb": notebook("Model evaluation", evaluate),
        "07_export_onnx.ipynb": notebook("ONNX export", export),
    }
    for filename, value in contents.items():
        (NOTEBOOKS / filename).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated {len(contents)} Colab notebooks in {NOTEBOOKS}")


if __name__ == "__main__":
    main()
