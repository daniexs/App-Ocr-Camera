# Specialized Indonesian KTP AI

Workspace training Python untuk document understanding KTP. Source dikembangkan di VS Code, training direncanakan berjalan di Google Colab GPU, dan artefak final ditargetkan ONNX Runtime Android. Aplikasi Expo, OCR Android, dan backend tidak diubah.

## Status pekerjaan

Tahap 1 (audit/reset) dan tahap 2 (infrastruktur Colab) sudah disiapkan. Tidak ada full dataset download atau training yang dijalankan. Notebook dataset/model sesudah audit memiliki pemeriksaan prasyarat dan tidak mengarang output bila alignment, split, atau checkpoint belum tersedia.

Ground truth baru dari Hugging Face bersifat field-level: teks field dan kotak pixel. Itu belum merupakan urutan token OCR ML Kit dengan label BIO. Parser/alignment serta training yang realistis masih harus diselesaikan pada tahap berikutnya sebelum notebook 03–07 dapat menghasilkan hasil model.

## Dataset yang diaudit

- Primary: [cloverx-id/indonesian-id-card-dummy](https://huggingface.co/datasets/cloverx-id/indonesian-id-card-dummy).
- Original: [cloverxion/KTP-INDONESIA-INDONESIAN-ID-CARD-DUMMY-24K](https://huggingface.co/datasets/cloverxion/KTP-INDONESIA-INDONESIAN-ID-CARD-DUMMY-24K), disebut dataset card sebagai versi original dari primary. Jangan ambil keduanya.
- Lisensi pada card: CC-BY-4.0; cantumkan atribusi dataset.
- Config yang terlihat di metadata: `flat` dan `augmented`, masing-masing split `train`.
- Viewer/card mencatat 24.000 flat dan 108.804 augmented. Metadata Parquet mencatat 12 shard / 12.450.147.842 byte untuk flat dan 55 shard / 22.539.983.349 byte untuk augmented.
- Flat record memiliki gambar dan `annotations_json`; isinya teks semantik per field serta bounding box `[xmin, ymin, xmax, ymax]`. Belum ada token BIO.

Rincian, sumber angka, batas audit, dan risiko data ada di [dataset audit report](reports/dataset_audit.md). Audit ini metadata-only; konsistensi semua image/annotation, missing files, dan duplikasi belum diperiksa satu per satu. Hard negatives pada subset augmented tidak masuk field extraction awal.

Folder `Generated E-ktp/` dari workspace lama dipertahankan lokal, tetapi tidak lagi menjadi input aktif. Isinya di-ignore Git. Kode training baru tidak bergantung pada format Kaggle/YOLO.

## Colab

Push source dari VS Code ke GitHub, lalu buka notebook dari folder `notebooks/` di Google Colab. Pilih runtime GPU sebelum menjalankan environment setup. Notebook 01 akan meminta URL HTTPS repo jika source belum ada di runtime. Jangan menaruh token GitHub di notebook atau URL clone. Untuk repo private, clone melalui sesi Colab yang sudah Anda autentikasi.

Untuk mengunggah proyek AI ke branch `aiDev` dari terminal VS Code:

```powershell
git switch aiDev
git add ai_model_training
git commit -m "Prepare KTP AI Colab workflow"
git push -u origin aiDev
```

Pastikan branch lokal `aiDev` sudah ada dan aktif sebelum menjalankan perintah tersebut.

Buka `01_environment_setup.ipynb` pada branch `aiDev` di GitHub lalu pilih **Open in Colab**, atau buka notebook melalui Colab. Jika source perlu di-clone, notebook mengambil branch `aiDev`. Saat diminta, masukkan URL HTTPS repository tanpa token.

Jalankan `01_environment_setup.ipynb`, lalu `02_dataset_audit.ipynb`. Setup memasang paket Python tanpa mengganti PyTorch CUDA bawaan Colab, memeriksa GPU, memasang Google Drive, dan menyiapkan storage. Cache dan preprocessing dataset direncanakan di `/content/ktp_ai_work`; checkpoint, log, laporan, dan model ekspor berada di `MyDrive/KTP_AI/`.

Notebook yang tersedia:

1. `01_environment_setup.ipynb` - source GitHub, dependensi, GPU, Drive.
2. `02_dataset_audit.ipynb` - metadata repository dan shard tanpa mengunduh row/gambar.
3. `03_dataset_preparation.ipynb` - menunggu implementasi tahap alignment.
4. `04_baseline_training.ipynb` - menunggu OCR-aligned test data dan evaluator baseline.
5. `05_custom_model_training.ipynb` - gated sampai anotasi/split tersedia; menyimpan dan resume checkpoint di Drive.
6. `06_model_evaluation.ipynb` - membaca laporan test tanpa memilih hyperparameter dari test set.
7. `07_export_onnx.ipynb` - gated sampai checkpoint tersedia, lalu membandingkan output runtime.

Notebook 03–07 sudah dibuat sebagai alur bertahap dan akan berhenti/menampilkan prasyarat bila data atau checkpoint belum ada. Saat tahap alignment sudah tersedia, alur targetnya:

1. Dataset preparation menghasilkan anotasi token BIO tervalidasi dan split dokumen.
2. Baseline rule-based dan model menggunakan split yang sama.
3. Training menyimpan checkpoint per epoch ke Drive dan bisa resume dari `last.pt`.
4. Evaluation membaca test split yang tidak dipakai untuk memilih hyperparameter.
5. ONNX export memerlukan checkpoint dan harus lolos pemeriksaan graph serta perbandingan PyTorch/ONNX Runtime.

Untuk mengambil artefak ke VS Code, unduh folder `KTP_AI/exports` dan laporan dari Google Drive. Jangan commit dataset, checkpoint, atau ekspor model ke GitHub.

## Konfigurasi dan source

- `config/dataset.yaml`: Hugging Face repository, subset, ukuran metadata, schema, dan lokasi Colab.
- `config/model.yaml`: input feature, label BIO, dan arsitektur ringan.
- `config/training.yaml`: seed, optimisasi, checkpoint, dan metrik.
- `requirements.txt`: paket data, Hugging Face, evaluasi, dan ONNX.
- `requirements-colab.txt`: dependency Colab; PyTorch disediakan runtime GPU.
- `scripts/audit_dataset.py`: audit repository/split/shard metadata tanpa mengambil row atau image.
- `scripts/build_notebooks.py`: membuat ulang tujuh notebook dari template.
- `src/`: komponen Python yang masih reusable dari implementasi sebelumnya; alignment masih merupakan pekerjaan lanjutan.

Dataset, cache, anotasi kerja, split, checkpoint, ekspor, dan log lokal di-ignore oleh Git. Laporan metadata audit yang tidak berisi record identitas tetap disimpan di repository.

## Yang belum dilakukan

- Tidak ada data dataset yang diunduh.
- Tidak ada OCR-to-ground-truth alignment atau anotasi BIO yang dibuat.
- Tidak ada model yang dilatih dan tidak ada metrik akurasi yang diklaim.
- Belum ada klaim ONNX atau Android siap deploy.
- Tahap berikutnya adalah implementasi loader/alignment yang memakai flat field annotations lalu membandingkannya dengan output OCR yang realistis, sebelum training.
