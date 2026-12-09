# Indonesian KTP Donut training pipeline

Satu notebook Colab untuk fine-tuning OCR-free Donut dari gambar KTP ke JSON. Aplikasi Expo dan kode produksi tidak menjadi bagian dari proyek ini.

## Dataset dan model

- Dataset: [cloverx-id/indonesian-id-card-dummy](https://huggingface.co/datasets/cloverx-id/indonesian-id-card-dummy), revision `872d9996ef00c205457b5745e74ca74646eb017f`, lisensi CC BY 4.0.
- Model dasar: [naver-clova-ix/donut-base](https://huggingface.co/naver-clova-ix/donut-base), lisensi MIT. Checkpoint ini pretrained-only dan ditujukan untuk fine-tuning. Donut memproses gambar langsung tanpa OCR eksternal.
- Metadata audit terdahulu: `flat` 12 shard / 12,450,147,842 byte; `augmented` 55 shard / 22,539,983,349 byte. Dataset card/viewer menunjukkan 24.000 flat dan 108.804 augmented. Pemeriksaan seluruh image/annotation, duplikasi, dan kebocoran belum dilakukan. Temuan awal berada di [dataset_audit.md](reports/dataset_audit.md).
- Contoh baris yang diperiksa sebelumnya menunjukkan `annotations_json.text_fields` berisi teks semantik dan bbox pixel. Notebook membaca contoh aktual lagi sebelum konversi; format ini tidak dianggap setara dengan JSON final tanpa validasi.

## Menjalankan di Colab

1. Push folder `ai_model_training` ke branch `aiDev`, buka `notebooks/KTP_AI_Colab.ipynb` di Colab, dan pilih runtime GPU.
2. Jalankan cell dari atas sampai bawah dalam sesi yang sama. Notebook meminta URL HTTPS repository (tanpa token) bila source belum ada, memasang dependency tanpa mengganti PyTorch CUDA Colab, lalu mount Drive.
3. Default `RUN_MODE = "QUICK_TEST"` mengambil maksimal 64 row dari config `flat` melalui Dataset Viewer, membatasi byte gambar preview, memeriksa schema/anotasi/bbox, menampilkan gambar+JSON, membuat schema dan split, lalu mencoba satu epoch.
4. Untuk full fine-tuning, set `RUN_MODE = "FULL_TRAIN"`. Preflight mensyaratkan ruang lokal konservatif (ukuran Parquet flat x2 + 8 GiB). Loader menggunakan cache Drive agar unduhan dapat dilanjutkan. Full flat mencakup sekitar 24.000 row. Pastikan kuota Drive/Colab cukup.
5. `EXPORT_ONLY` melewati data dan training lalu memakai checkpoint pada `ktp-ai-output/checkpoints/best`. Sumber checkpoint dapat diubah di konfigurasi notebook.

Jika inspeksi gagal, cell akan berhenti. Field tidak terpetakan dicatat, nilainya tidak dipaksakan. Kolom keluaran adalah string atau `null`; NIK dan RT/RW tidak dikonversi menjadi angka. Pemisahan tempat/tanggal lahir hanya terjadi jika tanggal eksplisit cocok pola. Split mencoba mengelompokkan NIK identik dan hash gambar yang sama agar dokumen tidak lintas split.

## Hasil dan keterbatasan

Drive output berada di `MyDrive/ktp-ai-output/` dengan folder model, processor, schema, evaluation, android, reports, checkpoints, logs, dan cache. Training menyimpan checkpoint epoch/resume dan best model. Metrik mencakup keberhasilan parse JSON, exact field, precision/recall/F1, exact dokumen, NIK, tanggal lahir, serta CER.

Ekspor Donut ke ONNX untuk decoder autoregresif dan KV cache belum dianggap berhasil hanya karena graph bisa dibuat. Kandidat gagal atau belum teruji akan dicatat di `reports/onnx_export_status.json`; notebook tidak mempromosikannya sebagai artefak Android siap deploy. Integrasi offline Android/Expo memerlukan tokenizer, preprocessing gambar, loop decoder dan postprocessing JSON yang sama serta parity di perangkat target. Tidak ada model yang dilatih atau metrik hasil yang diklaim dari pengembangan ini.

Ukuran citra Donut, batas token, pola tanggal dataset, kompatibilitas Optimum, penggunaan kuota Colab, serta pemisahan dokumen harus divalidasi dengan runtime aktual. `QUICK_TEST` adalah pemeriksaan pipeline, bukan bukti kualitas produksi. Dataset sintetis dummy juga tidak membuktikan akurasi pada KTP nyata.

Paket utama diatur melalui `requirements.txt`; Colab menggunakan `requirements-colab.txt` agar PyTorch CUDA yang sudah disediakan runtime tidak terganti. `scripts/build_notebooks.py` membangun satu notebook gabungan.

### Jika tokenizer gagal dengan Protobuf `VersionError`

Dependency mengunci `sentencepiece==0.2.2`. SentencePiece 0.2.3 membawa protobuf bindings yang dibuat untuk runtime protobuf lebih baru dan bertabrakan dengan protobuf 6.x pada sebagian image Colab. Setelah memperbarui notebook/dependency, **restart runtime**, lalu jalankan notebook dari cell pertama agar versi pin diterapkan sebelum `DonutProcessor` diimpor. Cell setup juga memeriksa import protobuf SentencePiece dan menghentikan proses dengan pesan jika versinya belum cocok.
