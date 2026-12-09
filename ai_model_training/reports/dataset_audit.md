# Hugging Face dataset audit

Audit dilakukan dari dataset card, Hugging Face Dataset Viewer, metadata split, daftar shard Parquet, dan preview record melalui datasets-server. Preview dibaca hanya untuk memastikan schema; tidak disimpan. Tidak ada gambar, archive, atau full dataset yang diunduh.

## Repository dan lisensi

- Primary: [cloverx-id/indonesian-id-card-dummy](https://huggingface.co/datasets/cloverx-id/indonesian-id-card-dummy).
- Original: [cloverxion/KTP-INDONESIA-INDONESIAN-ID-CARD-DUMMY-24K](https://huggingface.co/datasets/cloverxion/KTP-INDONESIA-INDONESIAN-ID-CARD-DUMMY-24K). Dataset card menyebut primary sebagai versi baru/duplikat; jangan mengunduh keduanya.
- Lisensi pada kedua card: CC-BY-4.0. Simpan atribusi Silver Moon (cloverxion) dan Earl Pan (thirdprince-id) bersama artefak yang menggunakan data.

## Konfigurasi dan ukuran yang terverifikasi

Metadata Hugging Face menunjukkan dua konfigurasi, masing-masing dengan split `train`:

| Config | Jumlah yang dinyatakan | Shard Parquet | Ukuran Parquet metadata |
|---|---:|---:|---:|
| `flat` | 24.000 | 12 | 12.450.147.842 byte |
| `augmented` | 108.804 | 55 | 22.539.983.349 byte |

Dataset card menjelaskan `flat` sebagai gambar PNG dan komposisi `augmented` sebagai JPEG: 72.000 kartu perspektif, 12.804 hard negatives, dan 24.000 kartu flat. Nilai row count berasal dari Dataset Viewer/card; jumlah shard dan ukuran berasal dari metadata endpoint Parquet. Tidak ada validasi per gambar terhadap setiap row.

Ukuran tersebut adalah shard Parquet hasil konversi di primary repository, bukan ukuran archive tar asli di repository original (card menyebut 12,4 GB flat dan 21,8 GB augmented). Kedua jenis ukuran tidak dibandingkan sebagai satu ukuran penyimpanan.

Untuk field extraction tahap awal, gunakan hanya `flat`. Jangan campurkan hard negatives ke training field extraction. Gunakan data perspective-augmented kelak sebagai eksperimen robustness terpisah setelah pipeline alignment dan audit negatif tersedia.

## Bentuk record dan anotasi

Viewer menampilkan kolom gambar, nama file, dimensi, field teks yang diratakan, card bounding box, dan `annotations_json`. Field teks mencakup NIK, nama, tempat/tanggal lahir, jenis kelamin, golongan darah, alamat, RT/RW, kelurahan, kecamatan, agama, status perkawinan, pekerjaan, kewarganegaraan, masa berlaku, provinsi, kota, kota/tanggal penerbitan.

Contoh record menunjukkan `annotations_json.text_fields` berisi teks per field dan bounding box `[xmin, ymin, xmax, ymax]` dalam pixel. Pemeriksaan langsung pada tiga row `flat` mengonfirmasi key anotasi aktual seperti `Provinsi_Header`, `Kota_Header`, `NIK_Value`, `Nama_Value`, `TTL_Value`, `Gender_Value`, `GolDarah_Value`, `Alamat_Value`, `RT_RW_Value`, `Kel_Desa_Value`, `Kecamatan_Value`, `Agama_Value`, `Status_Value`, `Pekerjaan_Value`, `WNI_Value`, dan `Berlaku_Value`. Prefix header tercetak di teks provinsi/kabupaten; `TTL_Value` menggabungkan tempat dan tanggal lahir. Key seperti `Penerbitan_Kota_Value` dan `Penerbitan_Tanggal_Value` adalah field tambahan. Area foto/tanda tangan juga muncul sebagai anotasi tanpa teks dan tidak menjadi field JSON.

JSON asli/versi lama juga mendokumentasikan polygon `bounding_box_3d` serta kotak tight. Record contoh memiliki annotations untuk field tetapi tidak memberikan sequence OCR token BIO. Jadi ground truth ini belum dapat langsung dianggap sebagai label BIO hasil Google ML Kit.

## Konsistensi dan risiko

- Record sampel `flat` memiliki dimensi gambar dan anotasi JSON; field text dan bounding box tersedia.
- Missing annotation, duplicate image, dan image-to-annotation consistency untuk seluruh data **belum diverifikasi**, karena audit ini tidak mengunduh/men-scan semua gambar.
- Dataset card mengklaim nilai identitas sintetis. Card juga menyebut hard negatives dari sumber pihak ketiga dan kemungkinan kecil masih mengandung kartu/dokumen yang dapat dikenali. Itu alasan tambahan untuk tidak memakai `augmented` pada field extraction awal.
- Alignment antara teks ground truth dan Google ML Kit masih harus dibangun serta diukur. Jangan membuat label untuk token yang tidak dapat dipasangkan dengan yakin.
- Layout-flat dan data sintetis dapat menimbulkan perbedaan domain terhadap foto KTP kamera. Evaluasi foto nyata yang berizin tetap diperlukan sebelum deploy.

## Legacy workspace

Workspace lokal sebelumnya memuat folder `Generated E-ktp/` dengan 100 PNG, 100 label YOLO, dan 19 kelas. Label tersebut adalah bounding box, bukan field text ground truth. Folder lokal dipertahankan, di-ignore Git, dan tidak menjadi sumber aktif untuk konfigurasi baru.

## Batasan audit

Ini metadata audit, bukan pemeriksaan visual/manual 24.000 record. Dataset masih belum diunduh dan belum ada metrik training. Notebook audit dapat memperbarui inventaris metadata di Colab tanpa mengunduh isi gambar.
