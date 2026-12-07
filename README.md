# App OCR Camera

Aplikasi Expo SDK 58 untuk membaca teks KTP atau Kartu Keluarga secara lokal di perangkat, meninjau dan mengoreksi hasilnya. OCR memakai Apple Vision di iOS dan ML Kit di Android. Alur layar menggunakan Expo Router Stack: pilih dokumen → kamera → periksa data.

## Menjalankan

1. Pasang dependensi dengan `npm install`.
2. Buat development build: `npx expo run:android --device` atau `npx expo run:ios --device`.
3. Jalankan `npx expo start --dev-client` dan buka di development build (bukan Expo Go).

Expo Go tidak mendukung modul native OCR. Di Android, model OCR ML Kit mungkin perlu diunduh sekali melalui Google Play services; foto dan teksnya diproses di perangkat dan tidak dikirim ke API aplikasi. Pengiriman ke API masih dinonaktifkan lewat `API_ENABLED = false` di `src/FlowContext.js`.

## API pengajuan (belum aktif)

Saat server siap, isi `EXPO_PUBLIC_API_BASE_URL` di `.env` dan ubah `API_ENABLED` menjadi `true`. Aplikasi mengirim formulir beserta foto ke `POST /api/applications`.

Nama properti data mengikuti key formulir di `src/FlowContext.js`: `nik`, `nama`, `tempatLahir`, `tanggalLahir`, `jenisKelamin`, `alamat`, `rtRw`, `kelurahan`, `kecamatan`, `agama`, `statusPerkawinan`, `pekerjaan`, dan `kewarganegaraan`.
