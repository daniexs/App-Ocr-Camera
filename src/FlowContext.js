import { createContext, useContext, useMemo, useState } from 'react';
import { Alert } from 'react-native';

// Aktifkan kembali setelah endpoint server siap.
const API_ENABLED = false;
const API_BASE_URL = API_ENABLED ? process.env.EXPO_PUBLIC_API_BASE_URL || '' : '';
export const FIELDS = [
  { key: 'nik', label: 'NIK', placeholder: 'Masukkan 16 digit NIK', keyboardType: 'number-pad', maxLength: 16 },
  { key: 'nama', label: 'Nama lengkap', placeholder: 'Contoh: Perma Dani' },
  { key: 'tempatLahir', label: 'Tempat lahir', placeholder: 'Kota/kabupaten' },
  { key: 'tanggalLahir', label: 'Tanggal lahir', placeholder: 'DD-MM-YYYY' },
  { key: 'jenisKelamin', label: 'Jenis kelamin', placeholder: 'PEREMPUAN / LAKI-LAKI' },
  { key: 'provinsi', label: 'Provinsi', placeholder: 'Nama provinsi' },
  { key: 'kabKota', label: 'Kab/Kota', placeholder: 'Nama kabupaten atau kota' },
  { key: 'alamat', label: 'Alamat', placeholder: 'Nama jalan dan nomor', multiline: true },
  { key: 'rtRw', label: 'RT / RW', placeholder: '001 / 002' },
  { key: 'kelurahan', label: 'Kelurahan / Desa', placeholder: 'Contoh: Blitar Tengah' },
  { key: 'kecamatan', label: 'Kecamatan', placeholder: 'Nama kecamatan' },
];
const emptyForm = () => Object.fromEntries(FIELDS.map(({ key }) => [key, '']));
const FlowContext = createContext(null);

export function FlowProvider({ children }) {
  const [documentType, setDocumentType] = useState('KTP');
  const [photo, setPhoto] = useState(null);
  const [previewPhoto, setPreviewPhoto] = useState(null);
  const [form, setForm] = useState(emptyForm);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [recognizedText, setRecognizedText] = useState('');

  const applyScanResult = ({ photoUri, previewUri, fields, rawText, warning }) => {
    setPhoto(photoUri);
    setPreviewPhoto(previewUri || photoUri);
    setRecognizedText(rawText);
    setForm((current) => ({ ...current, ...fields }));
    const filled = Object.values(fields).filter(Boolean).length;
    setMessage(`${filled} kolom dibaca dari beberapa scan. Periksa hasilnya sebelum digunakan.${warning ? ` ${warning}` : ''}`);
  };

  const submit = async (onSuccess) => {
    if (!form.nik || form.nik.length !== 16) {
      Alert.alert('Periksa NIK', 'NIK harus berisi 16 digit.');
      return;
    }
    if (!API_ENABLED) {
      Alert.alert('Mode uji tanpa API', 'Pengiriman data dinonaktifkan sementara. Foto dan formulir tetap bisa diuji di aplikasi.');
      return;
    }
    if (!API_BASE_URL) {
      Alert.alert('API belum diatur', 'Tambahkan EXPO_PUBLIC_API_BASE_URL di file .env.');
      return;
    }
    setBusy(true);
    try {
      const body = new FormData();
      body.append('documentType', documentType);
      body.append('data', JSON.stringify(form));
      if (photo) body.append('image', { uri: photo, name: 'ktp.jpg', type: 'image/jpeg' });
      const response = await fetch(`${API_BASE_URL}/api/applications`, { method: 'POST', body });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(result.message || `Server merespons ${response.status}`);
      Alert.alert('Data terkirim', 'Data dokumen berhasil dikirim ke server.', [{ text: 'Selesai', onPress: onSuccess }]);
    } catch (error) {
      Alert.alert('Gagal mengirim', error.message || 'Periksa koneksi dan coba lagi.');
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    setForm(emptyForm()); setPhoto(null); setPreviewPhoto(null); setMessage(''); setRecognizedText(''); setDocumentType('KTP');
  };
  const value = useMemo(() => ({ documentType, setDocumentType, photo, previewPhoto, form, setForm, busy, message, recognizedText, applyScanResult, submit, reset }), [documentType, photo, previewPhoto, form, busy, message, recognizedText]);
  return <FlowContext.Provider value={value}>{children}</FlowContext.Provider>;
}

export function useFlow() {
  const value = useContext(FlowContext);
  if (!value) throw new Error('useFlow must be used within FlowProvider');
  return value;
}
