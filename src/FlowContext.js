import { createContext, useContext, useMemo, useState } from 'react';
import { Alert } from 'react-native';
import { getVisionAvailability, prepareVision, recognizeText } from 'expo-ai-kit';
import addressData from '../dataAddres.json';

// Aktifkan kembali setelah endpoint server siap.
const API_ENABLED = false;
const API_BASE_URL = API_ENABLED ? process.env.EXPO_PUBLIC_API_BASE_URL || '' : '';
const FIELDS = [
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
const normalizeOcrText = (value) => String(value || '').trim().toLocaleUpperCase('id-ID');
const displayText = (value) => String(value || '').trim().toLocaleLowerCase('id-ID').replace(/(^|[\s'-])([\p{L}])/gu, (_, separator, letter) => `${separator}${letter.toLocaleUpperCase('id-ID')}`);
const STATIC_GENDER_VALUES = ['PEREMPUAN', 'LAKI-LAKI'];

function editDistance(left, right) {
  const previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let row = 1; row <= left.length; row += 1) {
    let diagonal = previous[0];
    previous[0] = row;
    for (let column = 1; column <= right.length; column += 1) {
      const above = previous[column];
      previous[column] = Math.min(previous[column] + 1, previous[column - 1] + 1, diagonal + (left[row - 1] === right[column - 1] ? 0 : 1));
      diagonal = above;
    }
  }
  return previous[right.length];
}

function matchStaticValue(text, options, maxDistance = 2) {
  const optionKeys = options.map((value) => ({ value, key: value.replace(/[^A-Z0-9]/gi, '').toUpperCase() }));
  const words = normalizeOcrText(text).match(/[A-Z0-9]+/g) || [];
  let best = null;
  for (const word of words) {
    const key = word.replace(/[^A-Z0-9]/g, '');
    for (const option of optionKeys) {
      if (Math.abs(key.length - option.key.length) > maxDistance) continue;
      const distance = editDistance(key, option.key);
      if (distance <= maxDistance && (!best || distance < best.distance)) best = { value: option.value, distance };
    }
  }
  return best?.value || '';
}

function filterUppercaseWordsAndNumbers(text) {
  return String(text || '')
    .split(/\r?\n/)
    .map((line) => line.split(/\s+/).flatMap((token) => {
      const letters = token.match(/[\p{L}]/gu) || [];
      if (letters.length === 0) return /\d/.test(token) ? [token] : [];
      const uppercaseWords = token.match(/[\p{Lu}]{2,}/gu) || [];
      const numbers = token.match(/\d+/g) || [];
      return [...uppercaseWords, ...numbers];
    }).join(' '))
    .filter(Boolean)
    .join('\n');
}

function normalizeAddress(value) {
  return normalizeOcrText(value).replace(/^(?:PROVINSI|KABUPATEN(?: ADMINISTRASI)?|KOTA(?: ADMINISTRASI)?|KECAMATAN|KELURAHAN|KEL|DESA)\s*/, '').replace(/[^A-Z0-9]/g, '');
}

function closestRegion(value, candidates) {
  const input = normalizeAddress(value);
  if (!input) return null;
  let best = null;
  let tied = false;
  for (const candidate of candidates) {
    const names = [candidate.value, candidate.name, ...(candidate.aliases || [])].filter(Boolean);
    for (const name of names) {
      const normalized = normalizeAddress(name);
      if (!normalized) continue;
      const distance = editDistance(input, normalized);
      const maxDistance = Math.min(3, Math.max(1, Math.floor(normalized.length * 0.18)));
      if (distance > maxDistance) continue;
      if (!best || distance < best.distance) {
        best = { candidate, distance };
        tied = false;
      } else if (distance === best.distance && candidate.id !== best.candidate.id) {
        tied = true;
      }
    }
  }
  return best && !tied ? best : null;
}

function consumeMatchedRegion(lines, labelPattern, candidates, restrictCandidates, allowUnlabeled = false) {
  let best = null;
  for (let index = 0; index < lines.length; index += 1) {
    const match = lines[index].match(labelPattern);
    if (!match) continue;
    let value = (match[1] || '').trim();
    const indices = [index];
    if (!value && lines[index + 1] && !labelPattern.test(lines[index + 1])) {
      value = lines[index + 1].trim();
      indices.push(index + 1);
    }
    const scopedCandidates = restrictCandidates ? restrictCandidates(match[0], candidates) : candidates;
    const matchResult = closestRegion(value, scopedCandidates);
    if (matchResult && (!best || matchResult.distance < best.distance)) best = { ...matchResult, indices };
  }
  if (!best && allowUnlabeled) {
    for (let index = 0; index < lines.length; index += 1) {
      if (!lines[index] || labelPattern.test(lines[index])) continue;
      const matchResult = closestRegion(lines[index], candidates);
      if (matchResult && (!best || matchResult.distance < best.distance)) {
        best = { ...matchResult, indices: [index] };
      }
    }
  }
  if (!best) return null;
  for (const index of best.indices) lines[index] = '';
  return { region: best.candidate, indices: best.indices };
}

function provinceOptions() {
  return addressData.provinces.map((province) => {
    const value = province.id === '31' ? 'DKI Jakarta' : province.id === '34' ? 'DI Yogyakarta' : province.name;
    return { ...province, value, aliases: [province.name, value] };
  });
}

function valueAfterLabel(lines, labelPattern) {
  for (let index = 0; index < lines.length; index += 1) {
    const match = lines[index].match(labelPattern);
    if (match) {
      const inlineValue = (match[1] || '').replace(/^[:\s-]+/, '').trim();
      if (inlineValue) return inlineValue;
      const nextLine = lines[index + 1]?.trim();
      if (nextLine && !/^(?:NIK|NAMA|TEMPAT\s*\/\s*TGL\s*LAHIR|JENIS\s*KELAMIN|PROVINSI|KABUPATEN|KOTA|ALAMAT|RT\s*\/\s*RW|KEL(?:URAHAN)?\s*\/\s*DESA|KECAMATAN|AGAMA|STATUS\s*PERKAWINAN|PEKERJAAN|KEWARGANEGARAAN)\s*:?$/i.test(nextLine)) return nextLine;
    }
  }
  return '';
}

function parseIdentityText(text) {
  const lines = text.split(/\r?\n/).map((line) => line.replace(/\s+/g, ' ').trim()).filter(Boolean);
  const allText = lines.join('\n');
  const nik = allText.match(/\b\d(?:[\s.-]?\d){15}\b/)?.[0].replace(/\D/g, '') || '';
  const placeDate = valueAfterLabel(lines, /^(?:TEMPAT\s*\/\s*TGL\s*LAHIR|TEMPAT\s+TANGGAL\s+LAHIR|TEMPAT\s+LAHIR)\s*(.*)$/i);
  const date = placeDate.match(/\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b/)?.[0] || '';
  const place = placeDate ? placeDate.split(/[,;]|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b/)[0].trim() : '';
  const get = (pattern) => valueAfterLabel(lines, pattern);
  const result = {
    nik,
    nama: get(/^NAMA\s*(.*)$/i),
    tempatLahir: place,
    tanggalLahir: date,
    jenisKelamin: get(/^(?:JENIS\s*KELAMIN|KELAMIN)\s*(.*)$/i).split(/\s{2,}|\bGOL(?:ONGAN)?\s+DARAH\b/i)[0].trim(),
    provinsi: '',
    kabKota: '',
    alamat: get(/^ALAMAT\s*(.*)$/i),
    rtRw: '',
    kelurahan: '',
    kecamatan: '',
  };
  ['nama', 'tempatLahir', 'alamat', 'kelurahan', 'kecamatan'].forEach((key) => {
    if (result[key]) result[key] = displayText(result[key]);
  });

  // Recover high-confidence values even when ML Kit joins a label and value
  // or misreads a label by one character (common on uppercase KTP print).
  const joinedText = lines.join('\n').toLocaleUpperCase('id-ID');
  const birthLine = lines.find((line) => /LAHIR.*\b\d{1,2}[-/]\d{1,2}[-/]\d{4}/i.test(line));
  const birthMatch = birthLine?.match(/LAHIR[\s|:=-]*([A-Z][A-Z ]{1,28}?),?\s*(\d{1,2}[-/]\d{1,2}[-/]\d{4})/i);
  if (!result.tempatLahir && birthMatch) result.tempatLahir = displayText(birthMatch[1]);
  if (!result.tanggalLahir && birthMatch) result.tanggalLahir = birthMatch[2];

  const remainingLines = [...lines];
  const genderText = `${joinedText}\n${result.jenisKelamin}`.replace(/\bLAKI[\s-]+LAKI\b/gi, 'LAKILAKI');
  const matchedGender = matchStaticValue(genderText, STATIC_GENDER_VALUES);
  result.jenisKelamin = matchedGender ? displayText(matchedGender) : '';
  if (matchedGender) {
    const genderLineIndex = remainingLines.findIndex((line) => matchStaticValue(line.replace(/\bLAKI[\s-]+LAKI\b/gi, 'LAKILAKI'), STATIC_GENDER_VALUES) === matchedGender);
    if (genderLineIndex >= 0) remainingLines[genderLineIndex] = '';
  }

  const provinceMatch = consumeMatchedRegion(remainingLines, /^PROVINSI\s*(.*)$/i, provinceOptions());
  let districtEndIndex = -1;
  if (provinceMatch) {
    const province = provinceMatch.region;
    result.provinsi = displayText(province.value || province.name);
    const regencyMatch = consumeMatchedRegion(
      remainingLines,
      /^(?:KABUPATEN(?:\s+ADMINISTRASI)?|KOTA(?:\s+ADMINISTRASI)?)\s*(.*)$/i,
      province.regencies,
      (label, candidates) => /^KOTA\b/i.test(label)
        ? candidates.filter((item) => /^Kota(?: Administrasi)?\s/i.test(item.name))
        : candidates.filter((item) => /^Kabupaten(?: Administrasi)?\s/i.test(item.name))
    );
    if (regencyMatch) {
      const regency = regencyMatch.region;
      result.kabKota = displayText(regency.value);
      const districtMatch = consumeMatchedRegion(remainingLines, /^KECAMATAN\s*(.*)$/i, regency.districts, null, true);
      if (districtMatch) {
        const district = districtMatch.region;
        result.kecamatan = displayText(district.value);
        districtEndIndex = Math.max(...districtMatch.indices);
        const villageMatch = consumeMatchedRegion(remainingLines, /^(?:KELURAHAN|KEL(?:\s*\/?\s*DESA)?|DESA)\s*(.*)$/i, district.villages, null, true);
        if (villageMatch) result.kelurahan = displayText(villageMatch.region.value);
        for (let index = districtEndIndex + 1; index < remainingLines.length; index += 1) remainingLines[index] = '';
      }
    }
  }

  if (districtEndIndex >= 0) {
    const rtRwIndex = remainingLines.findIndex((line) => /^\s*\d{3}\s*\/\s*\d{3}\s*$/.test(line));
    if (rtRwIndex >= 0) {
      result.rtRw = remainingLines[rtRwIndex].match(/\d{3}\s*\/\s*\d{3}/)[0].replace(/\s+/g, '');
      remainingLines[rtRwIndex] = '';
    }

    const isIgnoredAddressLine = (line) => /^(?:NIK|PROVINSI|KABUPATEN|KOTA|KECAMATAN|KELURAHAN|KEL|DESA|JENIS|KELAMIN|NAMA|ALAMAT|RTRW|RT|RW)$/i.test(line.trim());
    let addressIndex = -1;
    for (let index = remainingLines.length - 1; index >= 0; index -= 1) {
      const line = remainingLines[index].trim();
      if (line && /^[A-Z][A-Z' -]{2,}$/.test(line) && !isIgnoredAddressLine(line) && !/\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b/.test(line)) {
        addressIndex = index;
        break;
      }
    }
    if (addressIndex >= 0) {
      result.alamat = displayText(remainingLines[addressIndex]);
      remainingLines[addressIndex] = '';
    }

    let birthIndex = -1;
    for (let index = remainingLines.length - 1; index >= 0; index -= 1) {
      if (/\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b/.test(remainingLines[index])) {
        birthIndex = index;
        break;
      }
    }
    if (birthIndex >= 0) {
      const birthLine = remainingLines[birthIndex];
      const dateMatch = birthLine.match(/\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b/);
      const place = birthLine.slice(0, dateMatch.index).replace(/^(?:TEMPAT\s*(?:\/\s*TGL)?\s*LAHIR)\s*/i, '').trim();
      if (place) result.tempatLahir = displayText(place);
      result.tanggalLahir = dateMatch[0];
      remainingLines[birthIndex] = '';
    }

    let nameIndex = -1;
    for (let index = remainingLines.length - 1; index >= 0; index -= 1) {
      const line = remainingLines[index].trim();
      if (/^[A-Z][A-Z' -]{3,}$/.test(line) && line.split(/\s+/).length >= 2 && !isIgnoredAddressLine(line)) {
        nameIndex = index;
        break;
      }
    }
    if (nameIndex >= 0) {
      result.nama = displayText(remainingLines[nameIndex]);
      remainingLines[nameIndex] = '';
    }
  }
  ['nama', 'tempatLahir', 'alamat', 'kelurahan', 'kecamatan'].forEach((key) => {
    if (result[key]) result[key] = displayText(result[key]);
  });
  return { values: result, remainingText: remainingLines.filter(Boolean).join('\n') };
}
const FlowContext = createContext(null);

export function FlowProvider({ children }) {
  const [documentType, setDocumentType] = useState('KTP');
  const [photo, setPhoto] = useState(null);
  const [form, setForm] = useState(emptyForm);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [recognizedText, setRecognizedText] = useState('');

  const capture = async (uri) => {
    setPhoto(uri);
    setRecognizedText('');
    setBusy(true);
    setMessage('Membaca teks langsung di perangkat…');
    try {
      const availability = await getVisionAvailability();
      const textStatus = availability.textRecognition;
      if (textStatus.status === 'unavailable') {
        throw new Error(textStatus.reason === 'device' ? 'OCR tidak tersedia di perangkat ini.' : 'OCR belum tersedia di build aplikasi. Buat ulang development build setelah konfigurasi OCR ditambahkan.');
      }
      if (textStatus.status === 'downloadable' || textStatus.status === 'downloading') {
        setMessage('Menyiapkan model OCR pada perangkat…');
        await prepareVision({ features: ['text-recognition'], languages: ['id'] });
      }
      const result = await recognizeText({ uri }, { languages: ['id'] });
      const filteredText = filterUppercaseWordsAndNumbers(result.text || '');
      setRecognizedText(filteredText);
      const parsedResult = parseIdentityText(filteredText);
      const parsed = parsedResult.values;
      const found = Object.entries(parsed).filter(([key, value]) => key !== 'nik' || value.length === 16).filter(([, value]) => Boolean(value));
      setForm((current) => ({ ...current, ...parsed }));
      setRecognizedText(parsedResult.remainingText);
      setMessage(found.length ? `OCR lokal membaca ${found.length} kolom. Periksa kembali hasilnya.` : 'Foto berhasil dibaca, tetapi teks KTP/KK belum dikenali sebagai kolom. Isi atau koreksi formulir secara manual.');
    } catch (error) {
      setMessage(`OCR lokal belum berhasil: ${error.message || 'Coba foto ulang dengan teks terlihat jelas.'}`);
    } finally {
      setBusy(false);
    }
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
      Alert.alert('API belum diatur', 'Tambahkan EXPO_PUBLIC_API_BASE_URL di file .env. Alamat server yang sama digunakan untuk OCR dan mengirim data.');
      return;
    }
    setBusy(true);
    try {
      const body = new FormData();
      body.append('documentType', documentType);
      body.append('data', JSON.stringify(form));
      if (photo) body.append('image', { uri: photo, name: `${documentType.toLowerCase()}.jpg`, type: 'image/jpeg' });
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
    setForm(emptyForm());
    setPhoto(null);
    setMessage('');
    setRecognizedText('');
    setDocumentType('KTP');
  };

  const value = useMemo(() => ({ documentType, setDocumentType, photo, form, setForm, busy, message, recognizedText, capture, submit, reset }), [documentType, photo, form, busy, message, recognizedText]);
  return <FlowContext.Provider value={value}>{children}</FlowContext.Provider>;
}

export function useFlow() {
  const value = useContext(FlowContext);
  if (!value) throw new Error('useFlow must be used within FlowProvider');
  return value;
}

export { FIELDS };
