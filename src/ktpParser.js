export const EMPTY_KTP_FIELDS = {
  nik: '', nama: '', tempatLahir: '', tanggalLahir: '', jenisKelamin: '', provinsi: '',
  kabKota: '', alamat: '', rtRw: '', kelurahan: '', kecamatan: '',
};

const normalize = (value) => value.normalize('NFKC').replace(/\s+/g, ' ').trim();
const display = (value) => normalize(value).toLocaleLowerCase('id-ID')
  .replace(/(^|[\s'-])([\p{L}])/gu, (_, gap, char) => `${gap}${char.toLocaleUpperCase('id-ID')}`);

function spatialLines(result) {
  return result.blocks.flatMap((block) => block.lines).map((line) => ({
    ...line,
    x: line.bounds.x,
    y: line.bounds.y,
    right: line.bounds.x + line.bounds.width,
    bottom: line.bounds.y + line.bounds.height,
    centerY: line.bounds.y + line.bounds.height / 2,
  })).filter((line) => normalize(line.text));
}

/** Cluster OCR lines whose vertical centers are within half a typical glyph height. */
export function clusterRows(lines) {
  const rows = [];
  for (const line of [...lines].sort((a, b) => a.centerY - b.centerY || a.x - b.x)) {
    // Half the larger text height accommodates ML Kit/Vision baseline drift;
    // tune this multiplier if a device's OCR reports unusually tall boxes.
    const row = rows.find((items) => {
      const center = items.reduce((sum, item) => sum + item.centerY, 0) / items.length;
      const typicalHeight = items.reduce((sum, item) => sum + item.bounds.height, 0) / items.length;
      return Math.abs(center - line.centerY) <= Math.max(0.006, Math.max(typicalHeight, line.bounds.height) * 0.5);
    });
    if (row) row.push(line);
    else rows.push([line]);
  }
  return rows.map((row) => row.sort((a, b) => a.x - b.x));
}

const NIK_OCR_DIGIT_MAP = {
  O: '0', o: '0', D: '0', Q: '0', q: '9', U: '0',
  I: '1', i: '1', l: '1', '|': '1', '!': '1', '/': '1',
  Z: '2', z: '2', E: '3', A: '4', H: '4',
  S: '5', s: '5', '$': '5', G: '6', g: '9', b: '6', T: '7',
  Y: '7', B: '8', '&': '8', P: '9',
};

/** Remove the leading NIK label and its separators before OCR mapping. */
function removeNikLabelAndSeparators(value) {
  return String(value ?? '').replace(/^\s*NIK\b[\s:.-]*/i, '');
}

/** Map OCR-A lookalikes to digits, then discard every remaining non-digit. */
function mapNikOcrCharacters(value) {
  return [...value].map((char) => NIK_OCR_DIGIT_MAP[char] || char).join('').replace(/[^0-9]/g, '');
}

/** Clean visual OCR substitutions in date/RT fields without mapping separators. */
function numeric(value) {
  return String(value ?? '').toUpperCase().replace(/[ODQU]/g, '0').replace(/[IL|!]/g, '1')
    .replace(/Z/g, '2').replace(/E/g, '3').replace(/[AH]/g, '4').replace(/S|\$/g, '5')
    .replace(/G/g, '6').replace(/[TY]/g, '7').replace(/B|&/g, '8').replace(/P/g, '9').replace(/[^0-9]/g, '');
}

/** Validate a strict DD-MM-YYYY date, including the calendar day. */
function parseValidBirthDate(value) {
  const match = String(value ?? '').match(/^(\d{2})-(\d{2})-(\d{4})$/);
  if (!match) return null;
  const day = Number(match[1]);
  const month = Number(match[2]);
  const year = Number(match[3]);
  const date = new Date(Date.UTC(year, month - 1, day));
  if (date.getUTCFullYear() !== year || date.getUTCMonth() !== month - 1 || date.getUTCDate() !== day) return null;
  return { day, month, year };
}

/**
 * Normalize a KTP NIK OCR result and, when possible, correct its encoded birth
 * date using the separately read birth date and gender.
 *
 * `isCorrected` is true when label/separator cleanup, character mapping, or
 * birth-date cross-validation changed the input. The function does not infer
 * unrecognized characters; it only applies the explicit visual mapping below.
 *
 * @param {string} value Raw OCR value, optionally beginning with `NIK`.
 * @param {string} [birthDate] Strict `DD-MM-YYYY` date from the document.
 * @param {string} [gender] `LAKI-LAKI` or `PEREMPUAN`.
 * @returns {{nik: string, isValid: boolean, isCorrected: boolean}}
 *
 * @example
 * console.log(sanitizeAndFixNik('NIK: 3174O81231990001', '09-06-1990', 'LAKI-LAKI'));
 * // { nik: '3174080906900001', isValid: true, isCorrected: true }
 *
 * @example
 * console.log(sanitizeAndFixNik('3174080906900001'));
 * // { nik: '3174080906900001', isValid: true, isCorrected: false }
 *
 * @example
 * console.log(sanitizeAndFixNik('NIK: 0123'));
 * // { nik: '0123', isValid: false, isCorrected: true }
 */
export function sanitizeAndFixNik(value, birthDate, gender) {
  const original = String(value ?? '');
  const withoutLabel = removeNikLabelAndSeparators(original);
  let nik = mapNikOcrCharacters(withoutLabel);
  let isCorrected = nik !== original;
  const birth = parseValidBirthDate(birthDate);
  const normalizedGender = String(gender ?? '').trim().toLocaleUpperCase('id-ID');

  if (nik.length === 16 && birth) {
    const inferredFemale = !normalizedGender && Number(nik.slice(6, 8)) > 40;
    const female = normalizedGender === 'PEREMPUAN' || inferredFemale;
    const encodedDay = String(birth.day + (female ? 40 : 0)).padStart(2, '0');
    const birthCode = `${encodedDay}${String(birth.month).padStart(2, '0')}${String(birth.year).slice(-2)}`;
    const corrected = `${nik.slice(0, 6)}${birthCode}${nik.slice(12)}`;
    if (corrected !== nik) isCorrected = true;
    nik = corrected;
  }

  return { nik, isValid: /^[1-9][0-9]{15}$/.test(nik), isCorrected };
}

function alpha(value) {
  return value.replace(/0/g, 'O').replace(/1/g, 'I').replace(/5/g, 'S').replace(/8/g, 'B');
}

const LABELS = [
  ['nama', /^NAMA\b/i], ['tempatLahir', /^(?:TEMPAT\s*\/?\s*TGL\s*LAHIR|TEMPAT\s+LAHIR)\b/i],
  ['tanggalLahir', /^(?:TEMPAT\s*\/?\s*TGL\s*LAHIR|TANGGAL\s*LAHIR)\b/i],
  ['jenisKelamin', /^(?:JENIS\s*KELAMIN|KELAMIN)\b/i], ['provinsi', /^PROVINSI\b/i],
  ['kabKota', /^(?:KABUPATEN|KOTA)\b/i], ['alamat', /^ALAMAT\b/i], ['rtRw', /^RT\s*\/?\s*RW\b/i],
  ['kelurahan', /^(?:KELURAHAN|KEL\.?\s*\/?\s*DESA|DESA)\b/i], ['kecamatan', /^KECAMATAN\b/i],
];
const looksLikeLabel = (text) => LABELS.some(([, regex]) => regex.test(normalize(text)));

function valueForAnchor(anchor, rows) {
  const inline = normalize(anchor.text).replace(/^(?:TEMPAT\s*\/?\s*TGL\s*LAHIR|TEMPAT\s+LAHIR|TANGGAL\s*LAHIR|JENIS\s*KELAMIN|KELAMIN|KABUPATEN|KOTA|KELURAHAN|KECAMATAN|PROVINSI|NAMA|ALAMAT|RT\s*\/?\s*RW|DESA|KEL\.?\s*\/?\s*DESA)\s*:?\s*/i, '');
  if (inline) return inline;
  const candidates = rows.flat().filter((line) => line !== anchor && !looksLikeLabel(line.text));
  // Anchor matching favors same-row text to the right; when the template puts
  // the value on the following line, accept the nearest row below instead.
  const sameRow = candidates.filter((line) => Math.abs(line.centerY - anchor.centerY) <= Math.max(line.bounds.height, anchor.bounds.height) * 0.65 && line.x >= anchor.right - 0.01)
    .sort((a, b) => a.x - b.x)[0];
  if (sameRow) return normalize(sameRow.text);
  const below = candidates.filter((line) => line.y >= anchor.bottom - 0.004 && line.y - anchor.bottom < 0.065)
    .sort((a, b) => a.y - b.y || a.x - b.x)[0];
  return below ? normalize(below.text) : '';
}

function dateToken(value) {
  return value.match(/\b([0-9ODQIl|ZSGbB]{1,2})[-/.]([0-9ODQIl|ZSGbB]{1,2})[-/.]([0-9ODQIl|ZSGbB]{2,4})\b/i);
}

function parseDate(value) {
  const match = dateToken(value);
  if (!match) return '';
  const day = numeric(match[1]).padStart(2, '0');
  const month = numeric(match[2]).padStart(2, '0');
  let year = numeric(match[3]);
  if (year.length === 2) year = `${Number(year) > 30 ? '19' : '20'}${year}`;
  return `${day}-${month}-${year}`;
}

function validDate(day, month, year) {
  const date = new Date(Date.UTC(year, month - 1, day));
  return date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day;
}

export function validateNikBirth(fields) {
  const result = sanitizeAndFixNik(fields.nik, fields.tanggalLahir, fields.jenisKelamin);
  const nik = result.nik;
  if (!result.isValid) return { fields: { ...fields, nik }, warning: nik ? 'NIK belum valid; periksa manual.' : '' };
  const encodedDay = Number(nik.slice(6, 8));
  const gender = fields.jenisKelamin.toLocaleUpperCase('id-ID');
  const female = gender.includes('PEREMPUAN') || (!gender.includes('LAKI') && encodedDay > 40);
  if (gender.includes('LAKI') && encodedDay > 40) {
    return { fields: { ...fields, nik }, warning: 'Jenis kelamin tidak cocok dengan tanggal yang dikodekan pada NIK; periksa keduanya.' };
  }
  const day = female ? encodedDay - 40 : encodedDay;
  const month = Number(nik.slice(8, 10));
  const yy = Number(nik.slice(10, 12));
  const dateText = fields.tanggalLahir;
  const parsedDate = dateText ? parseDate(dateText) : '';
  if (!validDate(day, month, 2000 + yy) && !validDate(day, month, 1900 + yy)) {
    return { fields: { ...fields, nik }, warning: 'Tanggal lahir pada NIK tidak valid; periksa digit NIK.' };
  }
  if (parsedDate) {
    const [d, m, yyyy] = parsedDate.split('-').map(Number);
    const nikYear = String(yy).padStart(2, '0');
    const dateYear = String(yyyy % 100).padStart(2, '0');
    const agrees = String(d).padStart(2, '0') === String(day).padStart(2, '0') && m === month && dateYear === nikYear;
    if (!agrees) return { fields: { ...fields, nik }, warning: 'Tanggal lahir tidak cocok dengan bagian tanggal pada NIK; periksa keduanya.' };
  }
  const correctedBirth = parsedDate || `${String(day).padStart(2, '0')}-${String(month).padStart(2, '0')}-${yy}`;
  return { fields: { ...fields, nik, tanggalLahir: fields.tanggalLahir || correctedBirth }, warning: '' };
}

export function parseKtpResult(result) {
  const lines = spatialLines(result);
  const rows = clusterRows(lines);
  const fields = { ...EMPTY_KTP_FIELDS };

  const nikLine = lines.find((line) => /\d/.test(line.text) && (/(?:NIK\b)/i.test(line.text) || sanitizeAndFixNik(line.text).nik.length >= 16));
  if (nikLine) fields.nik = nikLine.text;
  for (const [key, regex] of LABELS) {
    const anchor = lines.find((line) => regex.test(normalize(line.text)));
    if (!anchor) continue;
    const value = valueForAnchor(anchor, rows);
    if (key === 'tempatLahir') {
      const date = parseDate(value);
      const token = dateToken(value);
      fields.tempatLahir = display(date && token ? value.slice(0, token.index).replace(/[,;\s]+$/, '') : value);
      if (date) fields.tanggalLahir = date;
    } else if (key === 'tanggalLahir') fields.tanggalLahir = parseDate(value);
    else if (key === 'rtRw') {
      const digits = numeric(value).slice(0, 6);
      fields.rtRw = digits.length === 6 ? `${digits.slice(0, 3)}/${digits.slice(3)}` : digits;
    }
    else if (key === 'jenisKelamin') fields.jenisKelamin = display(value.replace(/\bGOL(?:ONGAN)?\s+DARAH\b.*$/i, ''));
    else if (['nama', 'tempatLahir'].includes(key)) fields[key] = display(alpha(value));
    else fields[key] = display(value);
  }

  // Address may occupy multiple consecutive rows. Join only rows before the
  // next known label, so nearby RT/RW or locality text is not swallowed.
  const addressAnchor = lines.find((line) => /^ALAMAT\b/i.test(normalize(line.text)));
  if (addressAnchor) {
    const first = valueForAnchor(addressAnchor, rows);
    if (first) {
      const nextLines = lines.filter((line) => line.y >= addressAnchor.bottom - 0.004 && line.centerY > addressAnchor.bottom + 0.002 && line.y - addressAnchor.bottom < 0.065 && !looksLikeLabel(line.text))
        .sort((a, b) => a.y - b.y || a.x - b.x);
      // KTP layouts can wrap address into a second line; include at most one
      // nearby continuation before another labeled field starts.
      const continuation = nextLines.find((line) => normalize(line.text) !== normalize(first));
      fields.alamat = display(first + (continuation ? ` ${continuation.text}` : ''));
    }
  }
  const checked = validateNikBirth(fields);
  return { fields: checked.fields, rawText: lines.map((line) => line.text).join('\n'), warning: checked.warning };
}

export function voteKtpFields(samples) {
  if (!samples.length) return { ...EMPTY_KTP_FIELDS };
  return Object.fromEntries(Object.keys(EMPTY_KTP_FIELDS).map((key) => {
    const counts = new Map();
    for (const sample of samples) {
      const value = normalize(sample[key]);
      if (value) counts.set(value, (counts.get(value) || 0) + 1);
    }
    const winner = [...counts.entries()].sort((a, b) => b[1] - a[1] || b[0].length - a[0].length)[0]?.[0] || '';
    return [key, winner];
  }));
}
