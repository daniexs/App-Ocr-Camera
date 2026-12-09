import { useCallback, useRef, useState } from 'react';
import { getVisionAvailability, prepareVision, recognizeText } from 'expo-ai-kit';
import { cropKtpPhoto } from './ktpCropper';
import { parseKtpResult, validateNikBirth, voteKtpFields } from './ktpParser';

export function useKtpScanner(onResult) {
  const [scanning, setScanning] = useState(false);
  const scanLock = useRef(false);
  const scan = useCallback(async (takePhoto, viewport, frame, sampleCount = 3) => {
    if (scanLock.current) return;
    scanLock.current = true;
    setScanning(true);
    try {
      const availability = await getVisionAvailability();
      const status = availability.textRecognition;
      if (status.status === 'unavailable') throw new Error('OCR lokal tidak tersedia pada perangkat/build ini.');
      if (status.status === 'downloadable' || status.status === 'downloading') {
        await prepareVision({ features: ['text-recognition'], languages: ['id'] });
      }

      const count = Math.max(1, Math.min(5, sampleCount));
      const photos = [];
      for (let index = 0; index < count; index += 1) {
        photos.push(await takePhoto());
        if (index < count - 1) await new Promise((resolve) => setTimeout(resolve, 180));
      }
      const results = [];
      for (const photo of photos) {
        const cropped = await cropKtpPhoto(photo.uri, photo, viewport, frame);
        const recognized = await recognizeText({ uri: cropped.uri }, { languages: ['id'] });
        const parsed = parseKtpResult(recognized);
        results.push({ photo, croppedUri: cropped.uri, fields: parsed.fields, rawText: parsed.rawText, warning: parsed.warning });
      }
      const voted = voteKtpFields(results.map((item) => item.fields));
      const checked = validateNikBirth(voted);
      const fields = checked.fields;
      const winner = results.find((item) => item.fields.nik === fields.nik) || results[0];
      onResult({
        photoUri: winner.photo.uri,
        previewUri: winner.croppedUri,
        fields,
        rawText: results.map((item, index) => `Scan ${index + 1}:\n${item.rawText}`).join('\n\n'),
        warning: checked.warning,
      });
    } finally {
      scanLock.current = false;
      setScanning(false);
    }
  }, [onResult, scanning]);

  return { scan, scanning };
}
