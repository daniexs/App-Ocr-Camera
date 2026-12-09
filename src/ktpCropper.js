import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';

export const KTP_ASPECT_RATIO = 1.586;
export const OCR_TARGET_WIDTH = 1200;

/** Maps an overlay rect in a cover-scaled preview to source-image pixels. */
export function mapViewportRectToImage(frame, viewport, image) {
  if (!viewport.width || !viewport.height || !image.width || !image.height) {
    throw new Error('Ukuran kamera atau bingkai belum tersedia.');
  }

  // CameraView fills the preview with a centered cover crop. Undo that crop
  // before scaling screen points back to the camera photo's pixel coordinates.
  const scale = Math.max(viewport.width / image.width, viewport.height / image.height);
  const renderedWidth = image.width * scale;
  const renderedHeight = image.height * scale;
  const offsetX = (renderedWidth - viewport.width) / 2;
  const offsetY = (renderedHeight - viewport.height) / 2;
  const left = Math.max(0, (frame.x + offsetX) / scale);
  const top = Math.max(0, (frame.y + offsetY) / scale);
  const right = Math.min(image.width, (frame.x + frame.width + offsetX) / scale);
  const bottom = Math.min(image.height, (frame.y + frame.height + offsetY) / scale);

  return {
    x: Math.floor(left),
    y: Math.floor(top),
    width: Math.max(1, Math.floor(right - left)),
    height: Math.max(1, Math.floor(bottom - top)),
  };
}

export async function cropKtpPhoto(uri, sourceSize, viewport, frame) {
  const crop = mapViewportRectToImage(frame, viewport, sourceSize);
  const result = await ImageManipulator.manipulate(uri)
    .crop({ originX: crop.x, originY: crop.y, width: crop.width, height: crop.height })
    .resize({ width: OCR_TARGET_WIDTH, height: null })
    .renderAsync();
  return result.saveAsync({ compress: 0.92, format: SaveFormat.JPEG });
}
