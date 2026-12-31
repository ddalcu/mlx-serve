import { t } from "../i18n/i18n";

export type Reference = { name: string; base64: string; width: number; height: number };

export function checkImageFile(file: Blob, name = "") {
  if (file.type ? !["image/png", "image/jpeg", "image/webp"].includes(file.type) : !/\.(png|jpe?g|webp)$/i.test(name))
    throw Error(t("Choose a PNG, JPEG or WebP image."));
  if (file.size > 10 * 1024 * 1024) throw Error(t("Each reference must be at most 10 MB."));
}

export function loadImage(url: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.onload = () => img.naturalWidth * img.naturalHeight > 40_000_000 ? reject(Error(t("Image is too large (40 megapixels maximum)."))) : resolve(img);
    img.onerror = () => reject(Error(t("Could not decode image.")));
    img.src = url;
  });
}

/** Decode and normalize orientation/formats to PNG before sending raw base64 to the server. */
export async function imageReference(file: File | Blob, name = "image.png"): Promise<Reference> {
  checkImageFile(file, name);
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImage(url);
    const canvas = document.createElement("canvas");
    // A compact JPEG can expand past the PNG budget. Retry only then, allowing four bytes per pixel.
    const pixels = img.naturalWidth * img.naturalHeight;
    for (const scale of [1, Math.sqrt(2_500_000 / pixels)]) {
      if (scale > 1) break;
      canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
      const { width, height } = canvas;
      const context = canvas.getContext("2d");
      if (!context) throw Error(t("Image decoding unavailable."));
      context.drawImage(img, 0, 0, width, height);
      const base64 = canvas.toDataURL().split(",")[1];
      if (base64 && base64.length <= 14 * 1024 * 1024) return { name, base64, width, height };
    }
    throw Error(t("Decoded reference is too large. Choose a smaller image."));
  } finally {
    URL.revokeObjectURL(url);
  }
}
