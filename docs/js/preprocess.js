// Browser port of the evaluation preprocessing in the training notebook.
//
// Python (src/preprocess.py):
//   cv2.imdecode(..., IMREAD_GRAYSCALE)      (see toGray for how this is matched)
//   -> CLAHE(clipLimit=2.0, tileGridSize=8x8)
//   -> zero-pad to a centred square
//   -> cv2.resize(288x288, INTER_AREA)
//   -> repeat to 3 channels
//   -> v2.Resize(256, antialias=True)   (bilinear on uint8)
//   -> v2.ToDtype(float32, scale=True)  (/255)
//   -> v2.Normalize(ImageNet mean, std)
//
// CLAHE, padding and the INTER_AREA resize use opencv.js. The 288 -> 256 resize is a re-implementation of
// torch's antialiased bilinear resize for uint8 images (separable, horizontal pass
// first, int16 fixed-point weights, rounding to uint8 after each pass).

export const CACHE_SIZE = 288;
export const IMG_SIZE = 256;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

/** True if the file starts with the PNG signature. */
export async function isPng(blob) {
  const head = new Uint8Array(await blob.slice(0, 8).arrayBuffer());
  return PNG_SIGNATURE.every((b, i) => head[i] === b);
}

/**
 * RGBA -> gray, matching cv2.imdecode(..., IMREAD_GRAYSCALE):
 * - PNG: OpenCV asks libpng for gray output, which truncates
 *   (9797 R + 19234 G + 3737 B) >> 15 and keeps the value where R == G == B.
 * - JPEG: libjpeg returns the stored luma (Y). The browser only gives RGB, so Y is
 *   recovered with OpenCV's BT.601 conversion. This is exact except where the decoded
 *   RGB was clipped at 0 or 255.
 */
export function toGray(imageData, png) {
  const { data, width, height } = imageData;
  const out = new Uint8Array(width * height);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) {
    const r = data[j], g = data[j + 1], b = data[j + 2];
    if (png) out[i] = r === g && r === b ? r : (9797 * r + 19234 * g + 3737 * b) >> 15;
    else out[i] = (4899 * r + 9617 * g + 1868 * b + 8192) >> 14;
  }
  return out;
}

/** Decode a File/Blob to RGBA pixels, applying EXIF orientation like cv2.imdecode. */
export async function decodeImage(blob) {
  const bmp = await createImageBitmap(blob, {
    imageOrientation: 'from-image',
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
  });
  const canvas = document.createElement('canvas');
  canvas.width = bmp.width;
  canvas.height = bmp.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

/** gray (uint8, w x h) -> CLAHE -> zero-pad to square -> INTER_AREA resize to 288x288 (uint8). */
export function toCache(cv, grayPixels, width, height) {
  const mats = [];
  const keep = (m) => (mats.push(m), m);
  const clahe = new cv.CLAHE(2.0, new cv.Size(8, 8));
  try {
    const gray = keep(new cv.Mat(height, width, cv.CV_8UC1));
    gray.data.set(grayPixels);
    const eq = keep(new cv.Mat());
    clahe.apply(gray, eq);
    const h = eq.rows, w = eq.cols, s = Math.max(h, w);
    const y0 = Math.floor((s - h) / 2), x0 = Math.floor((s - w) / 2);
    const square = keep(new cv.Mat());
    cv.copyMakeBorder(eq, square, y0, s - h - y0, x0, s - w - x0, cv.BORDER_CONSTANT, new cv.Scalar(0));
    const out = keep(new cv.Mat());
    cv.resize(square, out, new cv.Size(CACHE_SIZE, CACHE_SIZE), 0, 0, cv.INTER_AREA);
    return new Uint8Array(out.data); // copy out of the WASM heap
  } finally {
    mats.forEach((m) => m.delete());
    clahe.delete();
  }
}

// ---- torch-style antialiased bilinear resize for uint8 -------------------------------

function aaWeights(inSize, outSize) {
  const scale = inSize / outSize;
  const support = scale >= 1 ? scale : 1;
  const invscale = scale >= 1 ? 1 / scale : 1;
  const bounds = [], weights = [];
  let maxW = 0;
  for (let i = 0; i < outSize; i++) {
    const center = scale * (i + 0.5);
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xsize = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const w = new Float64Array(xsize);
    let total = 0;
    for (let j = 0; j < xsize; j++) {
      const x = Math.abs((j + xmin - center + 0.5) * invscale);
      w[j] = x < 1 ? 1 - x : 0;
      total += w[j];
    }
    for (let j = 0; j < xsize; j++) {
      w[j] = total !== 0 ? w[j] / total : 0;
      if (w[j] > maxW) maxW = w[j];
    }
    bounds.push([xmin, xsize]);
    weights.push(w);
  }
  let prec = 0;
  for (prec = 0; prec < 22; prec++) {
    const next = Math.trunc(0.5 + maxW * (1 << (prec + 1)));
    if (next >= (1 << 15)) break;
  }
  const w16 = weights.map((w) => Int16Array.from(w, (v) => {
    const s = v * (1 << prec);
    return v < 0 ? Math.trunc(-0.5 + s) : Math.trunc(0.5 + s);
  }));
  return { bounds, w16, prec };
}

function resizeAxis(src, inW, inH, outW, outH, horizontal) {
  const n = horizontal ? outW : outH;
  const { bounds, w16, prec } = aaWeights(horizontal ? inW : inH, n);
  const dst = new Uint8Array(outW * outH);
  const half = 1 << (prec - 1);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const i = horizontal ? x : y;
      const [start, size] = bounds[i];
      const w = w16[i];
      let acc = half;
      for (let k = 0; k < size; k++) {
        const v = horizontal ? src[y * inW + start + k] : src[(start + k) * inW + x];
        acc += v * w[k];
      }
      const r = acc >> prec;
      dst[y * outW + x] = r < 0 ? 0 : r > 255 ? 255 : r;
    }
  }
  return dst;
}

/** 288x288 uint8 -> 256x256 uint8, matching v2.Resize(256, antialias=True) on uint8. */
export function resizeAA(src, inSize = CACHE_SIZE, outSize = IMG_SIZE) {
  const tmp = resizeAxis(src, inSize, inSize, outSize, inSize, true);
  return resizeAxis(tmp, outSize, inSize, outSize, outSize, false);
}

/** 256x256 uint8 gray -> Float32Array 1x3x256x256, scaled to [0,1] and ImageNet-normalised. */
export function normalize(gray) {
  const n = gray.length;
  const out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const m = MEAN[c], s = STD[c], off = c * n;
    for (let i = 0; i < n; i++) out[off + i] = (gray[i] / 255 - m) / s;
  }
  return out;
}

/** Full pipeline. Returns the network input and the intermediate images (for checking). */
export function preprocess(cv, imageData, png) {
  const cache = toCache(cv, toGray(imageData, png), imageData.width, imageData.height);
  const resized = resizeAA(cache);
  return { input: normalize(resized), cache, resized };
}
