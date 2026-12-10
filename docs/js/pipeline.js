// Loads opencv.js and the ONNX model, and runs a prediction on one image.
// The ONNX graph contains the full evaluation: 5 fold models x (image + horizontal flip),
// softmax probabilities averaged. Its output is 1x5 probabilities.

import { decodeImage, isPng, preprocess, IMG_SIZE } from './preprocess.js';

export const CLASSES = ['Extraction', 'Caries', 'Crowned', 'Normal', 'Root canal'];

const OPENCV_URL = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@5.0.0-release.1/dist/opencv.js';

let cvPromise = null;

/** Load opencv.js once, asynchronously. Resolves to the ready `cv` object. */
export function loadOpenCV() {
  if (cvPromise) return cvPromise;
  cvPromise = new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = OPENCV_URL;
    s.async = true;
    s.crossOrigin = 'anonymous';
    s.onerror = () => reject(new Error('Could not load opencv.js'));
    s.onload = async () => {
      try {
        let cv = window.cv;
        if (cv instanceof Promise) cv = await cv;
        if (!cv.Mat) await new Promise((r) => { cv.onRuntimeInitialized = r; });
        resolve(cv);
      } catch (e) { reject(e); }
    };
    document.head.appendChild(s);
  });
  return cvPromise;
}

/** Download the model with progress reports (bytes loaded, total), then create the session. */
export async function loadModel(url, onProgress = () => {}) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Model download failed (${res.status})`);
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const buf = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  return ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
}

/** Preprocess and classify one image. */
export async function predict(cv, session, blob) {
  const t0 = performance.now();
  const imageData = await decodeImage(blob);
  const { input, resized } = preprocess(cv, imageData, await isPng(blob));
  const t1 = performance.now();
  const tensor = new ort.Tensor('float32', input, [1, 3, IMG_SIZE, IMG_SIZE]);
  const out = await session.run({ input: tensor });
  const t2 = performance.now();
  const probs = Array.from(out.probs.data);
  const top = probs.indexOf(Math.max(...probs));
  return { probs, top, label: CLASSES[top], preprocessMs: t1 - t0, inferenceMs: t2 - t1, resized };
}
