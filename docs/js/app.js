import { loadOpenCV, loadModel, predict, CLASSES } from './pipeline.js';

const MODEL_URL = 'model/student.onnx';

const $ = (id) => document.getElementById(id);
const statusEl = $('status'), statusText = $('status-text'), progressEl = $('status-progress');
const drop = $('drop'), fileInput = $('file'), resultEl = $('result');
const preview = $('preview'), previewCanvas = $('preview-canvas');

let cv = null, session = null, busy = false;

function setStatus(text, state) {
  statusText.textContent = text;
  statusEl.classList.toggle('ready', state === 'ready');
  statusEl.classList.toggle('error', state === 'error');
}

const mb = (b) => (b / 1e6).toFixed(1);

async function init() {
  drop.classList.add('disabled');
  if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web could not be loaded.');
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

  let modelText = 'Downloading model…', cvReady = false;
  const update = () => setStatus(`${modelText} ${cvReady ? '' : '· Loading image library…'}`.trim());
  update();

  const cvP = loadOpenCV().then((c) => { cvReady = true; update(); return c; });
  const modelP = loadModel(MODEL_URL, (loaded, total) => {
    modelText = total ? `Downloading model ${mb(loaded)} / ${mb(total)} MB…` : `Downloading model ${mb(loaded)} MB…`;
    if (total) progressEl.value = loaded / total;
    update();
  }).then((s) => { modelText = 'Model loaded.'; update(); return s; });

  [cv, session] = await Promise.all([cvP, modelP]);
  setStatus('Ready. Choose an X-ray image.', 'ready');
  drop.classList.remove('disabled');
}

function drawPreview(gray) {
  const ctx = previewCanvas.getContext('2d');
  const img = ctx.createImageData(256, 256);
  for (let i = 0; i < gray.length; i++) {
    const v = gray[i], j = i * 4;
    img.data[j] = img.data[j + 1] = img.data[j + 2] = v;
    img.data[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  preview.hidden = false;
}

function renderResult(r) {
  const pct = (p) => (100 * p).toFixed(1) + '%';
  resultEl.replaceChildren();

  const label = document.createElement('p');
  label.className = 'pred-label';
  label.textContent = r.label;
  const conf = document.createElement('p');
  conf.className = 'pred-conf';
  conf.textContent = `Confidence ${(100 * r.probs[r.top]).toFixed(2)}%`;

  const list = document.createElement('ul');
  list.className = 'bars';
  CLASSES.forEach((name, i) => {
    const li = document.createElement('li');
    if (i === r.top) li.className = 'top';
    const n = document.createElement('span'); n.textContent = name;
    const bar = document.createElement('span'); bar.className = 'bar';
    const fill = document.createElement('span'); fill.style.width = `${100 * r.probs[i]}%`;
    bar.append(fill);
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label', `${name} ${pct(r.probs[i])}`);
    const v = document.createElement('span'); v.className = 'pct'; v.textContent = pct(r.probs[i]);
    li.append(n, bar, v);
    list.append(li);
  });

  const timing = document.createElement('p');
  timing.className = 'timing';
  timing.textContent = `Inference ${r.inferenceMs.toFixed(0)} ms (10 forward passes) · preprocessing ${r.preprocessMs.toFixed(0)} ms`;

  resultEl.append(label, conf, list, timing);
}

function showError(msg) {
  resultEl.replaceChildren();
  const p = document.createElement('p');
  p.className = 'err';
  p.textContent = msg;
  resultEl.append(p);
}

async function handleFile(file) {
  if (!file || busy || !session) return;
  if (!/^image\/(png|jpeg)$/.test(file.type)) { showError('Please choose a PNG or JPG image.'); return; }
  busy = true;
  drop.classList.add('disabled');
  resultEl.replaceChildren(Object.assign(document.createElement('p'), { className: 'placeholder', textContent: 'Running…' }));
  try {
    const r = await predict(cv, session, file);
    drawPreview(r.resized);
    renderResult(r);
  } catch (e) {
    console.error(e);
    showError('Could not process this image. Please try another PNG or JPG file.');
  } finally {
    busy = false;
    drop.classList.remove('disabled');
    fileInput.value = '';
  }
}

fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => handleFile(e.dataTransfer.files[0]));
// stop the browser from opening a file dropped outside the drop zone
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());

init().catch((e) => {
  console.error(e);
  setStatus(`Could not load the demo: ${e.message}`, 'error');
});
