# MSCA-KD: Imbalance-Aware Knowledge Distillation for Pediatric Periapical Radiograph Classification

![Tests](https://github.com/Ariful1slamArif/msca-kd-demo/actions/workflows/check.yml/badge.svg)

In-browser demo of MSCA-KD, a compact MSCA-MobileNetV4 student distilled from a ConvNeXt-Tiny teacher. It classifies pediatric periapical (IOPA) dental X-rays into five classes: Extraction, Caries, Crowned, Normal and Root canal.

**Live demo:** https://ariful1slamarif.github.io/msca-kd-demo/

**Repository:** https://github.com/Ariful1slamArif/msca-kd-demo

Images are processed entirely in the browser with ONNX Runtime Web and are never uploaded.

> Research demo only. Not for clinical diagnosis.

## What the demo runs

The demo reproduces the evaluation behind the reported hold-out results: the five fold models of MSCA-KD are each applied to the image and to its horizontal flip, and the ten softmax outputs are averaged. All of this is in one ONNX file, `docs/model/student.onnx` (30.56 MB, fp32, opset 17, input 1x3x256x256).

Preprocessing matches the training notebook:

1. grayscale
2. CLAHE (clip limit 2.0, 8x8 tiles)
3. zero-pad to a centred square
4. resize to 288x288 (`INTER_AREA`)
5. antialiased bilinear resize to 256x256 (`torchvision v2.Resize(256, antialias=True)`)
6. scale to [0, 1] and normalise with ImageNet mean and std

Steps 2 to 4 use opencv.js. Step 5 is a JavaScript port of torch's uint8 antialiased resize.

## Run locally

The site is static (plain HTML, CSS and JavaScript). Serve the `docs` folder with any web server:

```bash
cd docs
python -m http.server 8000
```

Then open http://localhost:8000/. Opening `index.html` directly from disk does not work, because browsers block module scripts and model downloads from `file://` pages.

## Re-export the model

You need the five `S2_MSCA_KD_f0.pt` … `S2_MSCA_KD_f4.pt` checkpoints in `_source/drive/`. They are not part of this repository.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/export_onnx.py --mode ensemble                   # writes docs/model/student.onnx
python scripts/verify_onnx.py --mode ensemble --images <folder>  # PyTorch vs onnxruntime, 5+ images
```

`verify_onnx.py` passes when the largest softmax difference is below 1e-4 and all top-1 predictions match.

`scripts/make_test_refs.py` writes Python reference outputs for a folder of images. You can use them to check the browser preprocessing against Python. Keep any dataset images in the gitignored `local_test/` folder.

## Repository layout

```
docs/                 the website (GitHub Pages serves this folder)
  index.html
  css/style.css
  js/app.js           page logic
  js/pipeline.js      loads opencv.js and the model, runs a prediction
  js/preprocess.js    browser port of the evaluation preprocessing
  model/student.onnx  5-fold ensemble with flip TTA
  assets/             confusion matrix figure
src/model.py          MSCA-MobileNetV4 student (copied from the notebook)
src/preprocess.py     evaluation preprocessing (copied from the notebook)
scripts/              export, verification and test-reference scripts
```

## Training notebook

The full training and evaluation code is in the Colab notebook:
https://colab.research.google.com/drive/1N76h93X6RcedWBniJYoA-76D0zibyCcC

## Data

The dataset is private under the project's ethics approval and patient consent. No dataset images are included in this repository or on the website.

## Contributors

1. Ariful Islam ([@Ariful1slamArif](https://github.com/Ariful1slamArif))
2. Rezaul Islam ([@rezaulislam83](https://github.com/rezaulislam83))

- Supervisor: Dr. Md. Zahid Hasan, Professor
- Co-supervisor: Dr. Md. Abbas Ali Khan, Assistant Professor
- Department of Computer Science and Engineering, Daffodil International University, 2026
