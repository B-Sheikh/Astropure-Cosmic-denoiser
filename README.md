# AstroPure AI

**Physics-informed astrophotography calibration and cleanup for telescope, DSLR, and smartphone images.** AstroPure combines traditional sensor calibration with focused, self-supervised neural networks—and makes every cleanup step inspectable so users can compare the input, output, and removed residual.

> **Cosmothon 2026 Shortlist — Demo Day Ready (Sunday, 20 December)**
> Live working prototypes: **Web App** ([`app.py`](app.py)), **CLI** ([`astro_clean.py`](astro_clean.py)), and **Offline Android APK** ([`releases/AstroPure-AI.apk`](releases/AstroPure-AI.apk)).

---

## 1. The Problem & Who It's For

- **The Problem:** Raw night-sky photos are degraded by sensor read/shot noise, hot pixels, lens vignetting, uneven light-pollution/moon glow gradients, and satellite/aircraft trails. Traditional astrophotography software (PixInsight, Siril) has a steep learning curve and requires matching Dark, Flat, and Bias calibration frames—while generic AI photo enhancers act as black boxes that can **hallucinate fake stars or smear faint nebulae**.
- **Who It's For:**
  - **Beginners & Smartphone Astrophotographers** shooting without calibration frames or telescopes.
  - **Amateur Astronomers & DSLR/OSC Shooters** who want fast, automated calibration, gradient removal, and satellite-trail cleanup without losing scientific star integrity.

---

## 2. Live Prototype Walkthrough (Start to Finish)

### Option A: Web App (`python app.py`)
1. Run `python app.py` and open <http://127.0.0.1:7860>.
2. **Upload any photo** (`.fits`, `.fit`, `.png`, `.jpg`, `.tiff`), pick a built-in Cosmothon sample, or open **Upload from Phone (QR Code)** to scan and send a photo directly from your phone gallery.
3. Click **Clean & Calibrate Photo** (multiple FITS frames automatically align and sigma-clip stack).
4. Inspect the **Before/After Slider**, **400% Zoom Inspector**, **What Was Removed (6× Residual)** tab, **Sky Glow Model**, **3D Sky View (Aladin Lite)**, and **Processing & Non-Hallucination Report**, then download 8-bit PNG or 16-bit TIFF.

### Option B: Offline Android App (Open-Source APK)
Anyone can download and install the offline Android app directly from this repository (MIT Licensed):
- **Download APK (`AstroPureAndroid`)**: [`releases/AstroPure-AI.apk`](https://github.com/B-Sheikh/Astrapure-Cosmic-denoiser/raw/main/releases/AstroPure-AI.apk) ([view file](releases/AstroPure-AI.apk))
- **Android Source Code**: [`android-app` branch](https://github.com/B-Sheikh/Astrapure-Cosmic-denoiser/tree/android-app) (`AstroPureAndroid/`)
- **Install**: Download `AstroPure-AI.apk` on your Android phone, tap the file, allow **Install unknown apps** if prompted, pick a night-sky photo from your gallery, and run on-device cleanup offline.

### Option C: Command-Line Tool (`astro_clean.py`)
```bash
# Single FITS frame (auto-uses Calibration_frames/ when present)
python astro_clean.py --input M33/2026-07-02_03-57-26__-10.10_60.00s_0000.fits --output m33_clean.png

# Smartphone image without master calibration frames
python astro_clean.py --input astro_ai/samples/phone_night_sample.jpg --camera phone_photo --output phone_clean.png

# Align, sigma-clip stack, and clean multiple FITS frames
python astro_clean.py --input "Cocoon/*.fits" --stack --output cocoon_stack.png
```

---

## 3. Demo Results (Before & After)

Showcase images are included in [`astro_ai/outputs`](astro_ai/outputs):

| Example | Result |
| --- | --- |
| M33, FITS with master calibration | [View showcase](astro_ai/outputs/showcase_m33_fits.png) |
| Lagoon Nebula, FITS calibration and cleanup | [View showcase](astro_ai/outputs/showcase_lagoon_fits.png) |
| Smartphone night photo without master frames | [View showcase](astro_ai/outputs/showcase_phone_night.png) |
| M82 satellite-trail cleanup | [View showcase](astro_ai/outputs/showcase_satellite_trail.png) |

---

## 4. How We Built It (Pipeline, Data & Verification)

### Pipeline Steps
1. **Load and normalize** FITS, FIT, PNG, JPEG, or TIFF inputs (`astro_ai/io_utils.py`).
2. **Calibrate the image** (`astro_ai/calibration.py`): If compatible master frames (`Master_Dark`, `Master_Flat`, `Master_Bias`) are provided, apply pedestal-safe dark, bias, and flat corrections + `RGGB` debayering. Otherwise, the **blind self-calibration** path linearizes sRGB input, repairs isolated 1-pixel hot/cold spikes, and fits an IRLS radial vignetting model.
3. **Estimate the sky background** (`astro_ai/background.py`): A 24×24 sky grid with IRLS outlier rejection fits a smooth 2D degree-3 polynomial surface per RGB channel to remove light-pollution/moon glow gradients without subtracting extended nebulae.
4. **Optionally align and stack frames** (`astro_ai/pipeline.py`): Multi-frame inputs are registered via phase correlation and combined with 2.5-σ clipped mean stacking.
5. **Detect and repair trails** (`astro_ai/models_arch.py`): `TrailSegNet` proposes candidate regions; connected components must pass size and PCA elongation ($\sqrt{\lambda_{\max}/\lambda_{\min}} \ge 4.5$) checks before 16-bit Telea inpainting and local-noise texture matching.
6. **Denoise conservatively** (`astro_ai/models_arch.py`): `AstroN2NNet` estimates only the noise residual ($\hat{x} = y - f_\theta(y)$), enforced with zero-mean residual centering, a star-core PSF protection mask, and a background peak-overshoot guard.
7. **Present inspectable outputs**: Before/after slider, 400% zoom crop, 6× magnified residual view, processing report, and 8-bit PNG / 16-bit TIFF export.

### Architecture
```mermaid
flowchart LR
    U[User] --> WEB[Gradio + FastAPI web app]
    U --> CLI[Command-line tool]
    U --> APK[Android offline app]
    WEB --> LOAD[Load and normalize image]
    CLI --> LOAD
    LOAD --> CAL{Compatible master frames?}
    CAL -->|Yes| MAST[Dark, bias, and flat calibration]
    CAL -->|No| BLIND[Blind calibration and vignetting estimate]
    MAST --> BG[Robust sky-background model]
    BLIND --> BG
    BG --> MULTI{Multiple frames?}
    MULTI -->|Yes| STACK[Align and sigma-clip stack]
    MULTI -->|No| TRAIL
    STACK --> TRAIL[TrailSegNet candidates]
    TRAIL --> GATE[Geometric size and elongation checks]
    GATE --> REPAIR[Repair verified trail regions]
    REPAIR --> DENOISE[Residual denoising with star-core protection]
    DENOISE --> REVIEW[Before/after, residual, processing report]
    REVIEW --> EXPORT[PNG or 16-bit TIFF]
    REVIEW -. separate exploration feature .-> SKY[Aladin Lite 3D sky map]
```

### Training & Non-Hallucination Verification
- **Stage 1 (`astro_ai/train.py`):** Self-supervised Neighbor2Neighbor + Noise2Noise on `182` calibrated `256×256` patches from `13` Cosmothon targets (`Cocoon`, `Cresent_Nebula`, `Dumbbell`, `Eagle_Nebula`, `Helix`, `Iris`, `Lagoon`, `M101`, `M13`, `M31`, `M51`, `Trifid`, `Wizard_Nebula`).
- **Stage 2 (`astro_ai/train_v2.py`):** Fine-tuned on `288` real aligned `(single noisy subframe, 8-frame sigma-clipped clean stack)` pairs across `12` targets + synthetic phone/DSLR noise (`AstroN2NNet` loss `0.09837 → 0.07017`; `TrailSegNet` loss `0.30666 → 0.15580`).
- **Verification (`python -m astro_ai.verify` → [`astro_ai/outputs/verification_report.json`](astro_ai/outputs/verification_report.json)):**

| Test | Checked Result |
| --- | --- |
| Held-out `M33` single frame vs 40-frame reference stack | PSNR `18.081 → 18.359 dB` (`+0.279 dB`); SSIM `0.2056 → 0.2319`; residual-to-signal gradient correlation `0.0392`; detected stars `17 → 26`; flux conservation ratio `1.0693` (`1` border/noise peak vs 40-frame stack) |
| Blank synthetic Gaussian sky (zero stars) | **`0` false stars invented**; noise std reduced by **`36.13%`** (`0.03498 → 0.02234`); mean shift `0.006637` |
| Held-out `M82` satellite trail removal (synthetic trail) | `1 / 1` trail detected (`IoU = 0.413`); PSNR `34.54 → 40.77 dB` (`+6.23 dB`) |
| Held-out `M82` + `M71` trail pixel/frame metrics (`10` patches) | Pixel Accuracy `99.36%`, Pixel Recall `99.08%`, Frame Recall `8/8 (100%)`, False Positives on clean frames `0` |
| Held-out `M33` star retention (`1024×1024`) | Star Retention Recall `100%` (`16/16` retained, `0` lost, `10` faint stars uncovered) |

---

## 5. What Works Today & What We'd Build Next

### What Works Today
- End-to-end calibration (both master Dark/Flat/Bias FITS and blind smartphone/DSLR photos).
- Polynomial sky-glow/light-pollution gradient removal and linked MTF + Arcsinh auto-stretch.
- Geometrically-gated AI satellite trail removal (`TrailSegNet`) and star-protected AI denoising (`AstroN2NNet`).
- Multi-frame FITS alignment & sigma-clipped stacking.
- Gradio + FastAPI web app with **QR code phone-to-laptop upload**, **400% zoom inspector**, **6× residual view**, and **Aladin Lite 3D sky map** (plus optional Astrometry.net plate-solving).
- Standalone offline Android APK (`releases/AstroPure-AI.apk`) running ONNX models on-device.

### What We'd Build Next
- **Native RAW / DNG support** (`rawpy` / Android `Camera2` DNG) for uncompressed 12/14-bit phone astrophotography.
- **Full Affine / Triangle-Star Registration** (handling field rotation across long alt-az smartphone/telescope sessions).
- **Local Offline Plate-Solver** (bundled star catalog index) so unknown phone photos identify constellations and Messier/NGC objects without internet.
- **Quantized INT8 / GPU-delegate Mobile Models** to cut on-device phone inference time under 2 seconds for 12MP images.

---

## 6. References (Datasets, Papers, APIs, Libraries & Tools)

### Dataset
- **Cosmothon 2026 Provided Astrophotography Dataset**: 24 deep-sky targets (`ZWO ASI533MC Pro`, `GSO 6'' F-5`, `RGGB` 3008×3008 FITS subframes) + `Calibration_frames` (`Master_Bias.fit`, `Master_Dark.fit`, `Master_Flat.fit`) and Siril reference stack (`M33/r_M33_stacked.fit`).

### Research Papers & Methods
- **Noise2Noise**: Lehtinen et al., *Noise2Noise: Learning Image Restoration without Clean Data* (ICML 2018) — <https://arxiv.org/abs/1803.04189>
- **Neighbor2Neighbor**: Huang et al., *Neighbor2Neighbor: Self-Supervised Denoising from Single Noisy Images* (CVPR 2021) — <https://arxiv.org/abs/2101.02824>
- **U-Net**: Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation* (MICCAI 2015) — <https://arxiv.org/abs/1505.04597>
- **Telea Inpainting**: Telea, *An Image Inpainting Technique Based on the Fast Marching Method* (JGT 2004) — <https://doi.org/10.1080/10867651.2004.10487596>

### APIs & External Services
- **Aladin Lite v3 (CDS Strasbourg)** — Interactive all-sky survey viewer (`DSS2`, `Pan-STARRS`, `AllWISE`, `GALEX`): <https://aladin.cds.unistra.fr/AladinLite/doc/>
- **Astrometry.net Web API** — Optional blind plate-solving for phone/DSLR images: <https://nova.astrometry.net/api_help>

### Code Libraries & Frameworks
- **PyTorch**: <https://pytorch.org/>
- **Astropy** (`astropy.io.fits`): <https://www.astropy.org/>
- **OpenCV** (`opencv-python`): <https://opencv.org/>
- **scikit-image** (PSNR / SSIM): <https://scikit-image.org/>
- **NumPy** & **Matplotlib**: <https://numpy.org/> · <https://matplotlib.org/>
- **Gradio** & **FastAPI** / **Uvicorn**: <https://www.gradio.app/> · <https://fastapi.tiangolo.com/>
- **ONNX** & **ONNX Runtime** (Python + Android/WebAssembly): <https://onnxruntime.ai/>
- **python-qrcode**: <https://github.com/lincolnloop/python-qrcode>

### AI & Development Tools Used
- **Google Antigravity** (AI coding assistant used for pipeline implementation, training/verification scripts, Android packaging, and documentation)
- **Siril** (used to generate the dataset's `M33/r_M33_stacked.fit` reference): <https://siril.org/>

---

## 7. Demo Day Checklist (Before Your Turn)
- [ ] Run `python app.py` and verify <http://127.0.0.1:7860> loads cleanly.
- [ ] Keep this `README.md` (with the References list) and `astro_ai/outputs/verification_report.json` open in a tab.
- [ ] Do a full practice run with screen sharing (demo **M33 FITS**, **Phone Night Photo** or **QR Phone Upload**, **M82 Trail Removal**, and the **Android APK**).
- [ ] Check internet, microphone, and camera.
- [ ] Keep a short backup screen recording ready in case of live technical issues.
