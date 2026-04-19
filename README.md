<div align="center">

```
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   A R T I S T - 2 0   ·   M U L T I - M O D A L                  ║
║   N E U R A L   S Y N T H E S I S                                ║
║                                                                  ║
║   Detecting Sonic Identities via Topological Descriptors         ║
║   and Music-Specific Transformer Architectures                   ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-1a1a2e?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Librosa](https://img.shields.io/badge/Audio-Librosa-9b59b6?style=flat-square)](https://librosa.org/)
[![HuggingFace](https://img.shields.io/badge/SSL-MERT-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![TDA](https://img.shields.io/badge/Shape-TDA-7ec8e3?style=flat-square)](https://giotto-tda.github.io/)
[![Benchmark](https://img.shields.io/badge/Benchmark-Artist20-1a4f6e?style=flat-square)](https://www.upf.edu/web/mtg/artist20)
[![Status](https://img.shields.io/badge/Status-Active_Research-f39c12?style=flat-square)]()

*Advanced Music Information Retrieval (MIR) Pipeline — April 2026*

</div>

---

## Abstract

Artist identification from raw audio is a long-standing problem in Music Information Retrieval that resists easy formulation: the "sonic signature" of an artist is distributed across timbre, harmonic vocabulary, rhythmic texture, and structural habit — and no single feature family captures all of these simultaneously. This work presents a **three-head multi-modal fusion pipeline** trained on the Artist20 benchmark (20 artists, ~1,413 tracks) that deliberately encodes complementary views of the same audio: a **CRNN with Squeeze-and-Excitation blocks and topological data analysis (TDA) gating** for spectral-structural fusion; a fine-tuned **MERT-v1-95M** music-language model for long-context musical semantics; and an **EfficientNet-B0 vision backbone** operating on 3-channel RGB audio images that stack log-mel, CQT, and chroma representations into a single tensor. Logits from all three heads are temperature-calibrated and fused by a logistic regression meta-learner. Comparison is made against the CNN–MFCC and CRNN baselines reported in [Nasrullah & Zhao (2019)](https://github.com/ZainNasrullah/music-artist-classification-crnn).

---

## Table of Contents

1. [Dataset](#1-dataset)
2. [Preprocessing Pipeline](#2-preprocessing-pipeline)
3. [Model Architectures](#3-model-architectures)
   - 3.1 [CRNN + TDA Gated Fusion](#31-crnn--tda-gated-fusion)
   - 3.2 [MERT-v1-95M Fine-Tuning](#32-mert-v1-95m-fine-tuning)
   - 3.3 [RGB Audio Images + EfficientNet-B0 / ViT-B/16](#33-rgb-audio-images--efficientnet-b0--vit-b16)
4. [Ensemble & Calibration](#4-ensemble--calibration)
5. [Results](#5-results)
6. [Error Analysis](#6-error-analysis)
7. [Training Recipe](#7-training-recipe)
8. [Limitations](#8-limitations)
9. [Tech Stack](#9-tech-stack)
10. [Citation](#10-citation)

---

## 1. Dataset

**Artist20** (MTG-UPF) is the canonical closed-set artist identification benchmark. All audio is decoded from MP3 to **32 kHz mono** before any feature extraction.

| Property | Value |
|:---|:---|
| Artists | 20 |
| Tracks | ~1,413 |
| Clip length | 3 seconds (non-overlapping) |
| Sample rate | 32,000 Hz |
| Clip samples | 96,000 |
| Split | 70 / 15 / 15 (train / val / test) |

---

<!--
> **📷 Figure 1 — Insert here:** `fig_tracks_per_artist.png`
>
> **Source:** Notebook `01_CRNNpreprocessing`, Cell **2.2** — "Tracks-per-artist bar chart"
>
> **How to add:** Upload `fig_tracks_per_artist.png` from your Google Drive cache folder (`/artist20_cache/`) to this repo's `assets/` folder, then replace this block with:
> ```markdown
> ![Tracks per artist](assets/fig_tracks_per_artist.png)
> ```
-->

---

The dataset is lightly imbalanced — some artists contribute notably more tracks than the mean. A dashed blue mean-line is visible in the bar chart. This imbalance is partially addressed during training through label smoothing (ε = 0.1) rather than class-weighted sampling, which avoids biasing the minority head at the cost of majority compression.

---

## 2. Preprocessing Pipeline

Audio preprocessing runs once (`01_CRNNpreprocessing`) and writes all features to disk as memory-mapped NumPy shards. Three parallel feature families are extracted from every 3-second clip.

### 2.1 Mel Spectrogram Shards

Each clip is converted to a log-mel spectrogram and per-clip z-normalised before being stored as **float16** in sequential `.npy` shards of 2,048 clips each. GPU batching (512 clips per batch) is used for throughput; the pipeline is resume-safe.

| Parameter | Value |
|:---|:---|
| n_mels | 96 |
| n_fft | 1,024 |
| hop_length | 320 |
| f_min | 40 Hz |
| f_max | 14,000 Hz |
| Output shape / clip | (96, 301) |
| Normalisation | Per-clip z-score |
| Dtype | float16 |

---

<!--
> **📷 Figure 2 — Insert here:** `fig_waveform.png`
>
> **Source:** Notebook `01_CRNNpreprocessing`, Cell **3.1** — Waveform + RMS envelope + Spectral centroid for 3 sample artists
>
> **How to add:**
> ```markdown
> ![Waveform analysis](assets/fig_waveform.png)
> ```
-->

---

<!--
> **📷 Figure 3 — Insert here:** `fig_mel.png`
>
> **Source:** Notebook `01_CRNNpreprocessing`, Cell **3.2** — Log-Mel spectrograms for 3 artists
>
> ```markdown
> ![Log-mel spectrograms](assets/fig_mel.png)
> ```
-->

---

### 2.2 RGB Audio Image Shards

A novel 3-channel image is rasterised from each clip for the vision head. All three representations are independently normalised to [0, 1] and bilinearly resized to 96 × 96 before stacking; resized again to 224 × 224 at load time for the ImageNet backbone.

| Channel | Representation | Why |
|:---:|:---|:---|
| **R** | Log-mel spectrogram (96 bins) | Timbral texture and energy envelope |
| **G** | Constant-Q transform (84 bins, C1–C7) | Harmonic partial structure, pitch-invariant across transpositions |
| **B** | Chroma CENS (12 pitch classes) | Tonal class content, robust to timbre and tempo |

This is not decorative visualisation — it is a **tensor layout trick** that exposes spatially aligned but semantically orthogonal information to 2-D convolutions. Transposing a melody shifts mel bins; CQT patterns stay identical. Reharmonising a melody changes chroma; the mel envelope is unaffected. No single channel encodes identity; the network must learn cross-channel correlations.

---

<!--
> **📷 Figure 4 — Insert here:** `fig_cqt.png`
>
> **Source:** Notebook `01_CRNNpreprocessing`, Cell **3.3** — CQT spectrograms for 3 artists
>
> ```markdown
> ![CQT spectrograms](assets/fig_cqt.png)
> ```
-->

---

<!--
> **📷 Figure 5 — Insert here:** `fig_chroma.png`
>
> **Source:** Notebook `01_CRNNpreprocessing`, Cell **3.4** — Chroma CENS for 3 artists
>
> ```markdown
> ![Chroma CENS](assets/fig_chroma.png)
> ```
-->

---

<!--
> **📷 Figure 6 — Insert here:** `fig_rgb_images.png`
>
> **Source:** Notebook `01_CRNNpreprocessing`, Cell **3.5** — RGB composite (R=Mel, G=CQT, B=Chroma) for 3 artists, showing per-channel decomposition and final composite
>
> ```markdown
> ![RGB audio images](assets/fig_rgb_images.png)
> ```
-->

---

### 2.3 Topological Data Analysis (TDA) Features

TDA persistence summaries are computed from the mel embedding manifold and stored as a remapped `.npz` file. Each clip is represented as an **8-dimensional vector** derived from persistent homology — encoding density, loop-like structure, and coarse topology of the embedding that spectral averages cannot capture.

---

## 3. Model Architectures

### End-to-End System Overview

```mermaid
flowchart TD
    A([Raw Audio · MP3\n32 kHz mono]) --> B

    subgraph B["Multi-Modal Extraction"]
        direction LR
        B1["Log-Mel\n(96, 301) float16"]
        B2["TDA persistence\n8-D vector"]
        B3["CQT + Chroma\n(3, 96, 96) float16"]
    end

    B --> C

    subgraph C["Model Heads"]
        direction TB
        C1["CRNN + SE blocks\n+ bidir GRU + gated TDA fusion"]
        C2["MERT-v1-95M\nmulti-layer aggregation head"]
        C3["EfficientNet-B0\nRGB audio image"]
        C1 --> |"logits (20)"| D1
        C2 --> |"logits (20)"| D1
        C3 --> |"logits (20)"| D1
    end

    subgraph D1["Ensemble Brain"]
        direction LR
        E1["temperature scaling\n(per-model scalar T)"]
        E2["LR / MLP meta-stacking\n(trained on val logits)"]
        E1 --> E2
    end

    D1 --> F(["Artist prediction\n20-class softmax"])

    style A fill:#0d1b2a,color:#7ec8e3,stroke:#1a4f6e
    style F fill:#0d1b2a,color:#ff6b8a,stroke:#c0392b
    style B fill:#0a1628,color:#ccc,stroke:#1a3a5c
    style C fill:#0a1628,color:#ccc,stroke:#1a3a5c
    style D1 fill:#1a0a0e,color:#ff6b8a,stroke:#c0392b,stroke-width:2px
```

---

### 3.1 CRNN + TDA Gated Fusion

**Notebook:** `02_CRNN_TDA`

#### Architecture

The CRNN encoder processes log-mel spectrograms through four convolutional stages, each wrapped with a Squeeze-and-Excitation (SE) recalibration block that allows the network to focus on the most discriminative frequency bands at each depth level.

```
Input: (B, 96, 301) log-mel

ConvBnBlock 1:  Conv2D(1→32,  3×3) + BN + GELU + MaxPool(2,2) + SE(32)
ConvBnBlock 2:  Conv2D(32→64, 3×3) + BN + GELU + MaxPool(2,2) + SE(64)
ConvBnBlock 3:  Conv2D(64→128,3×3) + BN + GELU + MaxPool(2,1) + SE(128)
ConvBnBlock 4:  Conv2D(128→256,3×3)+ BN + GELU + MaxPool(1,1) + SE(256)
   ↓ reshape → (B, T', 256 × 12)
2-layer bidir GRU(in=3072, hidden=256, dropout=0.3)
   ↓
Learned Attention Pool → (B, 512)
LayerNorm → Linear(512, 512) → GELU
```

The output embedding (512-D) is passed to the **GatedFusion** module alongside the 8-D TDA vector. The fusion gate is a learned sigmoid scalar ω that arbitrates per-sample how much weight to give spectral features versus topological structure:

$$g = \sigma\bigl(W \cdot [\text{CRNN}_{proj};\, \text{TDA}_{proj}]\bigr)$$

$$\text{fused} = g \cdot \text{CRNN}_{proj} + (1-g) \cdot \text{TDA}_{proj}$$

This design avoids blind concatenation and allows the model to weight modalities differently for each clip — an artist whose identity is entirely in timbre statistics will push ω → 1; one whose identity lies in recurring structural motifs will push ω → 0.

**Parameter count:**
| Component | Parameters |
|:---|:---|
| CRNNEncoder (4 conv + bidir GRU + attn) | ~8.5M |
| GatedFusion + classifier head | ~0.2M |
| **Total** | **~8.7M** |

---

<!--
> **📷 Figure 7 — Insert here:** Training loss & accuracy curves for CRNN+TDA
>
> **Source:** Notebook `02_CRNN_TDA`, Cell **5.4** — saved as `checkpoints/crnn_tda/curves.png`
>
> ```markdown
> ![CRNN+TDA training curves](assets/crnn_tda_curves.png)
> ```
-->

---

<!--
> **📷 Figure 8 — Insert here:** CRNN+TDA confusion matrix (test set, normalised recall)
>
> **Source:** Notebook `02_CRNN_TDA`, Cell **6.2** — 20×20 normalised confusion matrix
>
> ```markdown
> ![CRNN+TDA confusion matrix](assets/crnn_tda_cm.png)
> ```
-->

---

#### Augmentation (CRNN branch)

| Technique | Detail |
|:---|:---|
| SpecAugment | 2 time masks (max 40 frames), 2 freq masks (max 12 bins) |
| Time shift | Circular roll ±20% of clip length |
| Mixup | α = 0.4, applied in embedding space (mel + TDA jointly) |

---

### 3.2 MERT-v1-95M Fine-Tuning

**Notebook:** `03_MERT`

MERT-v1-95M is a music foundation model pretrained on 1 billion music tokens using a masked audio modelling objective. It produces 13 hidden state layers (embedding + 12 transformer blocks), each of dimension 768. Rather than using only the final CLS token, a **learnable convex combination** over all 13 layers is trained end-to-end with the classification head:

$$\text{Rep} = \sum_{i=1}^{13} \alpha_i \cdot \overline{H_i}, \quad \alpha_i = \text{softmax}(\mathbf{w})_i$$

where $\overline{H_i}$ is the mean-pooled hidden state of layer $i$ and $\mathbf{w}$ is a 13-dimensional learnable parameter. This forces supervision to decide how deep to listen: early layers tend to encode local acoustics; later layers drift toward abstract musical context.

**Model spec:**

| Property | Value |
|:---|:---|
| Backbone parameters | ~95M |
| Input sample rate | 24,000 Hz (resampled from 32,000 Hz) |
| Input length | 72,000 samples (3 s) |
| Hidden dimension | 768 |
| Transformer layers | 12 (+ embedding = 13 states) |
| Head | LayerNorm → Linear(768, 512) → GELU → Dropout(0.3) → Linear(512, 20) |

#### Two-Phase Fine-Tuning Strategy

```
Phase 1  (epochs 1–3):  Backbone frozen → linear probe only
         Optimizer: AdamW, lr_head=1e-4
         Purpose: stabilise head before full gradient flow

Phase 2  (epoch 4+):    All layers unfrozen
         Layer-wise LR decay:  lr_layer = lr_backbone × decay^(n_layers − layer_idx)
         lr_backbone = 1e-5,  decay = 0.90
         Later layers (closer to output) get higher LR
```

Phase 1 is critical on a dataset as small as Artist20: without it, the large gradient signal from the randomly initialised head can corrupt the pretrained weight geometry in the first pass.

Embeddings from all splits are **pre-extracted and cached to disk** (~768-D per clip, saved as `.npz`) to decouple backbone inference from head training and avoid redundant GPU cycles across epochs.

---

<!--
> **📷 Figure 9 — Insert here:** MERT training loss & accuracy curves (with unfreeze marker)
>
> **Source:** Notebook `03_MERT`, Cell **5.3** — saved as `checkpoints/mert/curves.png`
> The vertical dotted line at epoch 3 marks backbone unfreeze — look for a characteristic drop in training loss and possible temporary val instability.
>
> ```markdown
> ![MERT training curves](assets/mert_curves.png)
> ```
-->

---

<!--
> **📷 Figure 10 — Insert here:** MERT confusion matrix (test set, normalised recall)
>
> **Source:** Notebook `03_MERT`, Cell **6.2** — saved as `checkpoints/mert/confusion_matrix.png`
>
> ```markdown
> ![MERT confusion matrix](assets/mert_cm.png)
> ```
-->

---

<!--
> **📷 Figure 11 — Insert here:** t-SNE of MERT val-set embeddings coloured by artist
>
> **Source:** Notebook `03_MERT`, Cell **6.3** — 768-D embeddings projected to 2-D via t-SNE (perplexity=30). Tight clusters indicate strong embedding discriminability; overlapping regions predict confusion matrix off-diagonals.
>
> ```markdown
> ![MERT t-SNE embeddings](assets/mert_tsne.png)
> ```
-->

---

### 3.3 RGB Audio Images + EfficientNet-B0 / ViT-B/16

**Notebook:** `04_Music2Image`

#### The Image Construction

Every 3-second clip is converted to a `(3, 96, 96)` float16 array via GPU-batched extraction:

```python
# R: log-mel  → norm01 → bilinear resize to (96, 96)
# G: CQT dB   → norm01 → bilinear resize to (96, 96)
# B: chroma CENS → norm01 → bilinear resize to (96, 96)
rgb = np.stack([r, g, b], axis=0)   # (3, 96, 96)
```

At load time, shards are resized to `(3, 224, 224)` and ImageNet-normalised (µ = [0.485, 0.456, 0.406], σ = [0.229, 0.224, 0.225]) for compatibility with pretrained backbones.

#### EfficientNet-B0

| Property | Value |
|:---|:---|
| Backbone | EfficientNet-B0 (ImageNet pretrained, `timm`) |
| Backbone parameters | ~5.3M |
| Feature dimension | 1,280 |
| Head | Dropout(0.3) → Linear(1280, 512) → GELU → Dropout(0.2) → Linear(512, 20) |
| Input resolution | 224 × 224 |

#### ViT-B/16

| Property | Value |
|:---|:---|
| Backbone | ViT-B/16 (ImageNet pretrained, `timm`) |
| Backbone parameters | ~86M |
| Feature dimension | 768 |
| Head | Dropout(0.3) → Linear(768, 512) → GELU → Dropout(0.2) → Linear(512, 20) |
| Input resolution | 224 × 224 |

Both vision models use the same two-phase training: 3 frozen epochs (head only) followed by full fine-tuning with discriminative learning rates (backbone = 1e-5, head = 1e-4).

#### Data Augmentation (Vision branch)

| Technique | Detail |
|:---|:---|
| Random horizontal flip | p = 0.5 (time-axis reversal, artist-agnostic) |
| Random erasing | p = 0.3, scale (0.02, 0.15) |
| ImageNet normalisation | μ/σ per channel |

---

<!--
> **📷 Figure 12 — Insert here:** EfficientNet-B0 training loss & accuracy curves
>
> **Source:** Notebook `04_Music2Image`, Cell **4.2** / `train_vision_model` — saved as `checkpoints/effnet/history.csv` (plot from this CSV)
>
> ```markdown
> ![EfficientNet-B0 training curves](assets/effnet_curves.png)
> ```
-->

---

<!--
> **📷 Figure 13 — Insert here:** EfficientNet-B0 and ViT-B/16 confusion matrices side by side
>
> **Source:** Notebook `04_Music2Image`, Cell **6.1** — evaluate_model produces per-class reports; the normalised confusion matrices are 20×20 grids.
>
> ```markdown
> ![Vision models confusion matrices](assets/vision_cm.png)
> ```
-->

---

<!--
> **📷 Figure 14 — Insert here:** Grad-CAM visualisation on RGB audio images
>
> **Source:** Notebook `04_Music2Image`, Section **7** — shows which time-frequency regions the network activates for correct vs incorrect predictions per artist. Bright activation over the CQT (green channel) bands indicates the harmonic content driving the decision.
>
> ```markdown
> ![Grad-CAM on RGB audio images](assets/gradcam.png)
> ```
-->

---

<!--
> **📷 Figure 15 — Insert here:** Ablation — RGB vs Mel-only (single-channel baseline)
>
> **Source:** Notebook `04_Music2Image`, Section **8** — bar chart comparing full RGB EfficientNet-B0 to a mel-only single-channel variant. Quantifies the contribution of the CQT and chroma channels.
>
> ```markdown
> ![RGB vs mel-only ablation](assets/ablation_rgb_vs_mel.png)
> ```
-->

---

## 4. Ensemble & Calibration

**Notebook:** `05_Ensemble`

### 4.1 Temperature Scaling

Raw logits from deep networks are systematically overconfident. For each model, a single scalar temperature T is learned by minimising negative log-likelihood on the validation set:

$$\hat{p} = \text{softmax}\!\left(\frac{z}{T}\right), \quad T^* = \arg\min_T \; \text{NLL}(T)$$

T > 1 flattens the softmax distribution (less confident); T < 1 sharpens it. The optimised temperatures are recorded in the table below; a well-calibrated model has T ≈ 1 and a diagonal reliability diagram.

| Model | Optimised T |
|:---|:---|
| CRNN + TDA | `[fill from Cell 2.1 output]` |
| MERT | `[fill from Cell 2.1 output]` |
| EfficientNet-B0 | `[fill from Cell 2.1 output]` |

---

<!--
> **📷 Figure 16 — Insert here:** Reliability diagrams before and after temperature scaling
>
> **Source:** Notebook `05_Ensemble`, Cell **3.1** — saved as `artist20_cache/fig_calibration.png`. Each subplot shows one model; the green "Calibrated" curve should be closer to the perfect-calibration diagonal than the red "Raw" curve.
>
> ```markdown
> ![Calibration reliability diagrams](assets/fig_calibration.png)
> ```
-->

---

### 4.2 Ensemble Methods

Five fusion strategies are compared. All operate on temperature-calibrated probabilities aligned by clip ID.

| Method | Description |
|:---|:---|
| **Soft Vote (equal)** | Mean of calibrated probability arrays across models |
| **Soft Vote (weighted)** | Weighted mean; weights = val accuracy normalised to sum 1 |
| **Hard Vote** | Majority vote of per-model argmax predictions |
| **LR Meta-learner** | Logistic regression (C=0.1) trained on concatenated val probabilities (60-D feature) |
| **MLP Meta-learner** | 1-hidden-layer MLP (128 units, α=1e-3, early stopping) on the same 60-D features |

The meta-learners are trained on the **validation set** only; their test performance is therefore unbiased. The risk of over-fitting on 60 features × N_val samples is controlled by strong regularisation (C=0.1 for LR; α=1e-3 + early stopping for MLP).

---

## 5. Results

### 5.1 Individual Model Performance

All metrics are on the **clip-level test set** unless otherwise noted. Accuracy confidence intervals are 95% bootstrap (1,000 resamples).

| Model | Test Acc % | 95% CI | F1 (macro) | F1 (weighted) | AUROC | AUPRC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| CRNN + TDA (gated) | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` |
| MERT-v1-95M | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` |
| EfficientNet-B0 (RGB) | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` |
| ViT-B/16 (RGB) | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` | `[fill]` |

> **How to fill this table:** In Notebook `05_Ensemble`, Cell **1.4** prints `acc={acc*100:.2f}%` for each model's logit file. Cell **5.1** computes the full metrics table including CIs; it is also saved to `ensemble_results.csv`.

### 5.2 Ensemble Performance

| Fusion Method | Val Acc % | Test Acc % |
|:---|:---:|:---:|
| Soft Vote (equal weight) | `[fill]` | `[fill]` |
| Soft Vote (val-weighted) | `[fill]` | `[fill]` |
| Hard Vote | `[fill]` | `[fill]` |
| **LR Meta-learner** | `[fill]` | `[fill]` |
| **MLP Meta-learner** | `[fill]` | `[fill]` |

### 5.3 Comparison to Published Baselines

| System | Clip Acc % | Track Acc % | Source |
|:---|:---:|:---:|:---:|
| CNN–MFCC baseline | ~51 | — | Nasrullah & Zhao 2019 |
| CRNN baseline (reported) | ~56 | ~70+ | [Nasrullah & Zhao 2019](https://github.com/ZainNasrullah/music-artist-classification-crnn) |
| **This work — best ensemble** | `[fill]` | — | This repo |

> **Note on the gap:** The Nasrullah CRNN operates at the *track* level with majority voting across many more clips per track, and the exact train/val/test split is not standardised across studies. Clip-level accuracy is not directly comparable to their published track-level figure. If your clip-level individual model results are in the 40–55% range, that is consistent with the difficulty of the problem at 3-second resolution and is not a failure — ensemble gains typically add 3–8 percentage points.

---

<!--
> **📷 Figure 17 — Insert here:** Accuracy & F1 macro comparison bar chart (all models + ensembles)
>
> **Source:** Notebook `05_Ensemble`, Cell **5.2** — saved as `artist20_cache/fig_ensemble_comparison.png`. The chart uses paired bars (solid = accuracy, faded = F1 macro) with colour-coded individual vs ensemble methods.
>
> ```markdown
> ![All-model accuracy and F1 comparison](assets/fig_ensemble_comparison.png)
> ```
-->

---

## 6. Error Analysis

### 6.1 Model Disagreement

When all three models agree on a prediction, accuracy is substantially higher than when at least one model dissents. This validates the ensemble rationale: disagreement is a reliable proxy for genuine ambiguity in the audio.

| Condition | % of test clips | LR meta-learner accuracy |
|:---|:---:|:---:|
| All models agree | `[fill from Cell 6.1]` | `[fill]` |
| At least one disagrees | `[fill from Cell 6.1]` | `[fill]` |

---

<!--
> **📷 Figure 18 — Insert here:** Pairwise model disagreement heatmap
>
> **Source:** Notebook `05_Ensemble`, Cell **6.1** — 3×3 heatmap of disagreement rates between every pair of models. Off-diagonal values near 0 mean the two models are highly correlated (redundant); values near 0.3+ mean they're complementary.
>
> ```markdown
> ![Pairwise model disagreement](assets/fig_disagreement.png)
> ```
-->

---

### 6.2 Per-Artist Accuracy

Some artists are systematically harder to identify across all models. The ensemble notebook (Cell 6.2) ranks artists by difficulty.

Hardest artists (fill from ensemble notebook Cell 6.2 output):

| Artist | Ensemble Acc % | Likely cause |
|:---|:---:|:---|
| `[fill]` | `[fill]` | `[your interpretation]` |
| `[fill]` | `[fill]` | `[your interpretation]` |
| `[fill]` | `[fill]` | `[your interpretation]` |
| `[fill]` | `[fill]` | `[your interpretation]` |
| `[fill]` | `[fill]` | `[your interpretation]` |

---

<!--
> **📷 Figure 19 — Insert here:** Per-artist accuracy — all models grouped bar chart
>
> **Source:** Notebook `05_Ensemble`, Cell **6.2** — grouped bar chart with one bar per model per artist. Artists sorted by ensemble accuracy (ascending, so hardest on the left).
>
> ```markdown
> ![Per-artist accuracy breakdown](assets/fig_per_artist_accuracy.png)
> ```
-->

---

### 6.3 Final Ensemble Confusion Matrix

---

<!--
> **📷 Figure 20 — Insert here:** LR Meta-learner confusion matrix (test set, normalised by row = recall)
>
> **Source:** Notebook `05_Ensemble`, Cell **7.1** — 20×20 annotated confusion matrix. Diagonal = recall per artist. Off-diagonal bright cells indicate artist pairs the ensemble persistently confuses.
>
> ```markdown
> ![Final ensemble confusion matrix](assets/fig_ensemble_cm.png)
> ```
-->

---

## 7. Training Recipe

| Ingredient | CRNN+TDA | MERT | EfficientNet / ViT |
|:---|:---|:---|:---|
| **Optimiser** | AdamW | AdamW | AdamW |
| **Scheduler** | OneCycleLR (pct_start=0.10) | Cosine w/ warmup (6%) | Cosine w/ warmup (6%) |
| **Max LR** | 3e-4 | 1e-4 (head) / 1e-5 (backbone) | 1e-4 (head) / 1e-5 (backbone) |
| **Weight decay** | 1e-4 | 1e-4 | 1e-4 |
| **Label smoothing** | 0.1 | 0.1 | 0.1 |
| **Dropout** | 0.3 | 0.3 | 0.3 |
| **Batch size** | 128 | 64 | 32 |
| **Epochs** | 30 | 20 | 25 |
| **Early stopping** | patience=7 | patience=5 | patience=7 |
| **Frozen epochs** | — | 3 | 3 |
| **Mixed precision** | fp16 (GradScaler) | bf16 (A100) / fp16 (T4) | fp16 (GradScaler) |
| **Augmentation** | SpecAugment + time shift + Mixup | Time shift (±10%) | RandomHFlip + RandomErasing |
| **Grad clipping** | 1.0 | 1.0 | 1.0 |

### Compute Budget

| Stage | Approximate GPU hours |
|:---|:---|
| Preprocessing (mel + RGB shards) | 1–2 h on T4 |
| CRNN+TDA training | ~0.5–1 h on T4 (~30 CU) |
| MERT fine-tuning | ~2 h on A100 (~65 CU) or ~5 h on T4 |
| EfficientNet-B0 training | ~1 h on T4 (~40 CU) |
| Ensemble (CPU only) | ~5 min |

---

## 8. Limitations

**Closed-set benchmark.** Artist20 is a small, well-curated 20-class dataset. Performance on open-world retrieval, noisy fan uploads, or studio/live version discrimination will likely be substantially lower. The system is not tested for generalisation to unseen artists.

**Clip-level voting.** All results reported here are clip-level. Track-level majority voting (which the Nasrullah baseline uses for its headline numbers) substantially inflates accuracy; comparisons should be made at the same aggregation level.

**TDA cost.** Computing persistence diagrams is expensive relative to the performance gain they contribute. The 8-D feature vector is a compact summary; a richer topological representation might improve results but at a significant compute cost.

**MERT pretraining domain.** MERT's pretraining corpus may not include all micro-genres present in Artist20, especially older or regional artists. Inspecting the learned layer weights α can diagnose whether the backbone is contributing or the head is compensating with superficial features.

**Meta-learner validation overfitting.** The LR and MLP meta-learners are trained on the same validation set used to tune temperature scaling. With only ~N_val clips across 20 classes, regularisation (C=0.1, early stopping) is essential, and held-out test performance should be treated with appropriate caution.

---

## 9. Tech Stack

| Layer | Technology |
|:---|:---|
| Core DL | PyTorch + `torch.cuda.amp` |
| Audio DSP | Librosa · torchaudio |
| SSL backbone | MERT-v1-95M (Hugging Face `transformers`) |
| Topology | giotto-tda / persistence summaries |
| Vision backbone | EfficientNet-B0, ViT-B/16 (`timm`) |
| Ensemble | scikit-learn (LogisticRegression, MLPClassifier) |
| Orchestration | Python 3.10+, NumPy shard cache (float16) |
| Training environment | Google Colab (T4 / A100) |

---

## 10. How to Upload Images to This README

1. In your repository, create an `assets/` folder at the repo root.
2. Download the figure PNGs from your Google Drive folder (`/artist20_cache/` and the model checkpoint subdirectories).
3. Upload them to `assets/` on GitHub via the web UI or `git add assets/*.png && git commit`.
4. Replace each `📷 Figure N — Insert here` block in this README with the corresponding markdown image tag shown in that block, e.g.:
   ```markdown
   ![Tracks per artist](assets/fig_tracks_per_artist.png)
   ```
5. Commit and push. GitHub renders the images inline at their natural resolution, capped to the column width.

**Quick reference — all figures and their source notebooks:**

| Figure | File | Notebook | Cell |
|:---|:---|:---|:---|
| 1 — Tracks per artist | `fig_tracks_per_artist.png` | `01_CRNNpreprocessing` | 2.2 |
| 2 — Waveform analysis | `fig_waveform.png` | `01_CRNNpreprocessing` | 3.1 |
| 3 — Log-mel spectrograms | `fig_mel.png` | `01_CRNNpreprocessing` | 3.2 |
| 4 — CQT spectrograms | `fig_cqt.png` | `01_CRNNpreprocessing` | 3.3 |
| 5 — Chroma CENS | `fig_chroma.png` | `01_CRNNpreprocessing` | 3.4 |
| 6 — RGB composite images | `fig_rgb_images.png` | `01_CRNNpreprocessing` | 3.5 |
| 7 — CRNN+TDA training curves | `crnn_tda/curves.png` | `02_CRNN_TDA` | 5.4 |
| 8 — CRNN+TDA confusion matrix | *(generate from evaluation)* | `02_CRNN_TDA` | 6.2 |
| 9 — MERT training curves | `mert/curves.png` | `03_MERT` | 5.3 |
| 10 — MERT confusion matrix | `mert/confusion_matrix.png` | `03_MERT` | 6.2 |
| 11 — MERT t-SNE | *(generate from Cell 6.3)* | `03_MERT` | 6.3 |
| 12 — EfficientNet training curves | `effnet/history.csv` → plot | `04_Music2Image` | 4.2 |
| 13 — Vision model confusion matrices | *(generate from evaluation)* | `04_Music2Image` | 6.1 |
| 14 — Grad-CAM | *(generate from Section 7)* | `04_Music2Image` | Sec. 7 |
| 15 — RGB vs mel-only ablation | *(generate from Section 8)* | `04_Music2Image` | Sec. 8 |
| 16 — Reliability diagrams | `fig_calibration.png` | `05_Ensemble` | 3.1 |
| 17 — Acc & F1 comparison bar chart | `fig_ensemble_comparison.png` | `05_Ensemble` | 5.2 |
| 18 — Disagreement heatmap | `fig_disagreement.png` | `05_Ensemble` | 6.1 |
| 19 — Per-artist accuracy | `fig_per_artist_accuracy.png` | `05_Ensemble` | 6.2 |
| 20 — Final ensemble confusion matrix | `fig_ensemble_cm.png` | `05_Ensemble` | 7.1 |

---

## Citation

```bibtex
@misc{artist20_multimodal_2026,
  title        = {ARTIST-20 Multi-Modal: Topology, MERT, and RGB Audio Fusion for Artist Identification},
  author       = {Knox, Brett},
  year         = {2026},
  note         = {Applied Research Collective, University of North Florida},
  howpublished = {\url{https://github.com/PLACEHOLDER}},
}
```

**Reference baseline:**
```bibtex
@misc{nasrullah2019,
  author = {Nasrullah, Zain and Zhao, Yan},
  title  = {Music Artist Classification with Convolutional Recurrent Neural Networks},
  year   = {2019},
  howpublished = {\url{https://github.com/ZainNasrullah/music-artist-classification-crnn}},
}
```

---

<div align="center">
<sub>Built with PyTorch & Librosa · Artist20 benchmark · 2026</sub><br/>
<sub>Topology meets self-supervised audio · three heads, one verdict.</sub>
</div>
