<div align="center">

<br/>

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
[![License](https://img.shields.io/badge/License-TBD-555?style=flat-square)]()

<br/>

*Advanced Music Information Retrieval (MIR) Pipeline — April 2026*

</div>

---

## The Question

In artist classification, **spectral averages flatten identity**. MFCC-heavy baselines excel at timbral texture but often miss the *geometry* of loops, the *semantics* of musical phrasing, and the *harmonic scaffolding* that survives transposition. This project asks whether a **three-view fusion** — topology, self-supervised audio language, and pitch-invariant vision — can recover discography-level signatures that flat CNNs leave on the cutting-room floor.

---

## Core Hypothesis

Traditional pipelines treat a clip as a bag of coefficients. **ARTIST-20 Multi-Modal** instead fuses three complementary *cognitive views* of the same 3-second window:

| View | Signal | What it should catch |
|:---|:---|:---|
| **Structural geometry** | Persistence summaries from Topological Data Analysis (TDA) | Recurrent motifs, loop-like density, coarse shape of the embedding manifold |
| **Semantic context** | **MERT** (~95M params), pretrained on large-scale music audio | Long-context musical syntax beyond local spectra |
| **Visual texture** | CQT + chroma stacked as **RGB** for an ImageNet backbone | Pitch-invariant harmonic “texture” — delay tails vs. palm-muted chugs |

The ensemble hypothesis: **no single head owns “artist”**; the decision boundary lives at the intersection of shape, semantics, and harmonic layout.

---

## End-to-End Architecture

Raw MP3s are decoded to **32 kHz mono**, windowed into analysis clips, then processed by three heads whose logits feed a **temperature-calibrated meta-learner** (stacking MLP).

```mermaid
flowchart TD
    A([Raw Audio · MP3\n32 kHz mono]) --> B

    subgraph B["Multi-Modal Extraction"]
        direction LR
        B1["Log-Mel\nspectral timbre"]
        B2["TDA persistence\n8-D topological shape"]
        B3["CQT + chroma\npitch-invariant texture"]
    end

    B --> C

    subgraph C["Model Heads"]
        direction TB
        C1["CRNN + SE blocks\n+ gated fusion"]
        C2["MERT transformer\nlayer aggregation"]
        C3["EfficientNet-B0\nRGB audio image"]
        C1 --> |logits| D1
        C2 --> |logits| D1
        C3 --> |logits| D1
    end

    subgraph D1["Ensemble Brain"]
        direction LR
        E1["temperature scaling"]
        E2["MLP meta-stacking"]
        E1 --> E2
    end

    D1 --> F(["Artist prediction\nTop-1 · Top-5"])

    style A fill:#0d1b2a,color:#7ec8e3,stroke:#1a4f6e
    style F fill:#0d1b2a,color:#ff6b8a,stroke:#c0392b
    style B fill:#0a1628,color:#ccc,stroke:#1a3a5c
    style C fill:#0a1628,color:#ccc,stroke:#1a3a5c
    style D1 fill:#1a0a0e,color:#ff6b8a,stroke:#c0392b,stroke-width:2px
```

---

## Five-Stage Operational Pipeline

```mermaid
flowchart LR
    S1([01 · Preprocess]) --> S2([02 · CRNN–TDA])
    S2 --> S3([03 · MERT-v1])
    S3 --> S4([04 · Music2Img])
    S4 --> S5([05 · Ensemble])

    style S1 fill:#1a1a2e,stroke:#333,color:#ccc
    style S5 fill:#1a0a0e,color:#ff6b8a,stroke:#c0392b,stroke-width:2px
```

Stages map cleanly to **cacheable artifacts**: mel shards, topological feature tables, transformer embeddings, RGB tensors, and finally stacked logits + calibrated fusion weights.

---

## Component Deep-Dive

### 1 · Gated fusion (CRNN × TDA)

Instead of blind concatenation, a **soft modality gate** learns a per-sample scalar **ω ∈ (0,1)** that reweights spectral (CRNN) vs. structural (TDA) pathways. Intuition: some artists telegraph identity through *timbre statistics*; others through *persistent geometry* in embedding space — the gate lets the model arbitrate **per clip**, not globally.

### 2 · MERT with multi-layer aggregation

CLS-only pooling throws away layer-wise specialization. We use a **learned convex combination** over transformer layers:

$$
\text{Rep} = \sum_{i=1}^{L} \alpha_i \cdot \text{Layer}_i, \quad \alpha_i \ge 0,\ \sum_i \alpha_i = 1
$$

Early layers tend to track local acoustics; late layers drift toward abstract musical context. The weighted sum is a **differentiable mixer** that lets supervision decide how deep to listen.

### 3 · RGB audio image (224 × 224)

We rasterize synchronized representations into pseudo-color for an ImageNet-initialized backbone:

| Channel | Content | Role |
|:---:|:---|:---|
| **R** | Log-mel spectrogram | Energy & timbral envelope |
| **G** | Constant-Q transform (CQT) | Harmonic spacing / partial structure |
| **B** | Chroma-CENS | Tonal class content, transposition-robust |

This is deliberately **not** “pretty viz” — it is a **tensor layout trick** that lets 2-D convolutions exploit spatial inductive biases on *joint* time–frequency structure.

---

## Experimental Benchmarks

**Dataset:** [Artist20](https://www.upf.edu/web/mtg/artist20) — ~1,413 tracks, **20** artists (canonical MIR artist-ID task).  
**Reporting:** clip-level accuracy (window votes), track-level accuracy (aggregation policy TBD in paper), macro **F1**, and rough **compute units (CU)** for budget transparency.

> Values marked **TBD** are placeholders on the training frontier; swap them as runs complete.

<table>
<thead>
<tr>
<th align="left">Model</th>
<th align="center">Acc (clip)</th>
<th align="center">Acc (track)</th>
<th align="center">F1</th>
<th align="center">CU</th>
<th align="left">Status</th>
</tr>
</thead>
<tbody>
<tr>
<td>Baseline · CNN–MFCC</td>
<td align="center">TBD</td>
<td align="center">TBD</td>
<td align="center">TBD</td>
<td align="center">TBD</td>
<td>Done</td>
</tr>
<tr>
<td><strong>CRNN + TDA gated</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center">30</td>
<td>Training</td>
</tr>
<tr>
<td><strong>MERT-v1 (~95M)</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center">65</td>
<td>Tuning</td>
</tr>
<tr>
<td><strong>RGB-vision · EfficientNet-B0</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center">40</td>
<td>Done</td>
</tr>
<tr>
<td><strong>Final ensemble</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center"><strong>TBD</strong></td>
<td align="center">—</td>
<td>Pending</td>
</tr>
</tbody>
</table>

---

## Training & Regularization Recipe

| Ingredient | Setting |
|:---|:---|
| **Augmentation** | Mixup (α = 0.4), SpecAugment, time shift |
| **Optimizer** | AdamW |
| **Scheduler** | OneCycleLR |
| **Regularization** | Label smoothing (0.1), dropout (0.3), early stopping (patience 7) |
| **Precision** | `torch.amp`: **bfloat16** on A100-class, **fp16** on T4-class |

---

## Data Layout (Google Drive–style)

Typical mount for Colab / remote training (adjust paths to your workspace):

```mermaid
flowchart TB
    R[("/MyDrive/Music Classification data/")] --> A["artist20/\nraw MP3 · 32 kHz"]
    R --> C["artist20_cache/\nmel · RGB shards · .npy"]
    C --> K["checkpoints/"]
    K --> K1["crnn_tda/"]
    K --> K2["mert/"]
    K --> K3["vision/"]

    style R fill:#0d1b2a,color:#7ec8e3,stroke:#1a4f6e
    style K fill:#1a0a0e,color:#ff6b8a,stroke:#c0392b,stroke-width:2px
```

---

## Limitations (Read This Before Tweeting SOTA)

- **Benchmark scope:** Artist20 is a *small* closed-set; gains may not port to open-world retrieval or noisy user uploads.
- **TDA cost:** Persistence features are not free — pipeline complexity trades for interpretable shape signals.
- **Pretrain domain shift:** MERT’s pretraining corpus may not align with every micro-genre in Artist20; probe layer-wise weights for collapse.
- **Track aggregation:** Clip voting schemes can inflate or deflate track metrics; document your policy alongside headline numbers.

---

## Forward Directions

- **Multi-task auxiliary head** — e.g., genre prediction as a representation regularizer.
- **Interpretability** — Captum + Grad-CAM on the RGB head to localize *which* harmonic bins fire for a given artist hypothesis.
- **Edge path** — post-training quantization of the CRNN–TDA branch for on-device scoring.

---

## Tech Stack

| Layer | Technology |
|:---|:---|
| Core DL | PyTorch · `torch.amp` |
| Audio DSP | Librosa · (optional) torchaudio |
| SSL backbone | MERT (music foundation model ecosystem) |
| Topology | giotto-tda / Ripser-style pipelines *(implementation-specific)* |
| Vision head | EfficientNet-B0 (ImageNet init) |
| Orchestration | Python 3.10+, NumPy shard cache |

---

## Contributors

<div align="center">

**Lead architect & researcher**

| Name | Affiliation |
|:---|:---|
| **Brett Knox** | Applied Research Collective · University of North Florida (UNF) |

</div>

---

## Citation (starter BibTeX)

Replace `url`, `note`, and `title` with your venue / preprint when available:

```bibtex
@misc{artist20_multimodal_2026,
  title        = {ARTIST-20 Multi-Modal: Topology, MERT, and RGB Audio Fusion},
  author       = {Knox, Brett},
  year         = {2026},
  note         = {Applied Research Collective, UNF},
  howpublished = {\url{https://github.com/PLACEHOLDER}},
}
```

---

<div align="center">
<sub>Built with PyTorch & Librosa · Artist20 benchmark · 2026</sub><br/>
<sub>Topology meets self-supervised audio · three heads, one verdict.</sub>
</div>

<br/>

<!-- ASCII-only easter egg: select the bird below in a monospace font -->
<details>
<summary><strong>🪺 Open the nest (ASCII easter egg)</strong></summary>

<pre align="center">
                 ___
              .='   '=.
             /  o   o  \
            (    >v<    )        ARTIST-20
            \  \___/  /         multi-modal
              '._/\_,'          corvid courier
                 ||
    ~~^~^~^~^~^~^~||~^~^~^~^~^~^~~
</pre>


```mermaid
%%{init: {'theme':'dark','themeVariables': {'primaryColor':'#1a0a0e','primaryTextColor':'#ff6b8a','lineColor':'#7ec8e3'}}}%%
mindmap
  root((ARTIST-20))
    Shape
      TDA
      persistence
    Sound
      MERT
      layer-mix
    Sight
      RGB CQT
      chroma mel
    Fuse
      temp scale
      meta MLP
```

<sub>If your renderer ignores <code>&lt;details&gt;</code>, you still get the diagram above as a consolation prize.</sub>

</details>
