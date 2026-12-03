
# ♻️ EcoSort AI: Computer Vision for Waste Classification & Recyclability Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**EcoSort AI** is a lightweight, real-time computer vision and Retrieval-Augmented Generation (RAG) system designed to automate waste classification, minimize recycling contamination, and provide verifiable, source-cited disposal instructions based on approved local recycling guidelines.

Developed by **Team Visionary AI** as part of the **Samsung Innovation Campus (SIC) AI Course Capstone Project**.

---

## 📋 Table of Contents

- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Dataset Curation & Leakage Prevention](#-dataset-curation--leakage-prevention)
- [Model, Evaluation & Performance Targets](#-model-evaluation--performance-targets)
- [Safety Logic & RAG Guidance Engine](#-safety-logic--rag-guidance-engine)
- [Project Structure](#-project-structure)
- [Installation & Quick Start](#-installation--quick-start)
- [Team Visionary AI](#-team-visionary-ai)
- [License & Acknowledgments](#-license--acknowledgments)

---

## ✨ Key Features

- **6-Class Automated Classification:** Identifies **Cardboard, Glass, Metal, Paper, Plastic, and Trash** using a fine-tuned `MobileNetV2` backbone.
- **Leakage-Free Dataset Pipeline:** Uses **Perceptual Hashing (`pHash`)** across the combined public datasets *before* splitting to eliminate both exact and resized near-duplicates.
- **Real-World Generalization Check:** Evaluated separately on a standalone set of **300 custom smartphone images** (50 per class) captured under real-world lighting and backgrounds.
- **Low-Confidence `"Unsure"` Fallback:** Applies a softmax confidence threshold (default `0.65`, tuned on the validation set) to flag blurry or out-of-distribution items instead of giving misleading recycling advice.
- **RAG-Powered Disposal Guidance:** Retrieves rules from approved local recycling guidelines and generates disposal steps with explicit **source citations**.
- **Edge & CPU Ready:** Targets fast single-image CPU inference (**< 100 ms/image**) for deployment on Hugging Face Spaces.

---

## 🏗️ System Architecture

```text
[Input Image]
      │
      ▼
[Preprocessing (224×224, ImageNet Norm)]
      │
      ▼
[MobileNetV2 Classifier (PyTorch)]
      │
      ├──► Max Confidence < 0.65 ──► ⚠️ "Unsure" Response (request a clearer photo)
      │
      └──► Max Confidence ≥ 0.65 ──► Predicted Class + Confidence Score
                                            │
                                            ▼
                                 [Local Recycling Rules]
                                            │
                                            ▼
                         [RAG Engine (FAISS + Local Guidelines)]
                                            │
                                            ▼
                     ♻️ Recyclability Status + Cited Disposal Steps
```

---

## 🗂️ Dataset Curation & Leakage Prevention

To ensure high generalization and zero data leakage between training and evaluation sets, the data pipeline follows strict curation rules:

- **Public Benchmarks Merged:** Combines TrashNet (~2,527 images) and the Garbage Classification dataset, standardized into 6 unified categories.
- **Perceptual Deduplication (pHash):** MD5 hashing misses resized or recompressed copies across datasets. We apply perceptual hashing (`imagehash.phash`) across the merged pool *before* splitting to remove near-identical images.
- **Stratified Splitting:** Cleaned public data is split 70% Train / 15% Validation / 15% Public Test (fixed `split.csv`, seed 42) and hosted on Hugging Face Datasets.
- **Standalone Custom Real-World Benchmark (`real_world_test`):** The team captured and verified 300 original waste photos (50 per class) with smartphones in varied indoor/outdoor environments. These images are held out from training and reported separately.

| Dataset Split | Source | Purpose |
| --- | --- | --- |
| `train` (70%) | TrashNet + Garbage Classification (pHash-cleaned) | Model training with data augmentation |
| `validation` (15%) | TrashNet + Garbage Classification (pHash-cleaned) | Hyperparameter tuning & confidence threshold calibration |
| `test` (15%) | TrashNet + Garbage Classification (pHash-cleaned) | Standard benchmark evaluation (used once) |
| `real_world_test` (300 imgs) | Custom smartphone photos (50 per class) | Standalone real-world generalization audit |

---

## 📊 Model, Evaluation & Performance Targets

### Model Specifications

- **Backbone:** MobileNetV2 (ImageNet-pretrained weights, custom 6-class classifier head)
- **Training Setup:** Cross-Entropy Loss, AdamW optimizer, Cosine Annealing LR scheduler, training augmentations (random flips, rotations, color jitter), class imbalance handled for the small `trash` class.

### Target Metrics

Beyond overall accuracy, EcoSort AI tracks class-balanced performance and deployment latency:

| Metric | Target | Public Test Split | Custom Real-World Split (300 imgs) |
| --- | --- | --- | --- |
| Overall Accuracy | > 88.0% | TBD (see `reports/`) | TBD (see `reports/`) |
| Macro-F1 Score | > 0.85 | TBD (see `reports/`) | TBD (see `reports/`) |
| CPU Inference Latency | < 100 ms / img | TBD (benchmarked on CPU) | — |

---

## 🛡️ Safety Logic & RAG Guidance Engine

### 1. Low-Confidence "Unsure" Handling

If the model's top predicted probability falls below the threshold (τ, default `0.65`, tuned on the validation set only), the system abstains from making a recycling claim and prompts the user:

> ⚠️ Unsure: The item could not be identified with high confidence. Please retake the photo in better lighting against a plain background, or consult local waste signage.

### 2. Local Recycling Rules & RAG with Citations

For confident predictions, EcoSort AI applies documented local sorting rules (`docs/local_recycling_rules.md`) and queries a lightweight RAG pipeline indexed over approved local recycling guidelines:

- **Contamination Prevention:** Flags items that need rinsing/emptying (Plastic, Glass, Metal) or flattening (Cardboard), and routes food-soiled paper/packaging to Trash.
- **Verifiable Citations:** Every generated recommendation includes an explicit source reference (document name and section from `data/guidelines/`), so users can verify the guidance. If no approved source covers the item, the system says so instead of guessing.

---

## 📁 Project Structure

```text
EcoSort-AI/
├── app/
│   ├── app.py                    # Gradio web application for Hugging Face Spaces
│   ├── inference.py              # Model loading, CPU inference & "Unsure" thresholding
│   └── rag_engine.py             # Vector retrieval & cited disposal advice generator
├── data/
│   ├── guidelines/               # Approved local recycling guidelines (PDF/MD) for RAG
│   └── scripts/
│       ├── deduplicate_phash.py  # Perceptual hashing deduplication prior to splitting
│       └── prepare_hf_dataset.py # Stratified splitting & Hugging Face Hub upload
├── docs/
│   └── local_recycling_rules.md  # Formal rules & preparation steps per waste class
├── src/
│   ├── train.py                  # MobileNetV2 PyTorch training pipeline
│   ├── evaluate.py               # Dual-track evaluation (public test vs. 300 custom photos)
│   └── benchmark_cpu.py          # Single-image CPU latency benchmarking script
├── reports/                      # Confusion matrices, F1 reports & latency logs
├── weights/                      # Trained model weights
├── requirements.txt              # Project dependencies
└── README.md                     # Project documentation
```

---

## 🚀 Installation & Quick Start

**1. Clone the repository**

```bash
git clone https://github.com/i98-s/EcoSort-AI.git
cd EcoSort-AI
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run pHash deduplication & dataset preparation**

```bash
python data/scripts/deduplicate_phash.py --threshold 5
python data/scripts/prepare_hf_dataset.py
```

**4. Train & evaluate the model**

```bash
# Train MobileNetV2
python src/train.py --epochs 25 --batch-size 32 --lr 3e-4

# Separate evaluations: public test and 300 custom real-world images
python src/evaluate.py --weights weights/best_mobilenetv2.pt

# Benchmark CPU inference latency
python src/benchmark_cpu.py --weights weights/best_mobilenetv2.pt --runs 100
```

**5. Launch the Gradio app**

```bash
python app/app.py
```

---

## 👥 Team Visionary AI

| Member | Role | Key Responsibilities |
| --- | --- | --- |
| Mahdi Ahmed | Team Leader & Project Coordinator | WBS & timeline management, GitHub workflow, local recycling rules definition, final pitch |
| Islam Abdul Kadhum Hameed | Data Engineering & HF Pipeline Lead | pHash cross-dataset deduplication, 6-class standardization, Hugging Face Datasets hosting |
| Sajjad Ayad Taha | Custom Data & Preprocessing Specialist | Collecting/labeling 300 real-world test photos, resizing, normalization & augmentation |
| Zaid Ali Isam | Model Architecture & Training Engineer | MobileNetV2 PyTorch transfer learning, hyperparameter tuning, CPU export optimization |
| Nashwan Khairi Saeed | Model Evaluation & Error Analysis Lead | Dual-track evaluation (Macro-F1), confusion matrices, CPU latency & "Unsure" calibration |
| Amir Tarkan Mohiuddin | App Deployment & GenAI/RAG Lead | Gradio UI on Hugging Face Spaces, RAG pipeline with citations, Model Card & documentation |

---

## 📄 License & Acknowledgments

Built for the Samsung Innovation Campus (SIC) AI Course Capstone.

Public datasets used: TrashNet and Garbage Classification. Their licenses apply to the data; see each dataset's source page.
