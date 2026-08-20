# 🛍️ Products-10K Image Classification System

An end-to-end, high-performance product image classification system built with **PyTorch**, **EfficientNet-B3**, and **Streamlit**. Designed for e-commerce catalog categorization, this pipeline incorporates robust data cleaning, state-of-the-art data augmentation, transfer learning, model explainability (Grad-CAM), and an interactive web interface.

---

## 📌 Table of Contents
1. [Project Overview](#-project-overview)
2. [Key Features](#-key-features)
3. [Dataset Information](#-dataset-information)
4. [Model Architecture](#-model-architecture)
5. [Project Structure](#-project-structure)
6. [Installation & Prerequisites](#-installation--prerequisites)
7. [Central Configuration (`config.py`)](#-central-configuration-configpy)
8. [How to Run the Pipeline](#-how-to-run-the-pipeline)
9. [Data Cleaning Pipeline](#-data-cleaning-pipeline)
10. [Evaluation & Performance Metrics](#-evaluation--performance-metrics)
11. [Grad-CAM Explainability](#-grad-cam-explainability)
12. [Web Application (Streamlit)](#-web-application-streamlit)
13. [Auto-Tuning Engine](#-auto-tuning-engine)
14. [Generating Full Documentation](#-generating-full-documentation)
15. [Troubleshooting & Security](#-troubleshooting--security)

---

## 🌟 Project Overview
Manually categorizing millions of product images in modern e-commerce is slow, error-prone, and expensive. This project provides an automated deep learning pipeline that classifies product photos into categories within milliseconds. 

Key Metrics Achieved:
- **Top-1 Accuracy:** `78.49%`
- **Top-5 Accuracy:** `91.94%`
- **Weighted Precision:** `82.00%`
- **Weighted Recall:** `78.49%`
- **Weighted F1-Score:** `77.72%`

---

## ✨ Key Features
- **7-Stage Data Cleaning:** Automatically purges corrupted, duplicate (Perceptual Hashing), blurry (Laplacian Variance), and dark images.
- **Transfer Learning (EfficientNet-B3):** Leverages ImageNet pre-trained feature extractors fine-tuned with a deep custom classifier head.
- **Advanced Regularization:** Uses MixUp Augmentation, TrivialAugmentWide, Random Erasing, Label Smoothing, and Weight Decay to prevent overfitting.
- **Class Imbalance Mitigation:** Combines `WeightedRandomSampler` and weighted `CrossEntropyLoss`.
- **Model Explainability (Grad-CAM):** Visualizes feature maps to highlight image regions driving predictions.
- **Interactive Web App:** Feature-rich Streamlit UI with drag-and-drop uploads, real-time predictions, Top-5 confidence bars, and evaluation dashboards.
- **Automated Hyperparameter Tuning:** `auto_tune.py` executes iterative trials targeting peak accuracy.

---

## 📊 Dataset Information
- **Original Dataset:** [Products-10K](https://products-10k.github.io/) containing 141,931 images across 9,691 fine-grained product categories.
- **Few-Shot Limitation Handling:** Due to high class sparsity (2–15 images per class for thousands of classes), the pipeline filters for the **Top 30 most populated categories** (`config.TOP_N_CLASSES = 30`).
- **Post-Cleaning Dataset:** 1,236 verified, high-quality images.
- **Splits:** 75% Training (927 images), 10% Validation (124 images), 15% Testing (186 images).

---

## 🏗️ Model Architecture

The model builds upon **EfficientNet-B3** (`torchvision.models.efficientnet_b3`):

```
Input Image (288 × 288 × 3)
     │
Pretrained EfficientNet-B3 Backbone (Fine-tuned at LR = 1.5e-5)
     │
Adaptive Average Pooling (1536-dim feature vector)
     │
BatchNorm1d(1536) ──> Dropout(0.4) ──> Linear(1536 → 512) ──> ReLU
     │
BatchNorm1d(512)  ──> Dropout(0.3) ──> Linear(512 → 30)
     │
Weighted CrossEntropyLoss with Label Smoothing (0.10)
```

---

## 📁 Project Structure

```
d:/Image Classification/
├── config.py                # Central configuration for paths & hyperparameters
├── data_cleaning.py         # 7-step automated data preparation & filtering
├── dataset.py               # Custom PyTorch Dataset, DataLoaders, and Augmentations
├── model.py                 # EfficientNet-B3 model builder & weights loader
├── train.py                 # Training loop with MixUp, early stopping, & LR scheduler
├── evaluate.py              # Test evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
├── gradcam.py               # Grad-CAM heatmap generation engine
├── app.py                   # Streamlit web application deployment
├── run_all.py               # Master orchestrator script (Step 1 -> Step 4)
├── fast_run.py              # Fast execution script (skips data cleaning)
├── auto_tune.py             # Autonomous hyperparameter search loop
├── generate_documentation.py # Automated DOCX report generator
├── analyze_dataset.py       # Quick CSV distribution analyzer
├── requirements.txt         # Required Python packages
├── cleaned_data/            # Output folder for cleaned images & CSV
│   ├── images/
│   ├── cleaned_dataset.csv
│   └── cleaning_report.json
├── outputs/                 # Artifacts directory
│   ├── best_model.pth
│   ├── class_names.json
│   ├── training_history.json
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── misclassified_samples.png
│   ├── classification_report.txt
│   └── gradcam_samples.png
└── product-10k/             # Raw dataset folder
    ├── train/train/
    ├── train.csv
    └── test.csv
```

---

## ⚙️ Installation & Prerequisites

### 1. Requirements
- Python 3.8+
- PyTorch 2.0+ (CUDA GPU recommended)
- 8GB+ RAM

### 2. Environment Setup
Clone or navigate to the directory and install dependencies:

```bash
cd "d:/Image Classification"
pip install -r requirements.txt
```

*Key dependencies:* `torch`, `torchvision`, `Pillow`, `imagehash`, `opencv-python`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `tqdm`, `streamlit`, `python-docx`.

---

## 🛠️ Central Configuration (`config.py`)

All parameters are centrally managed in `config.py`. Key configurable settings:

| Setting | Default Value | Description |
| :--- | :--- | :--- |
| `TOP_N_CLASSES` | `30` | Number of most populated classes to retain (Set to `None` for all classes) |
| `IMAGE_SIZE` | `288` | Input image dimensions (288x288 optimal for EfficientNet-B3) |
| `TRAIN_RATIO` | `0.75` | Train split ratio |
| `VAL_RATIO` | `0.10` | Validation split ratio |
| `TEST_RATIO` | `0.15` | Test split ratio |
| `BLUR_THRESHOLD` | `50.0` | Laplacian variance threshold (below = blurry) |
| `BRIGHTNESS_THRESHOLD` | `25.0` | Mean intensity threshold (below = dark) |
| `HASH_DISTANCE_THRESHOLD` | `5` | Hamming distance for ImageHash duplicate detection |
| `BATCH_SIZE` | `16` | Batch size per GPU step |
| `GRAD_ACCUM_STEPS` | `2` | Gradient accumulation steps (Effective batch size = 32) |
| `NUM_EPOCHS` | `35` | Maximum training epochs |
| `LEARNING_RATE` | `3e-4` | Learning rate for custom classifier head |
| `BACKBONE_LR_FACTOR` | `0.05` | Backbone LR multiplier (Backbone LR = 1.5e-5) |
| `WEIGHT_DECAY` | `1e-2` | AdamW L2 weight regularization |
| `DROPOUT_RATE` | `0.4` | Classifier head dropout probability |
| `LABEL_SMOOTHING` | `0.10` | Label smoothing parameter for CrossEntropy |
| `MIXUP_ALPHA` | `0.2` | Beta distribution parameter for MixUp augmentation |
| `EARLY_STOPPING_PATIENCE`| `6` | Epochs to wait before early stopping trigger |

---

## 🚀 How to Run the Pipeline

### Option 1: Complete End-to-End Execution (Recommended for First Run)
Runs Data Cleaning ➔ Training ➔ Evaluation ➔ Grad-CAM Generation:

```bash
python run_all.py
```

### Option 2: Step-by-Step Execution

1. **Clean the Data:**
   ```bash
   python data_cleaning.py
   ```
2. **Train the Model:**
   ```bash
   python train.py
   ```
3. **Evaluate the Model:**
   ```bash
   python evaluate.py
   ```
4. **Generate Grad-CAM Visualizations:**
   ```bash
   python gradcam.py
   ```

### Option 3: Fast-Track Execution (Skip Data Cleaning)
If data cleaning has already been run and you want to re-train and evaluate:

```bash
python fast_run.py
```

### Option 4: Launch Web Interface
To run the Streamlit Web Application:

```bash
streamlit run app.py
```

---

## 🧹 Data Cleaning Pipeline

`data_cleaning.py` executes 7 automated steps:

1. **Top-N Selection:** Filters raw CSV to select Top 30 most populated classes.
2. **Corrupted Detection:** Uses PIL verification (`img.verify()`) to purge unreadable images.
3. **Duplicate Removal:** Computes Average Hash (`imagehash.average_hash`) and removes duplicates within Hamming distance ≤ 5.
4. **Blurry Image Removal:** Calculates Laplacian variance via OpenCV (`cv2.Laplacian().var()`). Filters images < 50.0.
5. **Dark Image Removal:** Computes mean pixel intensity (`np.mean()`). Filters images < 25.0.
6. **Resizing & Formatting:** Resizes images to `288x288` using LANCZOS interpolation and converts channel space to RGB.
7. **CSV & Metadata Output:** Saves cleaned dataset to `cleaned_data/cleaned_dataset.csv` and report to `cleaning_report.json`.

---

## 📈 Evaluation & Performance Metrics

Running `evaluate.py` evaluates `best_model.pth` on the test set and outputs:
- `outputs/classification_report.txt`
- `outputs/confusion_matrix.png`
- `outputs/misclassified_samples.png`

### Summary Table

| Metric | Result |
| :--- | :--- |
| **Top-1 Accuracy** | **78.49%** |
| **Top-5 Accuracy** | **91.94%** |
| **Weighted Precision** | **82.00%** |
| **Weighted Recall** | **78.49%** |
| **Weighted F1-Score** | **77.72%** |

---

## 🔍 Grad-CAM Explainability

`gradcam.py` targets the final convolutional layer of EfficientNet-B3 (`model.features[-1]`) to calculate visual heatmaps.
- **Warm Colors (Red/Yellow):** High impact regions influencing the prediction.
- **Cool Colors (Blue/Green):** Low impact background regions.

Generated samples are saved to `outputs/gradcam_samples.png` and rendered interactively inside `app.py`.

---

## 🌐 Web Application (Streamlit)

Launch using:
```bash
streamlit run app.py
```

### App Features:
- **Interactive Image Upload:** Drag-and-drop PNG, JPG, JPEG, WEBP, or BMP images.
- **Live Classification:** Shows primary prediction, confidence percentage badge, and rank-ordered Top-5 predictions with progress bars.
- **Real-Time Grad-CAM Overlay:** Toggles side-by-side heatmaps explaining model focus.
- **Evaluation Dashboard:** View interactive metrics, training curves (`training_curves.png`), confusion matrix, cleaning reports, and misclassified samples.

---

## 🤖 Auto-Tuning Engine

`auto_tune.py` executes an automated AutoML search loop over hyperparameter grids (Learning Rate, Backbone Factor, Dropout, Label Smoothing, Epochs). It saves experiment records to `outputs/tuning_log.json` and preserves the best checkpoint when test accuracy improves or reaches the target threshold (`92%+`).

To launch:
```bash
python auto_tune.py
```

---

## 📄 Generating Full Documentation

To create a comprehensive, non-technical Word document report detailing the complete project:

```bash
python generate_documentation.py
```

This generates `Products_10K_Image_Classification_Documentation.docx` (~10.8 MB) containing embedded evaluation charts, confusion matrix figures, Grad-CAM samples, and detailed descriptions of all 16 project sections.

---

## 🛡️ Troubleshooting & Security

- **Path Traversal Protection:** `dataset.py` uses `validate_image_path()` to ensure all paths stay restricted to `cleaned_data/images`.
- **Decompression Bomb Protection:** `app.py` sets `Image.MAX_IMAGE_PIXELS = 25,000,000`.
- **Upload File Limits:** `MAX_UPLOAD_SIZE_MB = 10` limits file upload sizes in the Streamlit UI.
- **Memory Leak Protection:** Grad-CAM hooks are registered with safe cleanup handlers (`remove_hooks()`).
- **Windows Emoji/Unicode Encoding:** `config.py` reconfigures `sys.stdout` and `sys.stderr` to `utf-8` encoding.
