"""
config.py — Central Configuration for Products-10K Image Classification Pipeline
==================================================================================
All hyperparameters, paths, and settings are defined here.
"""

import os
import sys
import torch

# Fix Windows console UnicodeEncodeError for emojis
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ═══════════════════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "product-10k")
RAW_IMAGE_DIR = os.path.join(DATASET_DIR, "train", "train")
CSV_PATH = os.path.join(DATASET_DIR, "train.csv")

CLEANED_DIR = os.path.join(BASE_DIR, "cleaned_data")
CLEANED_IMAGE_DIR = os.path.join(CLEANED_DIR, "images")
CLEANING_REPORT_PATH = os.path.join(CLEANED_DIR, "cleaning_report.json")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")
TRAINING_HISTORY_PATH = os.path.join(OUTPUT_DIR, "training_history.json")
CLASS_NAMES_PATH = os.path.join(OUTPUT_DIR, "class_names.json")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
TRAINING_CURVES_PATH = os.path.join(OUTPUT_DIR, "training_curves.png")
MISCLASSIFIED_PATH = os.path.join(OUTPUT_DIR, "misclassified_samples.png")
CLASSIFICATION_REPORT_PATH = os.path.join(OUTPUT_DIR, "classification_report.txt")
GRADCAM_SAMPLES_PATH = os.path.join(OUTPUT_DIR, "gradcam_samples.png")

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
# Use top-N most populated classes for training (few-shot limitation)
# Set to None to use ALL classes (not recommended with 3-6 images per class)
TOP_N_CLASSES = 30

# Train / Validation / Test split ratios
TRAIN_RATIO = 0.75
VAL_RATIO = 0.10
TEST_RATIO = 0.15

# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
IMAGE_SIZE = 288          # 288x288 optimal input size for fast & accurate EfficientNet-B3
IMAGE_CHANNELS = 3        # RGB

# ImageNet normalization (used by pretrained EfficientNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ═══════════════════════════════════════════════════════════════════════════════
# DATA CLEANING THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════════════
# Blur detection: Laplacian variance below this → blurry
BLUR_THRESHOLD = 50.0

# Dark image detection: Mean pixel intensity below this → too dark
BRIGHTNESS_THRESHOLD = 25.0

# Duplicate detection: ImageHash hamming distance below this → duplicate
HASH_DISTANCE_THRESHOLD = 5

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING HYPERPARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════
BATCH_SIZE = 16           # Batch size 16 for fast 288x288 training
NUM_EPOCHS = 35           # Optimized epoch count
LEARNING_RATE = 3e-4      # Optimal head learning rate
WEIGHT_DECAY = 1e-2       # Strong L2 regularization
NUM_WORKERS = 0           # DataLoader workers (0 = safe on Windows, set higher on Linux)

# Gradient Accumulation — effective batch = BATCH_SIZE * GRAD_ACCUM_STEPS
GRAD_ACCUM_STEPS = 2      # Effective batch size = 16 * 2 = 32

# Early Stopping
EARLY_STOPPING_PATIENCE = 6      # Fast early stopping
EARLY_STOPPING_MIN_DELTA = 1e-4

# Learning Rate Scheduler (ReduceLROnPlateau)
LR_SCHEDULER_FACTOR = 0.5       # Reduce LR by half when plateau
LR_SCHEDULER_PATIENCE = 3       # Wait 3 epochs before reducing
LR_SCHEDULER_MIN_LR = 1e-7      # Minimum learning rate

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
MODEL_NAME = "efficientnet_b3"
FREEZE_BACKBONE = False           # Fine-tune backbone at very low LR for product details
DROPOUT_RATE = 0.4                # Dropout for regularization
LABEL_SMOOTHING = 0.10            # Prevents model overconfidence
BACKBONE_LR_FACTOR = 0.05         # Backbone trains at 20x lower LR (1.5e-5 vs 3e-4 head)
CLASSIFIER_HIDDEN_SIZE = 512      # Deeper head for non-linear representation

# MixUp Augmentation — blends training samples to regularize
MIXUP_ALPHA = 0.2                 # Balanced MixUp alpha

# ═══════════════════════════════════════════════════════════════════════════════
# DEVICE
# ═══════════════════════════════════════════════════════════════════════════════
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
NUM_MISCLASSIFIED_SAMPLES = 20    # Number of misclassified examples to display
GRADCAM_NUM_SAMPLES = 8           # Number of Grad-CAM visualizations

# ═══════════════════════════════════════════════════════════════════════════════
# SECURITY SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
MAX_UPLOAD_SIZE_MB = 10                                    # Max upload size in MB
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp', 'bmp'} # Whitelisted image types
MAX_IMAGE_PIXELS = 25_000_000                               # PIL decompression bomb limit

# ═══════════════════════════════════════════════════════════════════════════════
# ENSURE DIRECTORIES EXIST
# ═══════════════════════════════════════════════════════════════════════════════
os.makedirs(CLEANED_DIR, exist_ok=True)
os.makedirs(CLEANED_IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
