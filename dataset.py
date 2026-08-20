"""
dataset.py — Dataset & DataLoader for Products-10K
=====================================================
Custom PyTorch Dataset with:
  - Stratified train/val/test split (with fallback)
  - Strong training augmentations (RandAugment, MixUp-ready)
  - Val/Test transforms (resize + normalize)
  - WeightedRandomSampler for class imbalance
  - Path traversal validation for security

Usage:
    from dataset import get_dataloaders
    train_loader, val_loader, test_loader, class_names = get_dataloaders()
"""

import os
import json
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split

import config


# ═══════════════════════════════════════════════════════════════════════════════
# PATH VALIDATION (Security)
# ═══════════════════════════════════════════════════════════════════════════════

def validate_image_path(path, base_dir):
    """
    Validate that an image path doesn't escape the base directory.
    Prevents path traversal attacks from malicious CSV entries.

    Args:
        path: The file path to validate
        base_dir: The allowed base directory

    Returns:
        True if path is safe, False otherwise
    """
    try:
        real_path = os.path.realpath(path)
        real_base = os.path.realpath(base_dir)
        return real_path.startswith(real_base)
    except (ValueError, OSError):
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# DATA AUGMENTATION TRANSFORMS
# ═══════════════════════════════════════════════════════════════════════════════

def get_train_transforms():
    """
    State-of-the-art TrivialAugmentWide policy for optimal classification representation.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
    ])


def get_val_test_transforms():
    """Validation/Test transforms — no augmentation, just resize + normalize."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def get_inference_transforms():
    """Inference transforms for Streamlit app — same as val/test."""
    return get_val_test_transforms()


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM DATASET CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class ProductDataset(Dataset):
    """
    Custom Dataset for Products-10K.

    Args:
        image_paths: List of full image file paths
        labels: List of integer class labels (remapped to 0..N-1)
        transform: torchvision transforms to apply
    """

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Fallback: return a blank image if file is corrupted
            image = Image.new('RGB', (config.IMAGE_SIZE, config.IMAGE_SIZE), (128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return image, label


# ═══════════════════════════════════════════════════════════════════════════════
# DATALOADERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_dataloaders():
    """
    Build train/val/test DataLoaders from the cleaned dataset.

    Returns:
        train_loader, val_loader, test_loader, class_names_list
    """
    print("\n" + "=" * 70)
    print("  BUILDING DATALOADERS")
    print("=" * 70)

    # Load cleaned CSV
    cleaned_csv_path = os.path.join(config.CLEANED_DIR, "cleaned_dataset.csv")
    if not os.path.exists(cleaned_csv_path):
        raise FileNotFoundError(
            f"Cleaned CSV not found at {cleaned_csv_path}. "
            "Run data_cleaning.py first!"
        )

    df = pd.read_csv(cleaned_csv_path)
    print(f"  Loaded {len(df)} entries from cleaned CSV")

    # Build full paths to cleaned images
    df['full_path'] = df['name'].apply(
        lambda x: os.path.join(config.CLEANED_IMAGE_DIR, x)
    )

    # Validate paths (security: prevent path traversal)
    safe_mask = df['full_path'].apply(
        lambda p: validate_image_path(p, config.CLEANED_IMAGE_DIR)
    )
    unsafe_count = (~safe_mask).sum()
    if unsafe_count > 0:
        print(f"  WARNING: Rejected {unsafe_count} entries with suspicious paths")
        df = df[safe_mask].reset_index(drop=True)

    # Filter to only existing files
    df = df[df['full_path'].apply(os.path.exists)].reset_index(drop=True)
    print(f"  Images found on disk: {len(df)}")

    # Remap class labels to contiguous 0..N-1
    unique_classes = sorted(df['class'].unique())
    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
    idx_to_class = {idx: str(cls) for cls, idx in class_to_idx.items()}
    num_classes = len(unique_classes)

    df['label'] = df['class'].map(class_to_idx)

    print(f"  Number of classes: {num_classes}")

    # Save class names mapping
    with open(config.CLASS_NAMES_PATH, 'w') as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"  Class names saved to: {config.CLASS_NAMES_PATH}")

    # ── Stratified Train / Val / Test Split ──────────────────────────────
    image_paths = df['full_path'].tolist()
    labels = df['label'].tolist()

    # Attempt stratified split; fall back to unstratified if class count exceeds split size
    try:
        # First split: train+val vs test
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            image_paths, labels,
            test_size=config.TEST_RATIO,
            stratify=labels,
            random_state=42
        )

        # Second split: train vs val
        val_ratio_adjusted = config.VAL_RATIO / (config.TRAIN_RATIO + config.VAL_RATIO)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels,
            test_size=val_ratio_adjusted,
            stratify=train_val_labels,
            random_state=42
        )
    except ValueError as e:
        print(f"  NOTE: Stratified split unavailable ({e}). Using random split.")
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            image_paths, labels,
            test_size=config.TEST_RATIO,
            random_state=42
        )
        val_ratio_adjusted = config.VAL_RATIO / (config.TRAIN_RATIO + config.VAL_RATIO)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels,
            test_size=val_ratio_adjusted,
            random_state=42
        )

    print(f"\n  Dataset splits:")
    print(f"    Training:   {len(train_paths)} images ({len(train_paths)/len(image_paths)*100:.1f}%)")
    print(f"    Validation: {len(val_paths)} images ({len(val_paths)/len(image_paths)*100:.1f}%)")
    print(f"    Testing:    {len(test_paths)} images ({len(test_paths)/len(image_paths)*100:.1f}%)")

    # ── Create Datasets ──────────────────────────────────────────────────
    train_dataset = ProductDataset(train_paths, train_labels, get_train_transforms())
    val_dataset = ProductDataset(val_paths, val_labels, get_val_test_transforms())
    test_dataset = ProductDataset(test_paths, test_labels, get_val_test_transforms())

    # ── Weighted Random Sampler (for class imbalance) ────────────────────
    class_counts = Counter(train_labels)
    total_samples = len(train_labels)
    class_weights = {cls: total_samples / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    print(f"  WeightedRandomSampler created for class balance")

    # ── Smart pin_memory (only when GPU available) ───────────────────────
    use_pin_memory = torch.cuda.is_available()

    # ── Create DataLoaders ───────────────────────────────────────────────
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=use_pin_memory,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=use_pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=use_pin_memory
    )

    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"  Testing batches: {len(test_loader)}")
    print(f"  Pin memory: {use_pin_memory}")

    class_names_list = [idx_to_class[i] for i in range(num_classes)]

    return train_loader, val_loader, test_loader, class_names_list


if __name__ == "__main__":
    # Quick test
    train_loader, val_loader, test_loader, class_names = get_dataloaders()
    print(f"\nDataLoaders created successfully!")
    print(f"   Number of classes: {len(class_names)}")

    # Test one batch
    images, labels = next(iter(train_loader))
    print(f"   Batch shape: {images.shape}")
    print(f"   Labels shape: {labels.shape}")
