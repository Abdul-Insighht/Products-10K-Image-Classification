"""
train.py — Training Loop for Products-10K Classification
===========================================================
Implements:
  - Discriminative learning rates (backbone vs head)
  - MixUp data augmentation
  - ReduceLROnPlateau scheduler
  - Gradient accumulation
  - Gradient clipping
  - Early stopping with patience
  - Best model checkpointing
  - Training history logging
  - Training curves visualization

Usage:
    python train.py
"""

import os
import json
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import matplotlib
import sys
if 'streamlit' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config
from dataset import get_dataloaders
from model import get_model


# ═══════════════════════════════════════════════════════════════════════════════
# MIXUP AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

def mixup_data(x, y, alpha=0.2):
    """
    Apply MixUp augmentation: blends pairs of images and labels.
    Proven to significantly reduce overfitting in few-shot settings.

    Args:
        x: Input images batch
        y: Labels batch
        alpha: Beta distribution parameter (0 = no mixing, higher = more mixing)

    Returns:
        mixed_x: Blended images
        y_a, y_b: Original label pairs
        lam: Mixing coefficient
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute MixUp loss: weighted combination of losses for both label sets."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ═══════════════════════════════════════════════════════════════════════════════
# EARLY STOPPING
# ═══════════════════════════════════════════════════════════════════════════════

class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""

    def __init__(self, patience=7, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"  Early stopping triggered after {self.counter} epochs without improvement")
        else:
            self.best_loss = val_loss
            self.counter = 0

        return self.should_stop


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, train_loader, criterion, optimizer, device, use_mixup=True):
    """Train for one epoch with MixUp and gradient accumulation."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    accum_steps = config.GRAD_ACCUM_STEPS

    optimizer.zero_grad()

    pbar = tqdm(train_loader, desc="  Training", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Apply MixUp augmentation
        if use_mixup and config.MIXUP_ALPHA > 0:
            mixed_images, labels_a, labels_b, lam = mixup_data(
                images, labels, config.MIXUP_ALPHA
            )
            outputs = model(mixed_images)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        # Scale loss for gradient accumulation
        loss = loss / accum_steps
        loss.backward()

        # Gradient accumulation step
        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        # Metrics (use original labels for accuracy tracking)
        running_loss += loss.item() * accum_steps * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        if use_mixup and config.MIXUP_ALPHA > 0:
            # For MixUp, count correct against dominant label
            correct += (lam * (predicted == labels_a).sum().item() +
                        (1 - lam) * (predicted == labels_b).sum().item())
        else:
            correct += (predicted == labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item() * accum_steps:.4f}',
            'acc': f'{correct/total*100:.1f}%'
        })

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model (no MixUp, no augmentation)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="  Validation", leave=False)
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def plot_training_curves(history):
    """Plot and save training/validation loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss curves
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(epochs, [a * 100 for a in history['train_acc']], 'b-',
             label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history['val_acc']], 'r-',
             label='Validation Accuracy', linewidth=2)
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.TRAINING_CURVES_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Training curves saved to: {config.TRAINING_CURVES_PATH}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def train():
    """Run the complete training pipeline."""
    print("\n" + "=" * 70)
    print("   PRODUCTS-10K MODEL TRAINING")
    print("=" * 70)
    print(f"\n  Device: {config.DEVICE}")

    # ── Get DataLoaders ──────────────────────────────────────────────────
    train_loader, val_loader, test_loader, class_names = get_dataloaders()
    num_classes = len(class_names)

    # ── Build Model ──────────────────────────────────────────────────────
    model = get_model(num_classes)

    # ── Loss Function with Class Weights ─────────────────────────────────
    # Compute class weights directly from dataset labels
    all_train_labels = train_loader.dataset.labels

    class_counts = Counter(all_train_labels)
    total = sum(class_counts.values())
    class_weights = torch.tensor(
        [total / (num_classes * class_counts.get(i, 1)) for i in range(num_classes)],
        dtype=torch.float32
    ).to(config.DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config.LABEL_SMOOTHING
    )
    print(f"\n  Weighted CrossEntropyLoss (label_smoothing={config.LABEL_SMOOTHING})")

    # ── Optimizer with Discriminative Learning Rates ─────────────────────
    if config.FREEZE_BACKBONE:
        # Only train classifier head when backbone is frozen
        trainable_params = [p for p in model.classifier.parameters() if p.requires_grad]
        optimizer = optim.AdamW(
            trainable_params,
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        print(f"  Optimizer: AdamW (classifier head only)")
        print(f"    Classifier LR: {config.LEARNING_RATE}")
        print(f"    Weight Decay:  {config.WEIGHT_DECAY}")
    else:
        # Backbone gets a lower LR so pretrained features are gently adapted
        # Classifier head gets the full LR for faster learning
        backbone_params = list(model.features.parameters())
        classifier_params = list(model.classifier.parameters())

        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': config.LEARNING_RATE * config.BACKBONE_LR_FACTOR},
            {'params': classifier_params, 'lr': config.LEARNING_RATE},
        ], weight_decay=config.WEIGHT_DECAY)

        print(f"  Optimizer: AdamW (discriminative LR)")
        print(f"    Backbone LR:   {config.LEARNING_RATE * config.BACKBONE_LR_FACTOR}")
        print(f"    Classifier LR: {config.LEARNING_RATE}")
        print(f"    Weight Decay:  {config.WEIGHT_DECAY}")

    # ── Scheduler — ReduceLROnPlateau ────────────────────────────────────
    # Only reduces LR when validation loss plateaus — more adaptive than cosine
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
        min_lr=config.LR_SCHEDULER_MIN_LR
    )
    print(f"  Scheduler: ReduceLROnPlateau (factor={config.LR_SCHEDULER_FACTOR}, patience={config.LR_SCHEDULER_PATIENCE})")

    # ── Early Stopping ───────────────────────────────────────────────────
    early_stopping = EarlyStopping(
        patience=config.EARLY_STOPPING_PATIENCE,
        min_delta=config.EARLY_STOPPING_MIN_DELTA
    )
    print(f"  Early Stopping: patience={config.EARLY_STOPPING_PATIENCE}")
    print(f"  MixUp: alpha={config.MIXUP_ALPHA}")
    print(f"  Gradient Accumulation: {config.GRAD_ACCUM_STEPS} steps (effective batch={config.BATCH_SIZE * config.GRAD_ACCUM_STEPS})")

    # ── Training History ─────────────────────────────────────────────────
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'learning_rates': []
    }
    best_val_acc = 0.0
    start_time = time.time()

    # ── Training Loop ────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  STARTING TRAINING ({config.NUM_EPOCHS} epochs)")
    print(f"{'=' * 70}")

    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"\n  Epoch {epoch}/{config.NUM_EPOCHS}")
        print(f"  {'─' * 50}")

        # Train with MixUp
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE, use_mixup=True
        )

        # Validate (no MixUp)
        val_loss, val_acc = validate(
            model, val_loader, criterion, config.DEVICE
        )

        # Learning rate step (based on val loss)
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)

        # Log history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['learning_rates'].append(current_lr)

        # Print epoch results
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc*100:.2f}%")
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  LR: {current_lr:.2e}")

        # Overfitting monitor
        gap = (train_acc - val_acc) * 100
        if gap > 20:
            print(f"  WARNING: Train-Val gap = {gap:.1f}% (overfitting detected)")
        elif gap < 0:
            print(f"  INFO: Val > Train (normal with MixUp/augmentation)")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'num_classes': num_classes,
                'class_names': class_names,
            }, config.BEST_MODEL_PATH)
            print(f"  Best model saved! (val_acc: {val_acc*100:.2f}%)")

        # Early stopping check
        if early_stopping(val_loss):
            print(f"\n  Early stopping at epoch {epoch}")
            break

    # ── Training Complete ────────────────────────────────────────────────
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print(f"\n{'=' * 70}")
    print(f"  TRAINING COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Total time: {minutes}m {seconds}s")
    print(f"  Best validation accuracy: {best_val_acc*100:.2f}%")
    print(f"  Model saved to: {config.BEST_MODEL_PATH}")

    # Save training history
    with open(config.TRAINING_HISTORY_PATH, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"  History saved to: {config.TRAINING_HISTORY_PATH}")

    # Plot training curves
    plot_training_curves(history)

    return model, history


if __name__ == "__main__":
    model, history = train()
