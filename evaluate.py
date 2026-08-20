"""
evaluate.py — Model Evaluation for Products-10K
==================================================
Generates:
  - Classification Report (Precision, Recall, F1-score)
  - Overall Accuracy + Top-5 Accuracy
  - Confusion Matrix heatmap
  - Misclassified samples visualization

Usage:
    python evaluate.py
"""

import os
import json

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib
import sys
if 'streamlit' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from PIL import Image

import config
from dataset import get_dataloaders, get_val_test_transforms
from model import get_model


def run_inference(model, test_loader, device):
    """
    Run inference on the test set and collect predictions.

    Returns:
        all_labels: Ground truth labels
        all_preds: Predicted labels
        all_probs: Prediction probabilities (softmax)
        all_paths: Image file paths
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_paths = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="  Running inference"):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Get paths from dataset
    test_dataset = test_loader.dataset
    all_paths = test_dataset.image_paths

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
        all_paths
    )


def compute_top_k_accuracy(labels, probs, k=5):
    """
    Compute Top-K accuracy.
    For each sample, if the true label is among the top-K predicted classes, it's correct.
    """
    top_k_preds = np.argsort(probs, axis=1)[:, -k:]  # Top-K indices per sample
    correct = 0
    for i, label in enumerate(labels):
        if label in top_k_preds[i]:
            correct += 1
    return correct / len(labels)


def generate_classification_report(labels, preds, probs, class_names):
    """Generate and save classification report with Top-1 and Top-5 accuracy."""
    print(f"\n{'=' * 70}")
    print("  CLASSIFICATION REPORT")
    print(f"{'=' * 70}")

    # Overall metrics
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average='weighted', zero_division=0)
    recall = recall_score(labels, preds, average='weighted', zero_division=0)
    f1 = f1_score(labels, preds, average='weighted', zero_division=0)

    # Top-5 accuracy
    top5_acc = compute_top_k_accuracy(labels, probs, k=min(5, len(class_names)))

    print(f"\n  Overall Metrics:")
    print(f"  {'─' * 40}")
    print(f"  Top-1 Accuracy:  {accuracy * 100:.2f}%")
    print(f"  Top-5 Accuracy:  {top5_acc * 100:.2f}%")
    print(f"  Precision:       {precision * 100:.2f}%")
    print(f"  Recall:          {recall * 100:.2f}%")
    print(f"  F1-Score:        {f1 * 100:.2f}%")

    # Detailed report
    unique_labels = sorted(set(labels) | set(preds))
    target_names = [class_names[i] if i < len(class_names) else str(i) for i in unique_labels]

    report_str = classification_report(
        labels, preds,
        labels=unique_labels,
        target_names=target_names,
        zero_division=0,
        output_dict=False
    )

    # Save full report to file
    with open(config.CLASSIFICATION_REPORT_PATH, 'w') as f:
        f.write("PRODUCTS-10K CLASSIFICATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Accuracy:      {accuracy * 100:.2f}%\n")
        f.write(f"Top-5 Accuracy: {top5_acc * 100:.2f}%\n")
        f.write(f"Precision: {precision * 100:.2f}% (weighted)\n")
        f.write(f"Recall:    {recall * 100:.2f}% (weighted)\n")
        f.write(f"F1-Score:  {f1 * 100:.2f}% (weighted)\n\n")
        f.write("Detailed Report:\n")
        f.write("-" * 70 + "\n")
        f.write(report_str)

    print(f"\n  Full report saved to: {config.CLASSIFICATION_REPORT_PATH}")

    return {
        'accuracy': accuracy,
        'top5_accuracy': top5_acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def plot_confusion_matrix(labels, preds, class_names):
    """Plot and save confusion matrix heatmap."""
    print(f"\n{'=' * 70}")
    print("  CONFUSION MATRIX")
    print(f"{'=' * 70}")

    unique_labels = sorted(set(labels) | set(preds))

    if len(unique_labels) == 0:
        print("  No predictions to plot.")
        return

    cm = confusion_matrix(labels, preds, labels=unique_labels)

    # For large number of classes, show top-20 most confused
    if len(unique_labels) > 30:
        # Find classes with most errors
        error_counts = {}
        for i, cls in enumerate(unique_labels):
            total_errors = cm[i].sum() - cm[i][i]
            error_counts[cls] = total_errors

        # Top 20 most confused classes
        top_confused = sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        top_indices = [unique_labels.index(cls) for cls, _ in top_confused]

        cm_subset = cm[np.ix_(top_indices, top_indices)]
        subset_names = [class_names[unique_labels[i]] if unique_labels[i] < len(class_names)
                        else str(unique_labels[i]) for i in top_indices]

        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(
            cm_subset, annot=True, fmt='d', cmap='Blues',
            xticklabels=subset_names,
            yticklabels=subset_names,
            ax=ax
        )
        ax.set_title('Confusion Matrix (Top 20 Most Confused Classes)',
                      fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(rotation=0, fontsize=8)

    else:
        display_names = [class_names[i] if i < len(class_names) else str(i) for i in unique_labels]

        fig, ax = plt.subplots(figsize=(max(10, len(unique_labels) * 0.5),
                                         max(8, len(unique_labels) * 0.4)))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=display_names,
            yticklabels=display_names,
            ax=ax
        )
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Confusion matrix saved to: {config.CONFUSION_MATRIX_PATH}")


def plot_misclassified_samples(labels, preds, probs, paths, class_names):
    """Display misclassified samples with actual/predicted labels and confidence."""
    print(f"\n{'=' * 70}")
    print("  MISCLASSIFIED SAMPLES")
    print(f"{'=' * 70}")

    # Find misclassified indices
    misclassified_mask = labels != preds
    misclassified_indices = np.where(misclassified_mask)[0]

    if len(misclassified_indices) == 0:
        print("  No misclassified samples! Perfect accuracy.")
        return

    # Sort by confidence (highest confidence wrong predictions are most interesting)
    confidences = [probs[i][preds[i]] for i in misclassified_indices]
    sorted_indices = np.argsort(confidences)[::-1]  # Highest confidence first
    top_indices = misclassified_indices[sorted_indices[:config.NUM_MISCLASSIFIED_SAMPLES]]

    num_samples = len(top_indices)
    cols = 5
    rows = (num_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.5 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    fig.suptitle('Misclassified Samples (Highest Confidence Errors)',
                 fontsize=16, fontweight='bold', y=1.02)

    for i, idx in enumerate(top_indices):
        row, col = i // cols, i % cols
        ax = axes[row][col]

        try:
            img = Image.open(paths[idx]).convert('RGB')
            ax.imshow(img)
        except Exception:
            ax.text(0.5, 0.5, 'Image\nUnavailable',
                    ha='center', va='center', fontsize=10)

        actual = class_names[labels[idx]] if labels[idx] < len(class_names) else str(labels[idx])
        predicted = class_names[preds[idx]] if preds[idx] < len(class_names) else str(preds[idx])
        confidence = probs[idx][preds[idx]] * 100

        ax.set_title(
            f'Actual: {actual}\nPred: {predicted}\nConf: {confidence:.1f}%',
            fontsize=9, color='red', fontweight='bold'
        )
        ax.axis('off')

    # Hide empty subplots
    for i in range(num_samples, rows * cols):
        row, col = i // cols, i % cols
        axes[row][col].axis('off')

    plt.tight_layout()
    plt.savefig(config.MISCLASSIFIED_PATH, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Total misclassified: {len(misclassified_indices)} / {len(labels)}")
    print(f"  Top {num_samples} misclassified saved to: {config.MISCLASSIFIED_PATH}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate():
    """Run complete evaluation pipeline."""
    print("\n" + "=" * 70)
    print("   PRODUCTS-10K MODEL EVALUATION")
    print("=" * 70)

    # Load class names
    with open(config.CLASS_NAMES_PATH, 'r') as f:
        idx_to_class = json.load(f)
    class_names = [idx_to_class[str(i)] for i in range(len(idx_to_class))]
    num_classes = len(class_names)
    print(f"\n  Classes: {num_classes}")

    # Load model
    model = get_model(num_classes)
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  Model loaded (best val_acc: {checkpoint['val_acc']*100:.2f}%)")

    # Get test DataLoader
    _, _, test_loader, _ = get_dataloaders()

    # Run inference
    labels, preds, probs, paths = run_inference(model, test_loader, config.DEVICE)

    # Generate reports
    metrics = generate_classification_report(labels, preds, probs, class_names)
    plot_confusion_matrix(labels, preds, class_names)
    plot_misclassified_samples(labels, preds, probs, paths, class_names)

    # Summary
    print(f"\n{'=' * 70}")
    print("  EVALUATION COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Top-1 Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"  Top-5 Accuracy:  {metrics['top5_accuracy']*100:.2f}%")
    print(f"  Precision:       {metrics['precision']*100:.2f}%")
    print(f"  Recall:          {metrics['recall']*100:.2f}%")
    print(f"  F1-Score:        {metrics['f1_score']*100:.2f}%")
    print(f"\n  All outputs saved to: {config.OUTPUT_DIR}")

    return metrics


if __name__ == "__main__":
    metrics = evaluate()
