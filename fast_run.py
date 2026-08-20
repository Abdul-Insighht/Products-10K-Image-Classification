"""
fast_run.py — Fast Training & Evaluation Execution
==================================================
Skips data cleaning (already completed) and directly executes:
  1. Model Training (train.py)
  2. Model Evaluation (evaluate.py)
  3. Grad-CAM Samples (gradcam.py)
"""

import time
import sys

from train import train
from evaluate import evaluate
from gradcam import generate_gradcam_samples

def main():
    print("=" * 70)
    print("  🚀 OPTION B: FAST-TRACK EFFICIENTNET-B3 PIPELINE (288x288)")
    print("=" * 70)

    start_time = time.time()

    # Step 1: Model Training
    print("\n█  STEP 1: MODEL TRAINING (EfficientNet-B3)")
    model, history = train()
    best_acc = max(history['val_acc']) * 100
    print(f"\n  ✅ Training Complete: Best Val Acc = {best_acc:.2f}%")

    # Step 2: Evaluation
    print("\n█  STEP 2: MODEL EVALUATION")
    metrics = evaluate()

    # Step 3: Grad-CAM
    print("\n█  STEP 3: GRAD-CAM HEATMAPS")
    try:
        generate_gradcam_samples()
        print("  ✅ Grad-CAM heatmaps generated")
    except Exception as e:
        print(f"  ⚠️ Grad-CAM warning: {e}")

    elapsed = time.time() - start_time
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)

    print("\n" + "=" * 70)
    print(f"  🎉 PIPELINE COMPLETE in {mins}m {secs}s!")
    print(f"  Final Test Top-1 Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  Final Test Top-5 Accuracy: {metrics['top5_accuracy']*100:.2f}%")
    print("=" * 70)

if __name__ == "__main__":
    main()
