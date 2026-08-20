"""
run_all.py — Master Script to Run the Entire Pipeline
========================================================
Executes all steps in order:
  1. Data Cleaning
  2. Model Training
  3. Model Evaluation
  4. Grad-CAM Generation

After this, launch Streamlit with:
    streamlit run app.py

Usage:
    python run_all.py
"""

import os
import sys
import time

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


def print_banner(step_num, title):
    """Print a formatted step banner."""
    print("\n\n")
    print("█" * 70)
    print(f"█  STEP {step_num}: {title}")
    print("█" * 70)
    print()


def main():
    start_time = time.time()

    print("=" * 70)
    print("  🚀 PRODUCTS-10K: COMPLETE PIPELINE EXECUTION")
    print("  EfficientNet-B0 Transfer Learning + Streamlit Deployment")
    print("=" * 70)

    # ── Step 1: Data Cleaning ─────────────────────────────────────────────
    print_banner(1, "DATA CLEANING")
    try:
        from data_cleaning import run_cleaning_pipeline
        report = run_cleaning_pipeline()
        print(f"\n  ✅ Step 1 Complete: {report['final_image_count']} clean images ready")
    except Exception as e:
        print(f"\n  ❌ Step 1 Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── Step 2: Model Training ────────────────────────────────────────────
    print_banner(2, "MODEL TRAINING")
    try:
        from train import train
        model, history = train()
        best_acc = max(history['val_acc']) * 100
        print(f"\n  ✅ Step 2 Complete: Best validation accuracy = {best_acc:.2f}%")
    except Exception as e:
        print(f"\n  ❌ Step 2 Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── Step 3: Model Evaluation ──────────────────────────────────────────
    print_banner(3, "MODEL EVALUATION")
    try:
        from evaluate import evaluate
        metrics = evaluate()
        print(f"\n  ✅ Step 3 Complete: Test accuracy = {metrics['accuracy']*100:.2f}%")
    except Exception as e:
        print(f"\n  ❌ Step 3 Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ── Step 4: Grad-CAM Generation ───────────────────────────────────────
    print_banner(4, "GRAD-CAM EXPLAINABILITY")
    try:
        from gradcam import generate_gradcam_samples
        generate_gradcam_samples()
        print(f"\n  ✅ Step 4 Complete: Grad-CAM visualizations saved")
    except Exception as e:
        print(f"\n  ⚠️  Step 4 Warning (non-critical): {e}")
        import traceback
        traceback.print_exc()

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print("\n\n")
    print("=" * 70)
    print("  ✅ ALL STEPS COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"""
  Total Pipeline Time: {minutes}m {seconds}s

  📊 Results:
     Clean Images:      {report['final_image_count']}
     Best Val Accuracy: {best_acc:.2f}%
     Test Accuracy:     {metrics['accuracy']*100:.2f}%
     Test Precision:    {metrics['precision']*100:.2f}%
     Test Recall:       {metrics['recall']*100:.2f}%
     Test F1-Score:     {metrics['f1_score']*100:.2f}%

  📁 Outputs saved to: outputs/
     ├── best_model.pth
     ├── training_history.json
     ├── training_curves.png
     ├── confusion_matrix.png
     ├── misclassified_samples.png
     ├── classification_report.txt
     ├── gradcam_samples.png
     └── class_names.json

  🌐 To launch the Streamlit web app:
     streamlit run app.py
""")


if __name__ == "__main__":
    main()
