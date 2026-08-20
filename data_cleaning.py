"""
data_cleaning.py — Data Cleaning Pipeline for Products-10K
============================================================
Performs:
  1. Corrupted image detection & removal (PIL verification)
  2. Duplicate image removal (ImageHash)
  3. Blurry image removal (Laplacian variance)
  4. Dark image removal (mean brightness)
  5. Resize all images to 224×224
  6. Convert all images to RGB
  7. Class balance analysis & report

Usage:
    python data_cleaning.py
"""

import os
import sys
import json
import shutil
import hashlib
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

try:
    import imagehash
except ImportError:
    print("imagehash not installed. Run: pip install imagehash")
    sys.exit(1)

try:
    import cv2
except ImportError:
    print("opencv-python not installed. Run: pip install opencv-python")
    sys.exit(1)

import config


def load_csv_data():
    """Load CSV and return DataFrame with image paths and class labels."""
    print("\n" + "=" * 70)
    print("📋 LOADING DATASET CSV")
    print("=" * 70)

    df = pd.read_csv(config.CSV_PATH)
    print(f"  Total entries in CSV: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Unique classes: {df['class'].nunique()}")

    # Filter to only images that actually exist on disk
    df['full_path'] = df['name'].apply(
        lambda x: os.path.join(config.RAW_IMAGE_DIR, x)
    )
    existing_mask = df['full_path'].apply(os.path.exists)
    missing_count = (~existing_mask).sum()

    print(f"  Images found on disk: {existing_mask.sum()}")
    print(f"  Images missing from disk: {missing_count}")

    df = df[existing_mask].reset_index(drop=True)
    return df


def step1_detect_corrupted(df):
    """Step 1: Detect and remove corrupted/unreadable images using PIL verification."""
    print("\n" + "=" * 70)
    print("🔍 STEP 1: DETECTING CORRUPTED IMAGES")
    print("=" * 70)

    valid_indices = []
    corrupted_files = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Checking images"):
        filepath = row['full_path']
        try:
            with Image.open(filepath) as img:
                img.verify()  # Verify image integrity
            # Re-open to actually load pixel data (verify() doesn't load pixels)
            with Image.open(filepath) as img:
                img.load()
            valid_indices.append(idx)
        except Exception as e:
            corrupted_files.append(filepath)

    removed = len(df) - len(valid_indices)
    df_clean = df.loc[valid_indices].reset_index(drop=True)

    print(f"  ✅ Valid images: {len(valid_indices)}")
    print(f"  ❌ Corrupted images removed: {removed}")
    if corrupted_files[:5]:
        print(f"  Examples: {[os.path.basename(f) for f in corrupted_files[:5]]}")

    return df_clean, {
        "corrupted_removed": removed,
        "corrupted_files": [os.path.basename(f) for f in corrupted_files[:20]]
    }


def step2_remove_duplicates(df):
    """Step 2: Remove duplicate images using perceptual hashing (ImageHash)."""
    print("\n" + "=" * 70)
    print("🔍 STEP 2: REMOVING DUPLICATE IMAGES")
    print("=" * 70)

    hashes = {}
    duplicates = []
    keep_indices = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Computing hashes"):
        filepath = row['full_path']
        try:
            with Image.open(filepath) as img:
                img_hash = imagehash.average_hash(img)

            # Check if this hash is too close to any existing hash
            is_duplicate = False
            for existing_hash, existing_idx in hashes.items():
                if abs(img_hash - existing_hash) <= config.HASH_DISTANCE_THRESHOLD:
                    duplicates.append(filepath)
                    is_duplicate = True
                    break

            if not is_duplicate:
                hashes[img_hash] = idx
                keep_indices.append(idx)

        except Exception:
            keep_indices.append(idx)  # Keep if can't hash (handle later)

    removed = len(df) - len(keep_indices)
    df_clean = df.loc[keep_indices].reset_index(drop=True)

    print(f"  ✅ Unique images kept: {len(keep_indices)}")
    print(f"  ❌ Duplicates removed: {removed}")

    return df_clean, {
        "duplicates_removed": removed,
        "duplicate_files": [os.path.basename(f) for f in duplicates[:20]]
    }


def step3_remove_blurry(df):
    """Step 3: Remove very blurry images using Laplacian variance."""
    print("\n" + "=" * 70)
    print("🔍 STEP 3: REMOVING BLURRY IMAGES")
    print("=" * 70)

    keep_indices = []
    blurry_files = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Checking blur"):
        filepath = row['full_path']
        try:
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                keep_indices.append(idx)
                continue

            # Laplacian variance — lower = more blurry
            laplacian_var = cv2.Laplacian(img, cv2.CV_64F).var()

            if laplacian_var >= config.BLUR_THRESHOLD:
                keep_indices.append(idx)
            else:
                blurry_files.append((filepath, laplacian_var))

        except Exception:
            keep_indices.append(idx)

    removed = len(df) - len(keep_indices)
    df_clean = df.loc[keep_indices].reset_index(drop=True)

    print(f"  ✅ Clear images kept: {len(keep_indices)}")
    print(f"  ❌ Blurry images removed: {removed}")
    print(f"  Blur threshold: {config.BLUR_THRESHOLD}")

    return df_clean, {
        "blurry_removed": removed,
        "blurry_files": [os.path.basename(f) for f, _ in blurry_files[:20]]
    }


def step4_remove_dark(df):
    """Step 4: Remove extremely dark images based on mean brightness."""
    print("\n" + "=" * 70)
    print("🔍 STEP 4: REMOVING DARK IMAGES")
    print("=" * 70)

    keep_indices = []
    dark_files = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Checking brightness"):
        filepath = row['full_path']
        try:
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                keep_indices.append(idx)
                continue

            mean_brightness = np.mean(img)

            if mean_brightness >= config.BRIGHTNESS_THRESHOLD:
                keep_indices.append(idx)
            else:
                dark_files.append((filepath, mean_brightness))

        except Exception:
            keep_indices.append(idx)

    removed = len(df) - len(keep_indices)
    df_clean = df.loc[keep_indices].reset_index(drop=True)

    print(f"  ✅ Normal brightness kept: {len(keep_indices)}")
    print(f"  ❌ Dark images removed: {removed}")
    print(f"  Brightness threshold: {config.BRIGHTNESS_THRESHOLD}")

    return df_clean, {
        "dark_removed": removed,
        "dark_files": [os.path.basename(f) for f, _ in dark_files[:20]]
    }


def step5_resize_and_convert(df):
    """Step 5 & 6: Resize all images to 224×224 and convert to RGB. Save to cleaned directory."""
    print("\n" + "=" * 70)
    print("🔍 STEP 5-6: RESIZE (224×224) + RGB CONVERSION")
    print("=" * 70)

    successful = 0
    failed = 0
    converted_to_rgb = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="  Processing images"):
        src_path = row['full_path']
        dst_path = os.path.join(config.CLEANED_IMAGE_DIR, row['name'])

        try:
            with Image.open(src_path) as img:
                # Convert to RGB if needed
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                    converted_to_rgb += 1

                # Resize to target size
                img = img.resize(
                    (config.IMAGE_SIZE, config.IMAGE_SIZE),
                    Image.LANCZOS
                )

                # Save cleaned image
                img.save(dst_path, 'JPEG', quality=95)
                successful += 1

        except Exception as e:
            failed += 1

    print(f"  ✅ Successfully processed: {successful}")
    print(f"  🔄 Converted to RGB: {converted_to_rgb}")
    print(f"  ❌ Failed to process: {failed}")

    return {
        "resized_count": successful,
        "rgb_converted": converted_to_rgb,
        "failed": failed
    }


def step7_class_balance_analysis(df):
    """Step 7: Analyze class balance and generate report."""
    print("\n" + "=" * 70)
    print("📊 STEP 7: CLASS BALANCE ANALYSIS")
    print("=" * 70)

    class_counts = Counter(df['class'].values)
    counts = list(class_counts.values())

    stats = {
        "total_classes": len(class_counts),
        "total_images": len(df),
        "min_images_per_class": int(min(counts)),
        "max_images_per_class": int(max(counts)),
        "mean_images_per_class": round(sum(counts) / len(counts), 2),
        "median_images_per_class": int(sorted(counts)[len(counts) // 2]),
    }

    print(f"  Total classes: {stats['total_classes']}")
    print(f"  Total images: {stats['total_images']}")
    print(f"  Min per class: {stats['min_images_per_class']}")
    print(f"  Max per class: {stats['max_images_per_class']}")
    print(f"  Mean per class: {stats['mean_images_per_class']}")
    print(f"  Median per class: {stats['median_images_per_class']}")

    # Top-N class selection
    if config.TOP_N_CLASSES is not None:
        top_classes = [cls for cls, _ in class_counts.most_common(config.TOP_N_CLASSES)]
        df_filtered = df[df['class'].isin(top_classes)].reset_index(drop=True)
        stats['top_n_classes'] = config.TOP_N_CLASSES
        stats['images_after_top_n_filter'] = len(df_filtered)

        print(f"\n  🎯 Using top {config.TOP_N_CLASSES} classes:")
        print(f"  Images after filter: {len(df_filtered)}")

        return df_filtered, stats
    else:
        return df, stats


def save_cleaned_csv(df):
    """Save the cleaned dataset CSV for training."""
    csv_path = os.path.join(config.CLEANED_DIR, "cleaned_dataset.csv")
    df[['name', 'class']].to_csv(csv_path, index=False)
    print(f"\n  💾 Cleaned CSV saved to: {csv_path}")
    return csv_path


def run_cleaning_pipeline():
    """Execute the full data cleaning pipeline."""
    print("\n" + "🚀" * 35)
    print("   PRODUCTS-10K DATA CLEANING PIPELINE")
    print("🚀" * 35)

    report = {}
    report['original_csv_entries'] = None
    report['original_images_on_disk'] = None

    # Load data
    df = load_csv_data()
    report['original_csv_entries'] = len(pd.read_csv(config.CSV_PATH))
    report['original_images_on_disk'] = len(df)
    report['images_missing_from_disk'] = report['original_csv_entries'] - report['original_images_on_disk']

    # Step 7: Filter Top-N classes FIRST to make pipeline fast
    df, step7_stats = step7_class_balance_analysis(df)
    report['step7_class_balance'] = step7_stats
    report['after_step7'] = len(df)

    # Step 1: Corrupted images
    df, step1_stats = step1_detect_corrupted(df)
    report['step1_corrupted'] = step1_stats
    report['after_step1'] = len(df)

    # Step 2: Duplicates
    df, step2_stats = step2_remove_duplicates(df)
    report['step2_duplicates'] = step2_stats
    report['after_step2'] = len(df)

    # Step 3: Blurry images
    df, step3_stats = step3_remove_blurry(df)
    report['step3_blurry'] = step3_stats
    report['after_step3'] = len(df)

    # Step 4: Dark images
    df, step4_stats = step4_remove_dark(df)
    report['step4_dark'] = step4_stats
    report['after_step4'] = len(df)

    # Step 5-6: Resize & RGB conversion (on filtered dataset)
    step5_stats = step5_resize_and_convert(df)
    report['step5_6_resize_rgb'] = step5_stats

    # Save cleaned CSV
    csv_path = save_cleaned_csv(df)
    report['cleaned_csv_path'] = csv_path
    report['final_image_count'] = len(df)

    # Save cleaning report
    with open(config.CLEANING_REPORT_PATH, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 70)
    print("📊 CLEANING PIPELINE SUMMARY")
    print("=" * 70)
    print(f"""
  Original CSV entries:        {report['original_csv_entries']}
  Images on disk:              {report['original_images_on_disk']}
  Missing from disk:           {report['images_missing_from_disk']}
  ─────────────────────────────────────────
  After corrupted removal:     {report['after_step1']}
  After duplicate removal:     {report['after_step2']}
  After blurry removal:        {report['after_step3']}
  After dark removal:          {report['after_step4']}
  After class filter (top-N):  {report['after_step7']}
  ─────────────────────────────────────────
  ✅ Final clean dataset:      {report['final_image_count']} images
  📁 Saved to:                 {config.CLEANED_IMAGE_DIR}
  📋 Report saved to:          {config.CLEANING_REPORT_PATH}
""")

    return report


if __name__ == "__main__":
    report = run_cleaning_pipeline()
