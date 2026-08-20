"""
gradcam.py — Grad-CAM Explainability for Products-10K
========================================================
Generates Grad-CAM heatmaps showing which image regions
influenced the model's prediction.

Targets the last convolutional layer of EfficientNet-B0.
Includes safe hook cleanup to prevent memory leaks.

Usage:
    python gradcam.py
    
    # Or use programmatically:
    from gradcam import GradCAM, generate_gradcam_visualization
"""

import os
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
import sys
if 'streamlit' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

import config
from model import get_model
from dataset import get_val_test_transforms


# ═══════════════════════════════════════════════════════════════════════════════
# GRAD-CAM IMPLEMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

class GradCAM:
    """
    Grad-CAM: Visual Explanations from Deep Networks.

    Produces a heatmap highlighting the regions of the input image
    that are most important for the predicted class.

    Works by computing the gradient of the target class score with
    respect to the feature maps of the last convolutional layer.

    Always call remove_hooks() when done to prevent memory leaks,
    or use as a context manager:
        with GradCAM(model) as gradcam:
            heatmap, pred, conf = gradcam.generate(input_tensor)
    """

    def __init__(self, model, target_layer=None):
        """
        Args:
            model: The trained model
            target_layer: Target convolutional layer (default: last conv layer of EfficientNet)
        """
        self.model = model
        self.model.eval()

        # Default to last feature block of EfficientNet-B0
        if target_layer is None:
            self.target_layer = model.features[-1]
        else:
            self.target_layer = target_layer

        self.gradients = None
        self.activations = None
        self._hook_handles = []

        # Register hooks
        self._register_hooks()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()
        return False

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        h1 = self.target_layer.register_forward_hook(forward_hook)
        h2 = self.target_layer.register_full_backward_hook(backward_hook)
        self._hook_handles = [h1, h2]

    def remove_hooks(self):
        """Remove registered hooks to prevent memory leaks."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles = []
        self.gradients = None
        self.activations = None

    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Preprocessed input image tensor (1, 3, H, W)
            target_class: Target class index (default: predicted class)

        Returns:
            heatmap: Grad-CAM heatmap (H, W) in range [0, 1]
            predicted_class: The predicted class index
            confidence: Prediction confidence (softmax probability)
        """
        input_tensor = input_tensor.to(config.DEVICE)

        # Forward pass
        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        confidence = probs[0, target_class].item()

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for the target class
        target_score = output[0, target_class]
        target_score.backward()

        # Safety check: ensure gradients were captured
        if self.gradients is None or self.activations is None:
            # Return uniform heatmap if hooks failed
            cam = np.ones((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32) * 0.5
            return cam, target_class, confidence

        # Compute Grad-CAM
        gradients = self.gradients[0]          # (C, H, W)
        activations = self.activations[0]      # (C, H, W)

        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))   # (C,)

        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32).to(config.DEVICE)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU (only positive contributions)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to input image size
        cam = cam.cpu().numpy()
        cam = cv2.resize(cam, (config.IMAGE_SIZE, config.IMAGE_SIZE))

        return cam, target_class, confidence


def overlay_heatmap(image, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on the original image.

    Args:
        image: Original image as numpy array (H, W, 3) in range [0, 255]
        heatmap: Grad-CAM heatmap (H, W) in range [0, 1]
        alpha: Overlay transparency

    Returns:
        overlaid: Image with heatmap overlay
    """
    # Convert heatmap to colormap
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Ensure image is uint8
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)

    # Resize if needed
    if image.shape[:2] != heatmap_colored.shape[:2]:
        heatmap_colored = cv2.resize(heatmap_colored, (image.shape[1], image.shape[0]))

    # Overlay
    overlaid = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

    return overlaid


def generate_gradcam_for_image(model, image_path, class_names, gradcam_obj=None):
    """
    Generate Grad-CAM visualization for a single image.

    Args:
        model: Trained model
        image_path: Path to the image
        class_names: List of class name strings
        gradcam_obj: Optional pre-created GradCAM object

    Returns:
        original_image: Original PIL image
        overlaid_image: Image with Grad-CAM overlay
        predicted_class: Class name string
        confidence: Prediction confidence
        top5_predictions: List of (class_name, confidence) tuples
    """
    # Load and preprocess image
    transform = get_val_test_transforms()
    original_image = Image.open(image_path).convert('RGB')
    input_tensor = transform(original_image).unsqueeze(0)

    # Generate Grad-CAM
    owns_gradcam = gradcam_obj is None
    if owns_gradcam:
        gradcam_obj = GradCAM(model)

    try:
        heatmap, pred_idx, confidence = gradcam_obj.generate(input_tensor)

        # Get top-5 predictions
        input_tensor = input_tensor.to(config.DEVICE)
        with torch.no_grad():
            output = model(input_tensor)
            probs = F.softmax(output, dim=1)[0]
            top5_probs, top5_indices = torch.topk(probs, min(5, len(class_names)))

        top5_predictions = [
            (class_names[idx.item()] if idx.item() < len(class_names) else str(idx.item()),
             prob.item())
            for idx, prob in zip(top5_indices, top5_probs)
        ]

        # Create overlay
        original_np = np.array(original_image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
        overlaid = overlay_heatmap(original_np, heatmap)

        predicted_class = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)

        return original_image, overlaid, predicted_class, confidence, top5_predictions
    finally:
        # Clean up hooks if we created the GradCAM object
        if owns_gradcam:
            gradcam_obj.remove_hooks()


def generate_gradcam_samples():
    """Generate Grad-CAM visualizations for sample test images."""
    print(f"\n{'=' * 70}")
    print("  GENERATING GRAD-CAM VISUALIZATIONS")
    print(f"{'=' * 70}")

    # Load class names
    with open(config.CLASS_NAMES_PATH, 'r') as f:
        idx_to_class = json.load(f)
    class_names = [idx_to_class[str(i)] for i in range(len(idx_to_class))]
    num_classes = len(class_names)

    # Load model
    model = get_model(num_classes)
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Create Grad-CAM with context manager for safe cleanup
    with GradCAM(model) as gradcam:
        # Get sample images from cleaned dataset
        import pandas as pd
        cleaned_csv = os.path.join(config.CLEANED_DIR, "cleaned_dataset.csv")
        df = pd.read_csv(cleaned_csv)

        # Take random samples
        samples = df.sample(n=min(config.GRADCAM_NUM_SAMPLES, len(df)), random_state=42)

        num_samples = len(samples)
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)

        fig.suptitle('Grad-CAM Explainability Visualizations',
                     fontsize=16, fontweight='bold', y=1.01)

        for i, (_, row) in enumerate(samples.iterrows()):
            img_path = os.path.join(config.CLEANED_IMAGE_DIR, row['name'])
            if not os.path.exists(img_path):
                continue

            try:
                orig_img, overlaid, pred_class, conf, top5 = generate_gradcam_for_image(
                    model, img_path, class_names, gradcam
                )

                # Original image
                axes[i][0].imshow(orig_img.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
                axes[i][0].set_title('Original Image', fontsize=10)
                axes[i][0].axis('off')

                # Grad-CAM overlay
                axes[i][1].imshow(overlaid)
                axes[i][1].set_title('Grad-CAM Overlay', fontsize=10)
                axes[i][1].axis('off')

                # Top-5 predictions bar chart
                names = [p[0] for p in top5]
                probs = [p[1] * 100 for p in top5]
                colors = ['#2ecc71' if j == 0 else '#3498db' for j in range(len(names))]
                bars = axes[i][2].barh(range(len(names)), probs, color=colors)
                axes[i][2].set_yticks(range(len(names)))
                axes[i][2].set_yticklabels(names, fontsize=8)
                axes[i][2].set_xlabel('Confidence (%)', fontsize=9)
                axes[i][2].set_title(f'Predicted: Class {pred_class} ({conf*100:.1f}%)',
                                      fontsize=10, fontweight='bold')
                axes[i][2].invert_yaxis()

                # Add value labels on bars
                for bar, prob in zip(bars, probs):
                    axes[i][2].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                                    f'{prob:.1f}%', va='center', fontsize=8)

            except Exception as e:
                print(f"  Warning: Error processing {row['name']}: {e}")

    plt.tight_layout()
    plt.savefig(config.GRADCAM_SAMPLES_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Grad-CAM samples saved to: {config.GRADCAM_SAMPLES_PATH}")


if __name__ == "__main__":
    generate_gradcam_samples()
