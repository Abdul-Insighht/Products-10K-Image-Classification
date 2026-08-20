"""
model.py — EfficientNet-B0 Transfer Learning Model
=====================================================
Loads pretrained EfficientNet-B0 with a deep classifier head
featuring BatchNorm + hidden layers for better generalization.

Usage:
    from model import get_model
    model = get_model(num_classes=50)
"""

import torch
import torch.nn as nn
from torchvision import models

import config


def get_model(num_classes):
    """
    Build EfficientNet-B0 model with deep classifier head.

    Architecture:
        Input Image (224×224×3)
            ↓
        Pretrained EfficientNet-B0 Backbone (optionally fine-tuned)
            ↓
        Adaptive Average Pooling → 1280-dim feature vector
            ↓
        BatchNorm(1280) → Dropout(0.4) → Linear(512) → ReLU
            ↓
        BatchNorm(512) → Dropout(0.3) → Linear(num_classes)
            ↓
        Softmax (via CrossEntropyLoss)

    Args:
        num_classes: Number of output classes

    Returns:
        model: PyTorch model ready for training
    """
    print(f"\n{'=' * 70}")
    print(f"  BUILDING MODEL: {config.MODEL_NAME.upper()}")
    print(f"{'=' * 70}")

    # Load pretrained EfficientNet model based on config
    if config.MODEL_NAME.lower() == "efficientnet_b3":
        weights = models.EfficientNet_B3_Weights.DEFAULT
        model = models.efficientnet_b3(weights=weights)
        print(f"  Loaded pretrained EfficientNet-B3 (ImageNet weights)")
    else:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        print(f"  Loaded pretrained EfficientNet-B0 (ImageNet weights)")

    # Freeze backbone layers if configured
    if config.FREEZE_BACKBONE:
        for param in model.features.parameters():
            param.requires_grad = False
        print(f"  Backbone layers frozen (feature extractor mode)")
    else:
        print(f"  Backbone layers unfrozen (fine-tuning mode)")

    # Replace classifier head with a deeper architecture
    # Original: Linear(1280, 1000) for ImageNet
    # New: Deep head with BatchNorm + hidden layers for better generalization
    in_features = model.classifier[1].in_features
    hidden_size = config.CLASSIFIER_HIDDEN_SIZE

    model.classifier = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(p=config.DROPOUT_RATE),
        nn.Linear(in_features, hidden_size),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(hidden_size),
        nn.Dropout(p=max(config.DROPOUT_RATE - 0.1, 0.1)),
        nn.Linear(hidden_size, num_classes)
    )

    print(f"  Classifier head: {in_features} -> {hidden_size} -> {num_classes}")
    print(f"  Dropout rates: {config.DROPOUT_RATE} / {round(max(config.DROPOUT_RATE - 0.1, 0.1), 2)}")

    # Initialize classifier weights properly (Kaiming for ReLU layers)
    for m in model.classifier.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    print(f"  Classifier weights initialized (Kaiming Normal)")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"\n  Parameter Summary:")
    print(f"    Total parameters:     {total_params:,}")
    print(f"    Trainable parameters: {trainable_params:,}")
    print(f"    Frozen parameters:    {frozen_params:,}")

    # Move to device
    model = model.to(config.DEVICE)
    print(f"  Device: {config.DEVICE}")

    return model


def load_trained_model(num_classes, model_path=None):
    """
    Load a trained model from checkpoint.

    Args:
        num_classes: Number of output classes
        model_path: Path to model checkpoint (default: config.BEST_MODEL_PATH)

    Returns:
        model: Loaded model in eval mode
    """
    if model_path is None:
        model_path = config.BEST_MODEL_PATH

    model = get_model(num_classes)
    checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=False)

    # Handle both full checkpoint dict and raw state_dict
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print(f"  Model loaded from: {model_path}")

    return model


if __name__ == "__main__":
    # Quick test
    model = get_model(num_classes=50)
    print(f"\nModel built successfully!")

    # Test forward pass (use eval mode + batch_size=2 for BatchNorm compatibility)
    model.eval()
    dummy_input = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE).to(config.DEVICE)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
