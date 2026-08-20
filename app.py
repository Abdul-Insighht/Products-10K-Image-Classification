"""
app.py — Streamlit Deployment for Products-10K Classifier
============================================================
Premium UI with:
  - Image upload (drag & drop / file picker) with validation
  - Real-time prediction with confidence scores
  - Top-5 predictions with bar chart
  - Grad-CAM heatmap visualization
  - Evaluation dashboard (training curves, confusion matrix, metrics)
  - Security: upload size limits, image validation, HTML sanitization

Usage:
    streamlit run app.py
"""

import os
import json
import html as html_module

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt

import config
from model import get_model
from dataset import get_val_test_transforms
from gradcam import GradCAM, overlay_heatmap


# Set PIL decompression bomb limit
Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Products-10K Classifier",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* ── Global Canvas ────────────────────────────────── */
    .main { background-color: #f8fafc !important; }
    .stApp { background-color: #f8fafc !important; color: #0f172a !important; }

    /* ── Header ────────────────────────────────────────── */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #0f172a 0%, #ea580c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        text-align: center;
        color: #475569;
        font-size: 1.1rem;
        margin-top: 0;
        margin-bottom: 2rem;
        font-weight: 500;
    }

    /* ── Cards & Containers ────────────────────────────── */
    .prediction-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.8rem;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.06);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .prediction-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 25px -4px rgba(234, 88, 12, 0.1);
    }

    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #ea580c;
    }
    .metric-label {
        color: #64748b;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        margin-top: 0.4rem;
    }

    /* ── Confidence Badges ─────────────────────────────── */
    .confidence-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1rem;
        color: white;
    }
    .confidence-high { background: linear-gradient(135deg, #16a34a 0%, #22c55e 100%); }
    .confidence-mid { background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%); }
    .confidence-low { background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%); }

    /* ── Upload Area ──────────────────────────────────── */
    .upload-area {
        border: 2px dashed #cbd5e1;
        border-radius: 14px;
        padding: 2.5rem;
        text-align: center;
        background: #ffffff;
        transition: border-color 0.2s, background-color 0.2s;
    }
    .upload-area:hover {
        border-color: #ea580c;
        background-color: #fff7ed;
    }
    .upload-area h3 { color: #0f172a; margin-bottom: 0.5rem; }
    .upload-area p { color: #64748b; margin: 0; }

    /* ── Top-5 Prediction Bars ───────────────────────── */
    .top5-item {
        position: relative;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        margin-bottom: 0.45rem;
        height: 38px;
        overflow: hidden;
        display: flex;
        align-items: center;
        padding: 0 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    .top5-fill {
        position: absolute;
        left: 0;
        top: 0;
        bottom: 0;
        border-radius: 7px;
        transition: width 0.4s ease;
        z-index: 1;
    }
    .top5-content {
        position: relative;
        z-index: 2;
        display: flex;
        justify-content: space-between;
        align-items: center;
        width: 100%;
        font-weight: 600;
        font-size: 0.88rem;
        color: #0f172a;
        white-space: nowrap;
    }
    .top5-label {
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .top5-rank {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 22px;
        height: 22px;
        border-radius: 50%;
        font-size: 0.75rem;
        font-weight: 700;
    }

    /* ── Sidebar & Navigation ─────────────────────────── */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h1 {
        color: #0f172a !important;
    }

    /* ── Footer ───────────────────────────────────────── */
    .footer {
        text-align: center;
        color: #64748b;
        padding: 2rem 0;
        font-size: 0.85rem;
        border-top: 1px solid #e2e8f0;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECURITY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def sanitize_text(text):
    """Escape HTML special characters to prevent XSS injection."""
    return html_module.escape(str(text))


def validate_uploaded_image(uploaded_file):
    """
    Validate an uploaded file for security.

    Returns:
        (image, error_message) — image is None if validation fails
    """
    # Check file size
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > config.MAX_UPLOAD_SIZE_MB:
        return None, f"File too large ({file_size_mb:.1f} MB). Maximum is {config.MAX_UPLOAD_SIZE_MB} MB."

    # Check extension
    file_ext = uploaded_file.name.rsplit('.', 1)[-1].lower() if '.' in uploaded_file.name else ''
    if file_ext not in config.ALLOWED_EXTENSIONS:
        return None, f"Invalid file type '.{file_ext}'. Allowed: {', '.join(config.ALLOWED_EXTENSIONS)}"

    # Try to open and verify as actual image
    try:
        image = Image.open(uploaded_file)
        image.verify()
        # Re-open after verify (verify() doesn't load pixel data)
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert('RGB')
        return image, None
    except Exception:
        return None, "File is not a valid image or is corrupted."


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING (CACHED)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_model_and_classes():
    """Load model and class names (cached to avoid reloading)."""
    # Load class names
    if not os.path.exists(config.CLASS_NAMES_PATH):
        return None, None, "Class names file not found. Run train.py first!"

    with open(config.CLASS_NAMES_PATH, 'r') as f:
        idx_to_class = json.load(f)
    class_names = [idx_to_class[str(i)] for i in range(len(idx_to_class))]
    num_classes = len(class_names)

    # Load model
    if not os.path.exists(config.BEST_MODEL_PATH):
        return None, class_names, "Model checkpoint not found. Run train.py first!"

    model = get_model(num_classes)
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, class_names, None


def predict_image(model, image, class_names):
    """Run prediction on a PIL image."""
    transform = get_val_test_transforms()
    input_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)[0]
        top5_probs, top5_indices = torch.topk(probs, min(5, len(class_names)))

    top5 = [
        (class_names[idx.item()], prob.item() * 100)
        for idx, prob in zip(top5_indices, top5_probs)
    ]

    return top5, input_tensor


def generate_gradcam_overlay(model, input_tensor, image):
    """Generate Grad-CAM overlay for the uploaded image with proper cleanup."""
    gradcam = None
    try:
        gradcam = GradCAM(model)
        heatmap, _, _ = gradcam.generate(input_tensor)
        original_np = np.array(image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
        overlaid = overlay_heatmap(original_np, heatmap, alpha=0.4)
        return overlaid
    except Exception:
        return None
    finally:
        # Always clean up hooks to prevent memory leaks
        if gradcam is not None:
            gradcam.remove_hooks()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown('<h1 class="hero-title">Products-10K Classifier</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">AI-Powered Product Image Classification | '
        'EfficientNet-B0 | Transfer Learning</p>',
        unsafe_allow_html=True
    )

    # ── Sidebar ───────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## Settings")
        show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)
        show_dashboard = st.checkbox("Show Evaluation Dashboard", value=False)

        st.markdown("---")
        st.markdown("## Model Info")
        st.markdown(f"- **Architecture**: EfficientNet-B0")
        st.markdown(f"- **Input Size**: {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
        st.markdown(f"- **Device**: {config.DEVICE}")

        if os.path.exists(config.BEST_MODEL_PATH):
            checkpoint = torch.load(config.BEST_MODEL_PATH, map_location='cpu', weights_only=False)
            st.markdown(f"- **Best Val Acc**: {checkpoint.get('val_acc', 0)*100:.1f}%")
            st.markdown(f"- **Classes**: {checkpoint.get('num_classes', 'N/A')}")

        st.markdown("---")
        st.markdown("## Pipeline")
        st.markdown("1. Data Cleaning")
        st.markdown("2. Augmentation + MixUp")
        st.markdown("3. Transfer Learning")
        st.markdown("4. Evaluation")
        st.markdown("5. Deployment")

    # ── Load Model ────────────────────────────────────────────────────────
    model, class_names, error = load_model_and_classes()

    if error:
        st.error(f"Error: {sanitize_text(error)}")
        st.info("Please run the training pipeline first:\n\n"
                "```bash\npython data_cleaning.py\npython train.py\npython evaluate.py\n```")
        return

    # ── Tab Layout ────────────────────────────────────────────────────────
    tab1, tab2 = st.tabs(["Predict", "Evaluation Dashboard"])

    # ══════════════════════════════════════════════════════════════════════
    # TAB 1: PREDICTION
    # ══════════════════════════════════════════════════════════════════════
    with tab1:
        col_upload, col_results = st.columns([1, 1], gap="large")

        with col_upload:
            st.markdown("### Upload Product Image")
            uploaded_file = st.file_uploader(
                "Drag and drop or click to upload",
                type=list(config.ALLOWED_EXTENSIONS),
                help=f"Upload any product image for classification (max {config.MAX_UPLOAD_SIZE_MB} MB)"
            )

            if uploaded_file:
                # Validate uploaded file
                image, validation_error = validate_uploaded_image(uploaded_file)

                if validation_error:
                    st.error(f"Upload rejected: {sanitize_text(validation_error)}")
                    predict_btn = False
                else:
                    st.image(image, caption="Uploaded Image", use_container_width=True)
                    predict_btn = st.button(
                        "Predict Category",
                        use_container_width=True,
                        type="primary"
                    )
            else:
                predict_btn = False
                image = None
                st.markdown(
                    '<div class="upload-area">'
                    '<h3>Drop your product image here</h3>'
                    f'<p>Supports: {", ".join(config.ALLOWED_EXTENSIONS).upper()} (max {config.MAX_UPLOAD_SIZE_MB} MB)</p>'
                    '</div>',
                    unsafe_allow_html=True
                )

        with col_results:
            if uploaded_file and predict_btn and image is not None:
                st.markdown("### Prediction Results")

                with st.spinner("Analyzing image..."):
                    top5, input_tensor = predict_image(model, image, class_names)

                    # Main prediction
                    pred_class, pred_conf = top5[0]
                    safe_pred_class = sanitize_text(pred_class)

                    # Confidence badge color
                    if pred_conf >= 70:
                        badge_class = "confidence-high"
                    elif pred_conf >= 40:
                        badge_class = "confidence-mid"
                    else:
                        badge_class = "confidence-low"

                    st.markdown(f"""
                    <div class="prediction-card">
                        <h3 style="color: #475569; margin-bottom: 0.3rem;">
                            Predicted Category
                        </h3>
                        <h1 style="color: #0f172a; font-size: 2.2rem; margin: 0.3rem 0;">
                            Class {safe_pred_class}
                        </h1>
                        <span class="confidence-badge {badge_class}">
                            {pred_conf:.2f}% Confidence
                        </span>
                    </div>
                    """, unsafe_allow_html=True)

                    # Top-5 predictions
                    st.markdown("#### Top-5 Predictions")
                    for i, (cls, prob) in enumerate(top5):
                        safe_cls = sanitize_text(cls)
                        is_top = (i == 0)
                        fill_gradient = "linear-gradient(90deg, rgba(234, 88, 12, 0.35), rgba(249, 115, 22, 0.15))" if is_top else "linear-gradient(90deg, rgba(148, 163, 184, 0.25), rgba(226, 232, 240, 0.1))"
                        rank_bg = "#ea580c" if is_top else "#e2e8f0"
                        rank_color = "#ffffff" if is_top else "#475569"
                        prob_color = "#ea580c" if is_top else "#475569"
                        fill_width = max(prob, 2.5)

                        st.markdown(f"""
                        <div class="top5-item">
                            <div class="top5-fill" style="width: {fill_width:.2f}%; background: {fill_gradient};"></div>
                            <div class="top5-content">
                                <span class="top5-label">
                                    <span class="top5-rank" style="background: {rank_bg}; color: {rank_color};">{i+1}</span>
                                    <span>Class {safe_cls}</span>
                                </span>
                                <span style="font-weight: 700; color: {prob_color};">{prob:.2f}%</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Grad-CAM
                    if show_gradcam:
                        st.markdown("#### Grad-CAM Visualization")
                        st.caption("Highlighted regions show where the model focused for its prediction")

                        with st.spinner("Generating Grad-CAM..."):
                            overlaid = generate_gradcam_overlay(model, input_tensor, image)
                            if overlaid is not None:
                                col_orig, col_cam = st.columns(2)
                                with col_orig:
                                    st.image(
                                        image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
                                        caption="Original",
                                        use_container_width=True
                                    )
                                with col_cam:
                                    st.image(
                                        overlaid,
                                        caption="Grad-CAM Heatmap",
                                        use_container_width=True
                                    )
                            else:
                                st.warning("Could not generate Grad-CAM visualization.")

            elif not uploaded_file:
                st.markdown("""
                <div class="prediction-card" style="text-align: center; padding: 3rem;">
                    <h3 style="color: #0f172a; margin-bottom: 0.5rem;">Upload an image to get started</h3>
                    <p style="color: #64748b;">
                        The AI will classify your product image and show
                        confidence scores with visual explanations.
                    </p>
                </div>
                """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    # TAB 2: EVALUATION DASHBOARD
    # ══════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("### Model Evaluation Dashboard")

        # ── Metric Cards ─────────────────────────────────────────────────
        if os.path.exists(config.CLASSIFICATION_REPORT_PATH):
            with open(config.CLASSIFICATION_REPORT_PATH, 'r') as f:
                report_text = f.read()

            # Parse metrics from report
            metrics = {}
            for line in report_text.split('\n'):
                for key in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
                    if line.strip().startswith(key):
                        try:
                            value = float(line.split(':')[1].strip().replace('%', '').strip())
                            metrics[key] = value
                        except (ValueError, IndexError):
                            pass

            if metrics:
                cols = st.columns(4)
                for i, (name, value) in enumerate(metrics.items()):
                    with cols[i]:
                        safe_name = sanitize_text(name)
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{value:.1f}%</div>
                            <div class="metric-label">{safe_name}</div>
                        </div>
                        """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

        # ── Training Curves ──────────────────────────────────────────────
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Training Curves")
            if os.path.exists(config.TRAINING_CURVES_PATH):
                st.image(config.TRAINING_CURVES_PATH, use_container_width=True)
            else:
                st.info("Training curves not available. Run train.py first.")

        with col2:
            st.markdown("#### Confusion Matrix")
            if os.path.exists(config.CONFUSION_MATRIX_PATH):
                st.image(config.CONFUSION_MATRIX_PATH, use_container_width=True)
            else:
                st.info("Confusion matrix not available. Run evaluate.py first.")

        # ── Misclassified Samples ────────────────────────────────────────
        st.markdown("#### Misclassified Examples")
        if os.path.exists(config.MISCLASSIFIED_PATH):
            st.image(config.MISCLASSIFIED_PATH, use_container_width=True)
        else:
            st.info("Misclassified samples not available. Run evaluate.py first.")

        # ── Grad-CAM Samples ─────────────────────────────────────────────
        st.markdown("#### Grad-CAM Samples")
        if os.path.exists(config.GRADCAM_SAMPLES_PATH):
            st.image(config.GRADCAM_SAMPLES_PATH, use_container_width=True)
        else:
            st.info("Grad-CAM samples not available. Run gradcam.py first.")

        # ── Classification Report ────────────────────────────────────────
        st.markdown("#### Full Classification Report")
        if os.path.exists(config.CLASSIFICATION_REPORT_PATH):
            with open(config.CLASSIFICATION_REPORT_PATH, 'r') as f:
                st.code(f.read(), language='text')
        else:
            st.info("Classification report not available. Run evaluate.py first.")

        # ── Cleaning Report ──────────────────────────────────────────────
        st.markdown("#### Data Cleaning Report")
        if os.path.exists(config.CLEANING_REPORT_PATH):
            with open(config.CLEANING_REPORT_PATH, 'r') as f:
                cleaning_data = json.load(f)

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Original Images", cleaning_data.get('original_images_on_disk', 'N/A'))
            with col_b:
                st.metric("After Cleaning", cleaning_data.get('final_image_count', 'N/A'))
            with col_c:
                orig = cleaning_data.get('original_images_on_disk', 0)
                final = cleaning_data.get('final_image_count', 0)
                removed = orig - final if orig and final else 'N/A'
                st.metric("Images Removed", removed)

            with st.expander("Full Cleaning Report"):
                st.json(cleaning_data)
        else:
            st.info("Cleaning report not available. Run data_cleaning.py first.")

    # ── Footer ────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="footer">
        <p>Products-10K Image Classifier | Built with EfficientNet-B0 + PyTorch + Streamlit</p>
        <p>Data Cleaning | Augmentation + MixUp | Transfer Learning | Evaluation | Deployment</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
