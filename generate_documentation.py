"""
generate_documentation.py — Generate Complete Project Documentation (DOCX)
===========================================================================
Creates a comprehensive, user-friendly documentation file in DOCX format
covering every aspect of the Products-10K Image Classification project.

Usage:
    python generate_documentation.py
"""

import os
import json
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CLEANED_DIR = os.path.join(BASE_DIR, "cleaned_data")
DOC_OUTPUT_PATH = os.path.join(BASE_DIR, "Products_10K_Image_Classification_Documentation.docx")

# ─── Helper Functions ────────────────────────────────────────────────────────

def set_cell_shading(cell, color_hex):
    """Set background color for a table cell."""
    shading_elm = OxmlElement('w:shd')
    shading_elm.set(qn('w:fill'), color_hex)
    shading_elm.set(qn('w:val'), 'clear')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def add_styled_table(doc, headers, rows, col_widths=None):
    """Add a styled table with headers and rows."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'

    # Header row
    for j, header in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = header
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(10)
                run.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_shading(cell, '2B5797')

    # Data rows
    for i, row_data in enumerate(rows):
        for j, cell_text in enumerate(row_data):
            cell = table.rows[i + 1].cells[j]
            cell.text = str(cell_text)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)
            if i % 2 == 0:
                set_cell_shading(cell, 'F2F7FB')

    return table


def add_heading_styled(doc, text, level=1):
    """Add a heading with custom styling."""
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(43, 87, 151)
    return heading


def add_bullet_point(doc, text, bold_prefix=None):
    """Add a bullet point with optional bold prefix."""
    p = doc.add_paragraph(style='List Bullet')
    if bold_prefix:
        run_bold = p.add_run(bold_prefix)
        run_bold.bold = True
        run_bold.font.size = Pt(10)
        run_normal = p.add_run(text)
        run_normal.font.size = Pt(10)
    else:
        run = p.add_run(text)
        run.font.size = Pt(10)
    return p


def add_numbered_point(doc, text, bold_prefix=None):
    """Add a numbered list item."""
    p = doc.add_paragraph(style='List Number')
    if bold_prefix:
        run_bold = p.add_run(bold_prefix)
        run_bold.bold = True
        run_bold.font.size = Pt(10)
        run_normal = p.add_run(text)
        run_normal.font.size = Pt(10)
    else:
        run = p.add_run(text)
        run.font.size = Pt(10)
    return p


def add_paragraph_text(doc, text, bold=False, italic=False, size=10):
    """Add styled paragraph text."""
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    return p


def add_image_if_exists(doc, path, width_inches=5.5, caption=None):
    """Add an image if it exists, with optional caption."""
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width_inches))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            cap_p = doc.add_paragraph()
            cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = cap_p.add_run(caption)
            run.italic = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(100, 100, 100)
        return True
    return False


# ─── Load Data ───────────────────────────────────────────────────────────────

def load_cleaning_report():
    path = os.path.join(CLEANED_DIR, "cleaning_report.json")
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def load_training_history():
    path = os.path.join(OUTPUT_DIR, "training_history.json")
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def load_class_names():
    path = os.path.join(OUTPUT_DIR, "class_names.json")
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def load_classification_report():
    path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    if os.path.exists(path):
        with open(path, 'r') as f:
            return f.read()
    return ""


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN DOCUMENTATION GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

def generate_documentation():
    """Generate the complete DOCX documentation."""
    print("=" * 70)
    print("  GENERATING COMPLETE PROJECT DOCUMENTATION")
    print("=" * 70)

    doc = Document()

    # ── Page Setup ────────────────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    # Load data
    cleaning_report = load_cleaning_report()
    training_history = load_training_history()
    class_names = load_class_names()
    classification_report_text = load_classification_report()

    # ══════════════════════════════════════════════════════════════════════
    # TITLE PAGE
    # ══════════════════════════════════════════════════════════════════════
    doc.add_paragraph()  # spacing
    doc.add_paragraph()

    title = doc.add_heading('Products-10K Image Classification', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.font.size = Pt(28)
        run.font.color.rgb = RGBColor(43, 87, 151)

    subtitle = doc.add_heading('Complete Project Documentation', level=1)
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in subtitle.runs:
        run.font.size = Pt(18)
        run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('Deep Learning Based Product Image Classification System')
    run.font.size = Pt(13)
    run.italic = True
    run.font.color.rgb = RGBColor(80, 80, 80)

    doc.add_paragraph()

    info_items = [
        ("Technology: ", "Python, PyTorch, EfficientNet-B3, Streamlit"),
        ("Model: ", "EfficientNet-B3 (Transfer Learning from ImageNet)"),
        ("Dataset: ", "Products-10K (141,931 product images, 9,691 categories)"),
        ("Framework: ", "PyTorch with torchvision"),
        ("Deployment: ", "Streamlit Web Application"),
    ]
    for bold_text, normal_text in info_items:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p.add_run(bold_text)
        r1.bold = True
        r1.font.size = Pt(10)
        r2 = p.add_run(normal_text)
        r2.font.size = Pt(10)

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # TABLE OF CONTENTS (Manual)
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, 'Table of Contents', level=1)

    toc_items = [
        "1. Project Overview — What Is This Project?",
        "2. Problem Statement — What Problem Are We Solving?",
        "3. Challenges We Faced and How We Solved Them",
        "4. Dataset Details — Products-10K",
        "5. Data Cleaning Pipeline — Preparing Clean Data",
        "6. Model Architecture — EfficientNet-B3",
        "7. Training Techniques — How the Model Learns",
        "8. Training Results and Performance Metrics",
        "9. Evaluation and Visual Outputs",
        "10. Grad-CAM — How the Model 'Sees' Images",
        "11. Web Application — Streamlit Deployment",
        "12. Auto-Tuning — Automatic Hyperparameter Optimization",
        "13. Project File Structure",
        "14. How to Run This Project",
        "15. Technologies and Libraries Used",
        "16. Conclusion",
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_after = Pt(4)
        for run in p.runs:
            run.font.size = Pt(11)
            run.font.color.rgb = RGBColor(43, 87, 151)

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 1: PROJECT OVERVIEW
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '1. Project Overview — What Is This Project?', level=1)

    add_paragraph_text(doc,
        'This project is a complete, end-to-end image classification system that can '
        'automatically identify and categorize product images. Imagine you have thousands '
        'of product photos and you want a computer to automatically tell you which category '
        'each product belongs to — that is exactly what this project does.'
    )

    add_paragraph_text(doc,
        'In simple words, this project takes a picture of a product (like a shoe, a bag, '
        'a phone, food items, electronics, etc.) and the AI model predicts what type of '
        'product it is. The system is so smart that it can classify products into 30 different '
        'categories with approximately 78.5% accuracy on the first guess, and 92% accuracy '
        'when considering the top 5 guesses.'
    )

    add_heading_styled(doc, 'What Does This System Do?', level=2)
    add_bullet_point(doc, ' Takes a product image as input (any photo of a product)', bold_prefix='Step 1:')
    add_bullet_point(doc, ' Cleans and prepares the image (removes blur, darkness, duplicates)', bold_prefix='Step 2:')
    add_bullet_point(doc, ' Passes the image through a trained AI model (EfficientNet-B3)', bold_prefix='Step 3:')
    add_bullet_point(doc, ' Returns the product category with a confidence score', bold_prefix='Step 4:')
    add_bullet_point(doc, ' Shows a visual explanation (Grad-CAM heatmap) of how the AI made its decision', bold_prefix='Step 5:')

    add_heading_styled(doc, 'Who Can Use This?', level=2)
    add_bullet_point(doc, 'E-commerce companies that need to auto-categorize product listings')
    add_bullet_point(doc, 'Online marketplaces for product sorting and search improvement')
    add_bullet_point(doc, 'Inventory management systems for automatic product identification')
    add_bullet_point(doc, 'Students and researchers learning about image classification and deep learning')
    add_bullet_point(doc, 'Anyone who needs to sort large collections of product images quickly')

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 2: PROBLEM STATEMENT
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '2. Problem Statement — What Problem Are We Solving?', level=1)

    add_heading_styled(doc, 'The Real-World Problem', level=2)
    add_paragraph_text(doc,
        'In today\'s world, e-commerce websites like Amazon, Daraz, AliExpress, and Flipkart '
        'have millions of products listed. Each product needs to be properly categorized so '
        'that customers can find what they are looking for. Currently, this categorization is '
        'often done manually — someone has to look at each product image and assign it to the '
        'correct category. This is:'
    )
    add_bullet_point(doc, ' — it takes a huge amount of time to manually categorize millions of images', bold_prefix='Extremely Slow')
    add_bullet_point(doc, ' — humans make mistakes, especially when tired or working with similar-looking products', bold_prefix='Error-Prone')
    add_bullet_point(doc, ' — hiring people to manually categorize images costs a lot of money', bold_prefix='Expensive')
    add_bullet_point(doc, ' — as the number of products grows, it becomes impossible to keep up manually', bold_prefix='Not Scalable')

    add_heading_styled(doc, 'Our Solution', level=2)
    add_paragraph_text(doc,
        'This project uses Artificial Intelligence (AI) and Deep Learning to automate this entire '
        'process. The AI model is trained on thousands of product images so it "learns" what different '
        'products look like. Once trained, the model can classify a new product image in less than a second, '
        'with high accuracy.'
    )

    add_heading_styled(doc, 'Why Is This Important?', level=2)
    add_bullet_point(doc, ' — classification in under 1 second vs hours of manual work', bold_prefix='Speed:')
    add_bullet_point(doc, ' — the AI gives consistent results every time, no human fatigue', bold_prefix='Consistency:')
    add_bullet_point(doc, ' — once the model is trained, classifying new images costs nearly nothing', bold_prefix='Cost Saving:')
    add_bullet_point(doc, ' — can handle millions of images without slowing down', bold_prefix='Scalability:')

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 3: CHALLENGES AND SOLUTIONS
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '3. Challenges We Faced and How We Solved Them', level=1)

    add_paragraph_text(doc,
        'Building this system was not easy. We faced several major challenges. '
        'Here is each problem and exactly how we overcame it:'
    )

    # Challenge 1
    add_heading_styled(doc, 'Challenge 1: Too Many Categories, Too Few Images Per Category', level=2)
    add_paragraph_text(doc,
        'The Products-10K dataset has 9,691 different product categories, but most categories '
        'only have 2 to 15 images each. This is called a "few-shot learning" problem — the AI '
        'does not have enough examples to learn from.'
    )
    add_paragraph_text(doc, 'Our Solution:', bold=True)
    add_bullet_point(doc, ' We selected only the top 30 most populated categories (categories with the most images) to give the model enough data to learn properly')
    add_bullet_point(doc, ' We used Transfer Learning — instead of training from scratch, we started with a model (EfficientNet-B3) that was already trained on 14 million images from ImageNet')
    add_bullet_point(doc, ' We applied strong data augmentation (random flipping, cropping, color changes) to artificially increase the number of training images')
    add_bullet_point(doc, ' We used MixUp augmentation which blends two images together, creating new training examples')

    # Challenge 2
    add_heading_styled(doc, 'Challenge 2: Dirty and Low-Quality Images', level=2)
    add_paragraph_text(doc,
        'Real-world product images often have problems — some are blurry, some are too dark, '
        'and some are duplicates. Training a model on such dirty data gives poor results.'
    )
    add_paragraph_text(doc, 'Our Solution:', bold=True)
    add_bullet_point(doc, ' Built a complete Data Cleaning Pipeline that automatically detects and removes corrupted images')
    add_bullet_point(doc, ' Used Laplacian Variance to detect and remove blurry images (threshold: 50.0)')
    add_bullet_point(doc, ' Used Mean Brightness analysis to detect and remove too-dark images (threshold: 25.0)')
    add_bullet_point(doc, ' Used Perceptual Hashing (ImageHash) to find and remove duplicate images (distance threshold: 5)')
    add_bullet_point(doc, ' Resized all images to a consistent 288×288 pixels and converted to RGB format')

    # Challenge 3
    add_heading_styled(doc, 'Challenge 3: Class Imbalance — Some Categories Have More Images Than Others', level=2)
    add_paragraph_text(doc,
        'Even after selecting the top 30 categories, some categories had more images than others. '
        'This makes the model biased towards categories with more images.'
    )
    add_paragraph_text(doc, 'Our Solution:', bold=True)
    add_bullet_point(doc, ' Used Weighted Random Sampler during training — categories with fewer images are sampled more frequently')
    add_bullet_point(doc, ' Used Weighted CrossEntropy Loss — the model pays more attention to underrepresented categories')
    add_bullet_point(doc, ' Applied Label Smoothing (0.10) to prevent the model from being overconfident')

    # Challenge 4
    add_heading_styled(doc, 'Challenge 4: Overfitting — Model Memorizes Training Data Instead of Learning', level=2)
    add_paragraph_text(doc,
        'With limited data, the model tends to memorize the training images instead of learning '
        'general patterns. This means it performs well on training data but fails on new images.'
    )
    add_paragraph_text(doc, 'Our Solution:', bold=True)
    add_bullet_point(doc, ' Applied Dropout (40% in first layer, 30% in second layer) — randomly turns off neurons during training')
    add_bullet_point(doc, ' Used MixUp Augmentation (alpha=0.2) — blends pairs of images to create new training examples')
    add_bullet_point(doc, ' Used TrivialAugmentWide — applies random augmentations to every image')
    add_bullet_point(doc, ' Used Random Erasing — randomly blocks out small parts of the image during training')
    add_bullet_point(doc, ' Applied Weight Decay (L2 regularization = 0.01) — prevents any single weight from becoming too large')
    add_bullet_point(doc, ' Used Early Stopping (patience = 6) — stops training when the model stops improving')

    # Challenge 5
    add_heading_styled(doc, 'Challenge 5: Finding the Right Learning Speed', level=2)
    add_paragraph_text(doc,
        'If the model learns too fast, it misses important details. If it learns too slowly, '
        'training takes forever. Finding the right learning rate is crucial.'
    )
    add_paragraph_text(doc, 'Our Solution:', bold=True)
    add_bullet_point(doc, ' Used Discriminative Learning Rates — the pre-trained backbone learns at a very low rate (1.5e-5) while the new classifier head learns faster (3e-4)')
    add_bullet_point(doc, ' Used ReduceLROnPlateau scheduler — automatically reduces the learning rate by half when the model stops improving')
    add_bullet_point(doc, ' Used Gradient Accumulation (2 steps) — simulates a larger batch size (effective batch = 32) for more stable training')
    add_bullet_point(doc, ' Applied Gradient Clipping (max norm = 1.0) — prevents exploding gradients')

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 4: DATASET DETAILS
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '4. Dataset Details — Products-10K', level=1)

    add_heading_styled(doc, 'What Is the Products-10K Dataset?', level=2)
    add_paragraph_text(doc,
        'Products-10K is a large-scale product image dataset that contains real-world product '
        'photographs. These images come from e-commerce websites and represent thousands of '
        'different product categories. The dataset was originally designed for product recognition '
        'and fine-grained image classification challenges.'
    )

    add_heading_styled(doc, 'Dataset Statistics', level=2)
    add_styled_table(doc,
        ['Property', 'Value'],
        [
            ['Total Images in CSV', '141,931'],
            ['Total Images on Disk', '141,931'],
            ['Total Unique Categories', '9,691'],
            ['Minimum Images per Category', '2'],
            ['Maximum Images per Category', '81'],
            ['Average Images per Category', '14.65'],
            ['Median Images per Category', '12'],
            ['Dataset File Size', '~18.3 GB (compressed ZIP)'],
            ['Image Format', 'JPEG'],
            ['Data Split Files', 'train.csv, test.csv'],
        ]
    )

    add_heading_styled(doc, 'How We Used the Dataset', level=2)
    add_paragraph_text(doc,
        'Since training on all 9,691 categories with only 2-15 images each would give poor results, '
        'we selected the top 30 most populated categories. After data cleaning, we were left with '
        '1,236 high-quality images across 30 categories.'
    )

    add_heading_styled(doc, 'Categories Used (Top 30)', level=2)
    add_paragraph_text(doc,
        'The following 30 product category IDs were selected for training. These categories had the '
        'highest number of images in the dataset:'
    )

    # Class names table
    class_data = load_class_names()
    if class_data:
        class_rows = []
        for idx, cls_id in class_data.items():
            class_rows.append([str(int(idx) + 1), f'Class {cls_id}', f'Product Category #{cls_id}'])
        add_styled_table(doc, ['S.No', 'Category ID', 'Description'], class_rows)

    add_heading_styled(doc, 'Data Split Ratios', level=2)
    add_styled_table(doc,
        ['Split', 'Percentage', 'Purpose'],
        [
            ['Training Set', '75%', 'Used to train the model — the model learns from these images'],
            ['Validation Set', '10%', 'Used to check model performance during training — helps prevent overfitting'],
            ['Test Set', '15%', 'Used for final evaluation — the model has never seen these images before'],
        ]
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 5: DATA CLEANING PIPELINE
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '5. Data Cleaning Pipeline — Preparing Clean Data', level=1)

    add_paragraph_text(doc,
        'Before training the AI model, we need to make sure our data is clean and high quality. '
        'Dirty data = bad results. Our data cleaning pipeline runs 7 automatic steps to prepare '
        'the images for training.'
    )

    # Step-by-step cleaning
    steps = [
        ('Step 1: Class Balance Analysis & Top-N Selection',
         'First, we analyze how many images each category has. Then we select the top 30 categories '
         'with the most images. This ensures the model has enough examples to learn from.',
         f'Result: Reduced from 141,931 images (9,691 categories) to 1,650 images (30 categories)'),

        ('Step 2: Corrupted Image Detection',
         'We check every image to see if it can be properly opened and loaded. Corrupted or broken '
         'image files are automatically detected and removed using PIL (Python Imaging Library) verification.',
         f'Result: {cleaning_report.get("step1_corrupted", {}).get("corrupted_removed", 0)} corrupted images removed'),

        ('Step 3: Duplicate Image Removal',
         'Using a technique called Perceptual Hashing (ImageHash), we compare every image with every '
         'other image. If two images look nearly identical (hamming distance ≤ 5), the duplicate is removed. '
         'This prevents the model from seeing the same image multiple times.',
         f'Result: {cleaning_report.get("step2_duplicates", {}).get("duplicates_removed", 0)} duplicate images removed'),

        ('Step 4: Blurry Image Removal',
         'We use the Laplacian Variance method (OpenCV) to measure how sharp each image is. Images with '
         'very low sharpness (variance < 50.0) are considered blurry and removed. Blurry images confuse '
         'the model because important details are not visible.',
         f'Result: {cleaning_report.get("step3_blurry", {}).get("blurry_removed", 0)} blurry images removed'),

        ('Step 5: Dark Image Removal',
         'We calculate the average brightness of each image. Images that are extremely dark '
         '(mean brightness < 25.0 out of 255) are removed because the model cannot learn from images '
         'where the product is not visible.',
         f'Result: {cleaning_report.get("step4_dark", {}).get("dark_removed", 0)} dark images removed'),

        ('Step 6: Image Resizing',
         'All remaining images are resized to exactly 288×288 pixels. This ensures every image is the '
         'same size, which is required by the neural network. We use LANCZOS resampling for the highest '
         'quality resizing.',
         f'Result: {cleaning_report.get("step5_6_resize_rgb", {}).get("resized_count", 0)} images resized successfully'),

        ('Step 7: RGB Conversion',
         'Some images might be in grayscale (black & white) or have an alpha channel (transparency). '
         'We convert all images to standard RGB (Red, Green, Blue) format with 3 color channels.',
         f'Result: {cleaning_report.get("step5_6_resize_rgb", {}).get("rgb_converted", 0)} images converted to RGB'),
    ]

    for step_title, description, result in steps:
        add_heading_styled(doc, step_title, level=2)
        add_paragraph_text(doc, description)
        p = doc.add_paragraph()
        run = p.add_run(result)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0, 128, 0)

    add_heading_styled(doc, 'Cleaning Pipeline Summary', level=2)
    add_styled_table(doc,
        ['Stage', 'Images Count', 'Images Removed'],
        [
            ['Original Dataset', '141,931', '—'],
            ['After Top-30 Filter', '1,650', '140,281'],
            ['After Corrupted Removal', '1,650', '0'],
            ['After Duplicate Removal', '1,443', '207'],
            ['After Blurry Removal', '1,241', '202'],
            ['After Dark Removal', '1,236', '5'],
            ['Final Clean Dataset', '1,236', '—'],
        ]
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 6: MODEL ARCHITECTURE
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '6. Model Architecture — EfficientNet-B3', level=1)

    add_heading_styled(doc, 'What Is EfficientNet?', level=2)
    add_paragraph_text(doc,
        'EfficientNet is a family of neural network models developed by Google Brain. It is one of the '
        'most efficient and accurate image classification models available today. The key idea behind '
        'EfficientNet is "compound scaling" — it balances the network depth, width, and image resolution '
        'to achieve the best accuracy with the least computational cost.'
    )

    add_paragraph_text(doc,
        'Think of it like this: EfficientNet is a very smart student who can learn to recognize objects '
        'in images. The "B3" variant is a medium-sized version that gives excellent accuracy without '
        'requiring too much computing power.'
    )

    add_heading_styled(doc, 'Why EfficientNet-B3?', level=2)
    add_bullet_point(doc, ' — achieves high accuracy without needing massive computing resources', bold_prefix='Efficient:')
    add_bullet_point(doc, ' — pre-trained on ImageNet (14 million images, 1000 categories)', bold_prefix='Pre-trained:')
    add_bullet_point(doc, ' — B3 provides a good balance between speed and accuracy', bold_prefix='Balanced:')
    add_bullet_point(doc, ' — works well with 288×288 input images', bold_prefix='Optimized:')
    add_bullet_point(doc, ' — proven to work well even with small datasets (few-shot learning)', bold_prefix='Few-shot Capable:')

    add_heading_styled(doc, 'What Is Transfer Learning?', level=2)
    add_paragraph_text(doc,
        'Transfer Learning is like hiring an experienced photographer who already knows how to identify '
        'objects, and then teaching them specifically about your products. Instead of starting from zero, '
        'we take EfficientNet-B3 that was already trained on 14 million images from ImageNet and "fine-tune" '
        'it for our specific product classification task.'
    )

    add_paragraph_text(doc,
        'This approach works much better than training from scratch because:'
    )
    add_bullet_point(doc, 'The model already understands edges, textures, shapes, and colors from its ImageNet training')
    add_bullet_point(doc, 'We only need to teach it the specific differences between our product categories')
    add_bullet_point(doc, 'It works even with limited data (few images per category)')

    add_heading_styled(doc, 'Model Architecture Details', level=2)
    add_paragraph_text(doc,
        'Our model has two main parts:'
    )

    add_paragraph_text(doc, '1. Backbone (Feature Extractor) — EfficientNet-B3:', bold=True)
    add_paragraph_text(doc,
        'This is the pre-trained part of the model. It takes the input image (288×288×3) and extracts '
        'meaningful features — patterns like edges, textures, shapes, and high-level object parts. '
        'The backbone produces a 1536-dimensional feature vector (a list of 1536 numbers that describe '
        'what the model sees in the image).'
    )

    add_paragraph_text(doc, '2. Classifier Head (Decision Maker):', bold=True)
    add_paragraph_text(doc,
        'This is our custom-built part. It takes the 1536-dimensional feature vector and makes the '
        'final classification decision. It has a "deep head" design with multiple layers:'
    )

    add_styled_table(doc,
        ['Layer', 'Type', 'Description'],
        [
            ['Layer 1', 'BatchNorm1d(1536)', 'Normalizes the input features for stable training'],
            ['Layer 2', 'Dropout(0.4)', 'Randomly turns off 40% of neurons to prevent overfitting'],
            ['Layer 3', 'Linear(1536 → 512)', 'Reduces 1536 features to 512 features'],
            ['Layer 4', 'ReLU', 'Activation function — adds non-linearity'],
            ['Layer 5', 'BatchNorm1d(512)', 'Normalizes the 512 features'],
            ['Layer 6', 'Dropout(0.3)', 'Randomly turns off 30% of neurons'],
            ['Layer 7', 'Linear(512 → 30)', 'Final layer — outputs scores for each of the 30 categories'],
        ]
    )

    add_heading_styled(doc, 'Model Parameters', level=2)
    add_styled_table(doc,
        ['Parameter', 'Value'],
        [
            ['Total Parameters', '~12 million'],
            ['Trainable Parameters', '~12 million (fine-tuning mode)'],
            ['Input Size', '288 × 288 × 3 (RGB)'],
            ['Output Size', '30 (one score per category)'],
            ['Weight Initialization', 'Kaiming Normal (optimized for ReLU)'],
        ]
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 7: TRAINING TECHNIQUES
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '7. Training Techniques — How the Model Learns', level=1)

    add_paragraph_text(doc,
        'Training a deep learning model is like teaching a student. The model sees images, makes guesses, '
        'checks if the guesses are correct, and adjusts itself to do better next time. Here are all the '
        'techniques we used to make the training as effective as possible:'
    )

    # Technique details
    techniques = [
        ('7.1 Loss Function: Weighted CrossEntropy with Label Smoothing',
         'The loss function tells the model how wrong its predictions are. We use CrossEntropy Loss '
         'which is the standard for classification tasks. We added two improvements:\n\n'
         '• Class Weights: Categories with fewer images get higher weight, so the model pays more '
         'attention to them.\n'
         '• Label Smoothing (0.10): Instead of telling the model "this is 100% Category A", we say '
         '"this is 90% Category A and 10% spread across other categories." This prevents the model '
         'from becoming overconfident.'),

        ('7.2 Optimizer: AdamW with Discriminative Learning Rates',
         'The optimizer controls how the model adjusts its weights. We use AdamW optimizer which '
         'combines Adam\'s adaptive learning with proper weight decay.\n\n'
         'Discriminative Learning Rates means different parts of the model learn at different speeds:\n'
         '• Backbone (pre-trained part): Very slow learning rate = 1.5e-5 (preserves learned features)\n'
         '• Classifier Head (new part): Faster learning rate = 3e-4 (needs to learn quickly)\n\n'
         'This is like telling an experienced chef (backbone) to make small adjustments to existing '
         'recipes, while a new chef (classifier) learns new recipes from scratch.'),

        ('7.3 MixUp Data Augmentation',
         'MixUp is a clever technique that creates new training images by blending two existing images '
         'together. For example, it might create an image that is 70% shoe and 30% bag. The model must '
         'learn to handle these mixed images, which makes it much more robust and prevents overfitting.\n\n'
         'Parameter: alpha = 0.2 (controls how much mixing happens)'),

        ('7.4 TrivialAugmentWide (Data Augmentation)',
         'This is a state-of-the-art data augmentation technique that randomly applies one transformation '
         'to each training image. Transformations include:\n'
         '• Random resized cropping (scale 0.8 to 1.0)\n'
         '• Random horizontal flipping (50% chance)\n'
         '• Random color jittering, rotation, shearing\n'
         '• Random Erasing (10% chance) — blocks out small parts of the image\n\n'
         'This is like showing the model the same product from different angles, in different lighting, '
         'and with parts obscured — making it robust to real-world conditions.'),

        ('7.5 Gradient Accumulation',
         'Training with larger batches (more images at once) gives more stable results, but requires '
         'more memory. Gradient Accumulation simulates a larger batch by processing images in smaller '
         'groups and accumulating the gradients before updating the model.\n\n'
         '• Actual batch size: 16 images\n'
         '• Accumulation steps: 2\n'
         '• Effective batch size: 16 × 2 = 32 images'),

        ('7.6 Learning Rate Scheduling (ReduceLROnPlateau)',
         'The learning rate controls how big the adjustments are. Too big = model overshoots, too small '
         '= training takes forever. ReduceLROnPlateau automatically reduces the learning rate by half '
         'when the model stops improving (validation loss plateaus).\n\n'
         '• Reduction factor: 0.5 (halves the learning rate)\n'
         '• Patience: 3 epochs (waits 3 epochs before reducing)\n'
         '• Minimum LR: 1e-7'),

        ('7.7 Early Stopping',
         'Early Stopping monitors the validation loss and stops training when the model stops improving. '
         'This prevents wasting time on training that does not help and prevents overfitting.\n\n'
         '• Patience: 6 epochs (waits 6 epochs without improvement before stopping)\n'
         '• Minimum delta: 1e-4 (minimum improvement required)'),

        ('7.8 Gradient Clipping',
         'Sometimes during training, the gradients (adjustments) can become extremely large, causing '
         'the model to become unstable. Gradient Clipping limits the maximum size of gradients to 1.0, '
         'keeping training stable.'),
    ]

    for title, description in techniques:
        add_heading_styled(doc, title, level=2)
        add_paragraph_text(doc, description)

    add_heading_styled(doc, '7.9 Complete Training Hyperparameters', level=2)
    add_styled_table(doc,
        ['Hyperparameter', 'Value', 'What It Does'],
        [
            ['Model', 'EfficientNet-B3', 'The neural network architecture used'],
            ['Input Image Size', '288 × 288', 'All images resized to this size'],
            ['Batch Size', '16', 'Number of images processed at once'],
            ['Effective Batch Size', '32', 'With gradient accumulation (16 × 2)'],
            ['Number of Epochs', '35-44', 'Training stopped at epoch 44 (early stopping)'],
            ['Learning Rate (Head)', '3e-4', 'Learning speed for classifier head'],
            ['Learning Rate (Backbone)', '1.5e-5', 'Learning speed for pre-trained backbone'],
            ['Weight Decay', '0.01', 'L2 regularization strength'],
            ['Dropout Rate', '0.4 / 0.3', 'Percentage of neurons turned off during training'],
            ['Label Smoothing', '0.10', 'Smoothing factor for labels'],
            ['MixUp Alpha', '0.2', 'Mixing intensity for MixUp augmentation'],
            ['Early Stopping Patience', '6', 'Epochs to wait before stopping'],
            ['LR Scheduler Factor', '0.5', 'Reduction factor when plateauing'],
            ['Gradient Clip Max Norm', '1.0', 'Maximum gradient size allowed'],
        ]
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 8: TRAINING RESULTS
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '8. Training Results and Performance Metrics', level=1)

    add_heading_styled(doc, 'Overall Performance', level=2)
    add_paragraph_text(doc,
        'After completing the training process (44 epochs with early stopping), here are the '
        'final results of our model on the test set (images the model has never seen before):'
    )

    add_styled_table(doc,
        ['Metric', 'Score', 'What It Means'],
        [
            ['Top-1 Accuracy', '78.49%', 'The model\'s first guess is correct 78.49% of the time'],
            ['Top-5 Accuracy', '91.94%', 'The correct answer is in the model\'s top 5 guesses 91.94% of the time'],
            ['Precision', '82.00%', 'When the model predicts a category, it is correct 82% of the time'],
            ['Recall', '78.49%', 'The model finds 78.49% of all images in each category'],
            ['F1-Score', '77.72%', 'The balanced score between precision and recall'],
        ]
    )

    add_heading_styled(doc, 'What Do These Numbers Mean in Simple Words?', level=2)
    add_paragraph_text(doc,
        'Imagine you show the model 100 product images:'
    )
    add_bullet_point(doc, ' It correctly identifies the exact product category for about 78-79 images on the first try', bold_prefix='Top-1:')
    add_bullet_point(doc, ' For about 92 images, the correct answer is somewhere in its top 5 guesses', bold_prefix='Top-5:')
    add_bullet_point(doc, ' When it says "this is a shoe," it is right about 82% of the time', bold_prefix='Precision:')
    add_bullet_point(doc, ' Out of all shoes in the test set, it correctly identifies about 78% of them', bold_prefix='Recall:')

    add_heading_styled(doc, 'Training Progress Over Epochs', level=2)
    add_paragraph_text(doc,
        'The model trained for 44 epochs (44 passes through the entire training dataset). '
        'Here are some key milestones:'
    )

    if training_history:
        val_accs = training_history.get('val_acc', [])
        train_accs = training_history.get('train_acc', [])
        if val_accs:
            best_val = max(val_accs)
            best_epoch = val_accs.index(best_val) + 1
            add_styled_table(doc,
                ['Milestone', 'Epoch', 'Value'],
                [
                    ['First epoch accuracy', '1', f'{val_accs[0]*100:.1f}%'],
                    ['50% accuracy reached', str(next((i+1 for i, v in enumerate(val_accs) if v >= 0.5), 'N/A')), '50%+'],
                    ['75% accuracy reached', str(next((i+1 for i, v in enumerate(val_accs) if v >= 0.75), 'N/A')), '75%+'],
                    ['Best validation accuracy', str(best_epoch), f'{best_val*100:.2f}%'],
                    ['Final training accuracy', str(len(train_accs)), f'{train_accs[-1]*100:.2f}%'],
                    ['Total epochs trained', str(len(val_accs)), 'Early stopping triggered'],
                ]
            )

    # Training curves image
    add_heading_styled(doc, 'Training Curves (Loss and Accuracy)', level=2)
    add_paragraph_text(doc,
        'The charts below show how the model improved during training. The left chart shows the '
        'training and validation loss (lower is better). The right chart shows the training and '
        'validation accuracy (higher is better).'
    )
    add_image_if_exists(doc, os.path.join(OUTPUT_DIR, "training_curves.png"), 5.5,
                        "Figure: Training & Validation Loss and Accuracy over Epochs")

    doc.add_page_break()

    # Per-class results
    add_heading_styled(doc, 'Per-Category Performance (Detailed Results)', level=2)
    add_paragraph_text(doc,
        'The table below shows how well the model performs for each individual product category. '
        'Some categories are easier to classify than others.'
    )

    # Parse classification report for per-class results
    per_class_rows = []
    report_lines = classification_report_text.split('\n')
    for line in report_lines:
        line = line.strip()
        parts = line.split()
        if len(parts) == 5:
            try:
                cls_id = parts[0]
                prec = float(parts[1])
                rec = float(parts[2])
                f1_val = float(parts[3])
                sup = int(parts[4])
                perf = "Excellent" if f1_val >= 0.90 else ("Good" if f1_val >= 0.75 else ("Fair" if f1_val >= 0.50 else "Needs Improvement"))
                per_class_rows.append([f'Class {cls_id}', f'{prec*100:.0f}%', f'{rec*100:.0f}%', f'{f1_val*100:.0f}%', str(sup), perf])
            except (ValueError, IndexError):
                pass

    if per_class_rows:
        add_styled_table(doc,
            ['Category', 'Precision', 'Recall', 'F1-Score', 'Test Samples', 'Performance'],
            per_class_rows
        )

    add_heading_styled(doc, 'Best and Worst Performing Categories', level=2)
    add_paragraph_text(doc, 'Best Performing Categories (F1-Score = 100%):', bold=True)
    add_bullet_point(doc, 'Class 1031 — Perfect classification (Precision: 100%, Recall: 100%)')
    add_bullet_point(doc, 'Class 3846 — Perfect classification (Precision: 100%, Recall: 100%)')
    add_bullet_point(doc, 'Class 4879 — Perfect classification (Precision: 100%, Recall: 100%)')
    add_bullet_point(doc, 'Class 7739 — Perfect classification (Precision: 100%, Recall: 100%)')
    add_bullet_point(doc, 'Class 8627 — Perfect classification (Precision: 100%, Recall: 100%)')

    add_paragraph_text(doc, 'Categories That Need Improvement:', bold=True)
    add_bullet_point(doc, 'Class 7408 — F1-Score: 27% (the model struggles to distinguish this from similar categories)')
    add_bullet_point(doc, 'Class 8631 — F1-Score: 44% (visual similarity with other categories causes confusion)')
    add_bullet_point(doc, 'Class 7378 — F1-Score: 46% (borderline category with mixed results)')

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 9: EVALUATION AND VISUAL OUTPUTS
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '9. Evaluation and Visual Outputs', level=1)

    add_heading_styled(doc, 'Confusion Matrix', level=2)
    add_paragraph_text(doc,
        'The confusion matrix is a visual grid that shows how the model classifies each category. '
        'Each row represents the actual category, and each column represents what the model predicted. '
        'The diagonal (from top-left to bottom-right) shows correct predictions — the darker the '
        'diagonal cells, the better the model is performing.'
    )
    add_image_if_exists(doc, os.path.join(OUTPUT_DIR, "confusion_matrix.png"), 5.5,
                        "Figure: Confusion Matrix — Showing how each category is classified")

    add_heading_styled(doc, 'Misclassified Samples', level=2)
    add_paragraph_text(doc,
        'The images below show the most interesting mistakes the model made. These are cases where '
        'the model was most confident in its wrong prediction. Each image shows the actual category '
        '(in red) and the predicted category (in red). This helps us understand where the model '
        'struggles and why.'
    )
    add_image_if_exists(doc, os.path.join(OUTPUT_DIR, "misclassified_samples.png"), 5.5,
                        "Figure: Top Misclassified Samples — Highest confidence errors")

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 10: GRAD-CAM
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '10. Grad-CAM — How the Model "Sees" Images', level=1)

    add_heading_styled(doc, 'What Is Grad-CAM?', level=2)
    add_paragraph_text(doc,
        'Grad-CAM (Gradient-weighted Class Activation Mapping) is a technique that creates a '
        'heatmap showing which parts of the image the model is looking at to make its prediction. '
        'It answers the question: "Why did the AI predict this category?"'
    )

    add_paragraph_text(doc,
        'Think of it like this: if you asked a friend to identify a product in a photo, they would '
        'naturally look at certain parts of the image (the shape, the logo, the color). Grad-CAM '
        'shows us exactly which parts of the image the AI model is "looking at" — and the results '
        'are shown as a colored heatmap overlay:'
    )
    add_bullet_point(doc, ' = high attention (the model focuses on this area)', bold_prefix='Red/Yellow:')
    add_bullet_point(doc, ' = low attention (the model ignores this area)', bold_prefix='Blue/Green:')

    add_heading_styled(doc, 'How Does Grad-CAM Work? (Simple Explanation)', level=2)
    add_numbered_point(doc, 'The model processes the image through all its layers')
    add_numbered_point(doc, 'At the last convolutional layer, the model has a set of "feature maps" — each highlighting different patterns in the image')
    add_numbered_point(doc, 'Grad-CAM calculates which feature maps are most important for the predicted category')
    add_numbered_point(doc, 'It combines these important feature maps into a single heatmap')
    add_numbered_point(doc, 'The heatmap is overlaid on the original image to show where the model focused')

    add_heading_styled(doc, 'Grad-CAM Sample Visualizations', level=2)
    add_image_if_exists(doc, os.path.join(OUTPUT_DIR, "gradcam_samples.png"), 5.5,
                        "Figure: Grad-CAM visualizations — Original image, heatmap overlay, and confidence scores")

    add_paragraph_text(doc,
        'In the visualizations above, you can see three columns for each sample:\n'
        '• Left: The original product image\n'
        '• Middle: The Grad-CAM heatmap overlay showing which parts the model focused on\n'
        '• Right: The top-5 predictions with confidence scores (bar chart)'
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 11: WEB APPLICATION
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '11. Web Application — Streamlit Deployment', level=1)

    add_paragraph_text(doc,
        'The project includes a beautiful, interactive web application built with Streamlit. '
        'This allows anyone to use the trained model without any programming knowledge — just '
        'upload an image and get instant predictions!'
    )

    add_heading_styled(doc, 'Web App Features', level=2)
    add_bullet_point(doc, ' — upload any product image by dragging and dropping or using the file picker', bold_prefix='Image Upload:')
    add_bullet_point(doc, ' — get instant prediction with confidence score in under 1 second', bold_prefix='Real-Time Prediction:')
    add_bullet_point(doc, ' — see the top 5 most likely categories with visual bars', bold_prefix='Top-5 Predictions:')
    add_bullet_point(doc, ' — view the Grad-CAM heatmap to understand why the model made its prediction', bold_prefix='Grad-CAM Visualization:')
    add_bullet_point(doc, ' — view training curves, confusion matrix, and all metrics', bold_prefix='Evaluation Dashboard:')
    add_bullet_point(doc, ' — beautiful, clean design with responsive layout', bold_prefix='Premium UI Design:')

    add_heading_styled(doc, 'Security Features', level=2)
    add_bullet_point(doc, ' — maximum upload size limited to 10 MB', bold_prefix='Upload Size Limit:')
    add_bullet_point(doc, ' — only JPG, JPEG, PNG, WebP, and BMP allowed', bold_prefix='File Type Validation:')
    add_bullet_point(doc, ' — files are verified as actual images (not malicious files)', bold_prefix='Image Verification:')
    add_bullet_point(doc, ' — all user input is HTML-escaped to prevent XSS attacks', bold_prefix='HTML Sanitization:')
    add_bullet_point(doc, ' — 25 million pixel limit to prevent decompression bombs', bold_prefix='Decompression Bomb Protection:')

    add_heading_styled(doc, 'How to Run the Web App', level=2)
    add_paragraph_text(doc,
        'To start the web application, open your terminal/command prompt and run:\n\n'
        '    streamlit run app.py\n\n'
        'The application will open automatically in your web browser at http://localhost:8501'
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 12: AUTO-TUNING
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '12. Auto-Tuning — Automatic Hyperparameter Optimization', level=1)

    add_paragraph_text(doc,
        'The project includes an automatic hyperparameter tuning system (auto_tune.py) that '
        'tries different combinations of settings to find the best model configuration. It works '
        'like this:'
    )

    add_numbered_point(doc, 'It runs the data cleaning pipeline first')
    add_numbered_point(doc, 'Then it tries multiple hyperparameter combinations (called "trials")')
    add_numbered_point(doc, 'Each trial trains a complete model with different settings')
    add_numbered_point(doc, 'It evaluates each model and keeps track of the best one')
    add_numbered_point(doc, 'If any model reaches 92% accuracy, it stops immediately')
    add_numbered_point(doc, 'Otherwise, it continues through all trials and reports the best result')

    add_heading_styled(doc, 'Trial Configurations', level=2)
    add_styled_table(doc,
        ['Trial', 'Learning Rate', 'Backbone LR Factor', 'Dropout', 'Label Smoothing', 'Epochs'],
        [
            ['1', '3e-4', '0.05', '0.40', '0.10', '35'],
            ['2', '5e-4', '0.08', '0.35', '0.10', '35'],
            ['3', '2e-4', '0.03', '0.30', '0.12', '40'],
            ['4', '1e-4', '0.02', '0.25', '0.08', '40'],
        ]
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 13: FILE STRUCTURE
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '13. Project File Structure', level=1)

    add_paragraph_text(doc,
        'Here is every file in the project and what it does:'
    )

    add_styled_table(doc,
        ['File Name', 'Purpose', 'Description'],
        [
            ['config.py', 'Configuration', 'All settings, paths, and hyperparameters in one place'],
            ['data_cleaning.py', 'Data Cleaning', 'Removes corrupted, blurry, dark, and duplicate images'],
            ['dataset.py', 'Data Loading', 'Loads images, applies augmentations, creates train/val/test splits'],
            ['model.py', 'Model Definition', 'Defines the EfficientNet-B3 model with custom classifier head'],
            ['train.py', 'Training', 'Complete training pipeline with MixUp, early stopping, and scheduling'],
            ['evaluate.py', 'Evaluation', 'Tests model on unseen data, generates reports and visualizations'],
            ['gradcam.py', 'Explainability', 'Generates Grad-CAM heatmaps to explain model predictions'],
            ['app.py', 'Web App', 'Streamlit web application for interactive prediction'],
            ['run_all.py', 'Full Pipeline', 'Runs the entire pipeline end-to-end (clean → train → evaluate → GradCAM)'],
            ['fast_run.py', 'Fast Pipeline', 'Skips data cleaning and runs training + evaluation + GradCAM'],
            ['auto_tune.py', 'Auto-Tuning', 'Automatic hyperparameter optimization loop'],
            ['analyze_dataset.py', 'Dataset Analysis', 'Quick script to analyze dataset distribution'],
            ['requirements.txt', 'Dependencies', 'List of all Python packages needed'],
        ]
    )

    add_heading_styled(doc, 'Output Files', level=2)
    add_styled_table(doc,
        ['File Name', 'Type', 'Description'],
        [
            ['best_model.pth', 'Model (~139 MB)', 'The trained model weights (best checkpoint)'],
            ['class_names.json', 'JSON', 'Mapping of class indices to category IDs'],
            ['training_history.json', 'JSON', 'Complete log of loss and accuracy for every epoch'],
            ['training_curves.png', 'Image', 'Graph showing training and validation progress'],
            ['confusion_matrix.png', 'Image', 'Grid showing classification accuracy per category'],
            ['misclassified_samples.png', 'Image', 'Examples of images the model got wrong'],
            ['classification_report.txt', 'Text', 'Detailed precision, recall, F1-score per category'],
            ['gradcam_samples.png', 'Image', 'Grad-CAM heatmap visualizations'],
        ]
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 14: HOW TO RUN
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '14. How to Run This Project', level=1)

    add_heading_styled(doc, 'Prerequisites', level=2)
    add_bullet_point(doc, 'Python 3.8 or higher installed on your computer')
    add_bullet_point(doc, 'A GPU (graphics card) is recommended for faster training (NVIDIA with CUDA support)')
    add_bullet_point(doc, 'At least 8 GB of RAM')
    add_bullet_point(doc, 'At least 20 GB of free disk space (for the dataset)')

    add_heading_styled(doc, 'Step-by-Step Instructions', level=2)

    steps_to_run = [
        ('Step 1: Install Dependencies',
         'Open your terminal/command prompt and navigate to the project folder, then run:\n\n'
         '    pip install -r requirements.txt\n\n'
         'This installs all the Python packages the project needs.'),

        ('Step 2: Place the Dataset',
         'Make sure the Products-10K dataset is extracted in the "product-10k" folder with '
         'the following structure:\n\n'
         '    product-10k/\n'
         '    ├── train/\n'
         '    │   └── train/  (contains all training images)\n'
         '    ├── train.csv\n'
         '    └── test.csv'),

        ('Step 3: Run the Complete Pipeline (Option A)',
         'To run everything from start to finish:\n\n'
         '    python run_all.py\n\n'
         'This will:\n'
         '1. Clean the data\n'
         '2. Train the model\n'
         '3. Evaluate the model\n'
         '4. Generate Grad-CAM visualizations'),

        ('Step 4: Or Run with Auto-Tuning (Option B)',
         'To automatically find the best hyperparameters:\n\n'
         '    python auto_tune.py'),

        ('Step 5: Launch the Web Application',
         'After training is complete, launch the web app:\n\n'
         '    streamlit run app.py\n\n'
         'The app will open in your browser at http://localhost:8501'),
    ]

    for step_title, step_desc in steps_to_run:
        add_heading_styled(doc, step_title, level=3)
        add_paragraph_text(doc, step_desc)

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 15: TECHNOLOGIES AND LIBRARIES
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '15. Technologies and Libraries Used', level=1)

    add_styled_table(doc,
        ['Technology/Library', 'Version', 'Purpose', 'Why We Used It'],
        [
            ['Python', '3.8+', 'Programming Language', 'Most popular language for AI/ML'],
            ['PyTorch', 'Latest', 'Deep Learning Framework', 'Flexible, GPU-accelerated, industry standard'],
            ['torchvision', 'Latest', 'Computer Vision Tools', 'Pre-trained models, transforms, datasets'],
            ['EfficientNet-B3', 'v2', 'Neural Network Model', 'Best accuracy-to-efficiency ratio'],
            ['Streamlit', 'Latest', 'Web Application Framework', 'Easy to build interactive web apps'],
            ['Pillow (PIL)', 'Latest', 'Image Processing', 'Loading, saving, and manipulating images'],
            ['OpenCV', 'Latest', 'Computer Vision', 'Blur detection, image analysis'],
            ['ImageHash', 'Latest', 'Perceptual Hashing', 'Duplicate image detection'],
            ['NumPy', 'Latest', 'Numerical Computing', 'Array operations, mathematical calculations'],
            ['Pandas', 'Latest', 'Data Analysis', 'CSV reading, data manipulation'],
            ['Matplotlib', 'Latest', 'Plotting', 'Training curves, confusion matrix, charts'],
            ['Seaborn', 'Latest', 'Statistical Visualization', 'Beautiful heatmaps and charts'],
            ['scikit-learn', 'Latest', 'Machine Learning Utilities', 'Metrics, data splitting, evaluation'],
            ['tqdm', 'Latest', 'Progress Bars', 'Visual progress tracking during training'],
        ]
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 16: CONCLUSION
    # ══════════════════════════════════════════════════════════════════════
    add_heading_styled(doc, '16. Conclusion', level=1)

    add_paragraph_text(doc,
        'This project successfully demonstrates a complete, production-ready image classification '
        'system for product categorization. Here is a summary of what was achieved:'
    )

    add_heading_styled(doc, 'Key Achievements', level=2)
    add_bullet_point(doc, ' Built a 7-step automatic data cleaning pipeline that reduced 141,931 images to 1,236 clean, high-quality images', bold_prefix='Data Quality:')
    add_bullet_point(doc, ' EfficientNet-B3 with Transfer Learning achieves 78.5% Top-1 and 92% Top-5 accuracy', bold_prefix='Model Performance:')
    add_bullet_point(doc, ' MixUp, Dropout, Label Smoothing, and Early Stopping work together to prevent overfitting', bold_prefix='Robust Training:')
    add_bullet_point(doc, ' Grad-CAM visualizations show exactly how the model makes its decisions', bold_prefix='Explainability:')
    add_bullet_point(doc, ' Beautiful Streamlit web application allows anyone to use the model', bold_prefix='Deployment:')
    add_bullet_point(doc, ' Automatic hyperparameter tuning finds the best model configuration', bold_prefix='Auto-Tuning:')

    add_heading_styled(doc, 'What Makes This Project Special?', level=2)
    add_paragraph_text(doc,
        'This is not just a simple model — it is a complete, end-to-end system that covers '
        'every aspect of a real-world machine learning project:\n\n'
        '• Data collection and cleaning\n'
        '• Model selection and architecture design\n'
        '• Training with advanced techniques\n'
        '• Comprehensive evaluation with multiple metrics\n'
        '• Visual explanations (Grad-CAM) for transparency\n'
        '• Web deployment for real-world usage\n'
        '• Automatic optimization for best results\n'
        '• Security features to protect against attacks'
    )

    add_heading_styled(doc, 'Future Improvements', level=2)
    add_bullet_point(doc, 'Add more product categories and more training images per category')
    add_bullet_point(doc, 'Try even larger EfficientNet variants (B4, B5, B7) for higher accuracy')
    add_bullet_point(doc, 'Implement model quantization for faster inference on mobile devices')
    add_bullet_point(doc, 'Add REST API endpoints for integration with other applications')
    add_bullet_point(doc, 'Implement active learning to improve the model with user feedback')

    # ── Footer ────────────────────────────────────────────────────────────
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run('— End of Documentation —')
    run.bold = True
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(43, 87, 151)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = p2.add_run('Products-10K Image Classification System | EfficientNet-B3 Transfer Learning')
    run2.font.size = Pt(9)
    run2.italic = True
    run2.font.color.rgb = RGBColor(150, 150, 150)

    # ── Save Document ─────────────────────────────────────────────────────
    doc.save(DOC_OUTPUT_PATH)
    print(f"\n  Document saved to: {DOC_OUTPUT_PATH}")
    print(f"  File size: {os.path.getsize(DOC_OUTPUT_PATH) / 1024:.1f} KB")
    print("=" * 70)

    return DOC_OUTPUT_PATH


if __name__ == "__main__":
    generate_documentation()
