# AgriVision AI — Initial Steps & Project Documentation

This document provides a comprehensive, step-by-step history and guide of the work completed for the **AgriVision AI** Vegetable Segmentation & Grading System. It acts as the source of truth for the project setup, dataset preparation, and AI auto-labeling pipeline.

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Step 1: Environment Setup & Code Optimization](#-step-1-environment-setup--code-optimization)
3. [Step 2: Git Initialization & GitHub Backup](#-step-2-git-initialization--github-backup)
4. [Step 3: Label Studio Annotation Setup](#-step-3-label-studio-annotation-setup)
5. [Step 4: Bounding Box Annotation Workflow](#-step-4-bounding-box-annotation-workflow)
6. [Step 5: The AI-Assisted Auto-Labeler Pipeline](#-step-5-the-ai-assisted-auto-labeler-pipeline)
7. [Step 6: Next Steps (Final Model Training & Grading)](#-step-6-next-steps-final-model-training--grading)

---

## 🍅 Project Overview

The objective of **AgriVision AI** is to build a two-stage computer vision pipeline for grading vegetable quality:
1. **YOLOv8 Detection/Segmentation:** Detect where the vegetables (tomatoes) are in an image and draw bounding boxes around them.
2. **ResNet50 Classification:** Crop out those bounding box regions of interest (ROIs) and feed them to a ResNet50 classifier to grade them as **Ripe**, **Unripe**, or **Rotten**.

---

## 🛠️ Step 1: Environment Setup & Code Optimization

### 1.1 Virtual Environment
The project uses a Python virtual environment (`.venv`) based on Python 3.10/3.11 for absolute stability with the machine learning libraries (avoiding flaky dependency issues on Python 3.12+).

### 1.2 Code Refactoring (`src/predict_yolo.py`)
During the codebase review, we refactored and optimized the prediction script `src/predict_yolo.py` to fix critical issues:
* **Removed OpenCV Dependency:** Replaced `opencv-python` (`cv2`) with `Pillow` (`PIL`) for image loading and saving. This prevents common Windows-specific DLL load errors (e.g. `ImportError: DLL load failed`).
* **Fixed Double-Loading Bottleneck:** Removed redundant disk read operations (`cv2.imread`). Previously, images were read from disk unnecessarily. Removing this made the inference pipeline **significantly faster**.
* **Clean Layout Conversion:** Handled YOLO's internal `BGR` format numpy arrays, converting them to `RGB` before exporting using Pillow.

---

## 📁 Step 2: Git Initialization & GitHub Backup

To ensure version control and smooth collaboration with team members, we fully configured and pushed the codebase:
1. **Initialized Git:** Set up a clean local Git repository.
2. **Safety Filters (`.gitignore`):** Configured `.gitignore` to prevent massive raw image datasets (1,600+ images) or virtual environments from being committed to GitHub, keeping the repository clean and light.
3. **Linked Remote Origin:** Added your GitHub repository:
   ```bash
   git remote add origin https://github.com/pritammghosh/vegetable-quality-grading-system.git
   ```
4. **First Push:** Staged all scripts, committed them, and pushed them to the `main` branch:
   👉 **[GitHub Live Repo](https://github.com/pritammghosh/vegetable-quality-grading-system)**

---

## 🏷️ Step 3: Label Studio Annotation Setup

To annotate the dataset, we deployed **Label Studio**, a professional local annotation server.

### 3.1 Resolving Browser Upload Limits
When dragging and dropping 1,600+ images, Label Studio threw a `DATA_UPLOAD_MAX_NUMBER_FILES` browser limit error. We resolved this by stopping the server and restarting it with a custom environment variable, increasing the limit to **5,000 files**:
```bash
DATA_UPLOAD_MAX_NUMBER_FILES=5000 label-studio start
```

### 3.2 Labeling Project Configuration
We created a project named **`vegetable-quality-grading-system`**:
* **Template:** *Computer Vision ➔ Object Detection with Bounding Boxes*
* **Active Classes:** **`Tomato`** (a single class, because YOLO's only job is finding the tomatoes. The classification/grading happens in the next stage!).

---

## 🎯 Step 4: Bounding Box Annotation Workflow

We established and executed high-quality bounding box annotation guidelines:
1. **Tight Boxes:** Bounding boxes must fit closely around the edges of each individual tomato. Very little background should show inside the box.
2. **Individual Boxing:** Even if tomatoes overlap, each tomato must have its own separate box (not one large box grouping multiple tomatoes).
3. **Ignore Blurry Noise:** Very blurry, out-of-focus background tomatoes are ignored to prevent the model from learning to detect noise.
4. **Keyboard Shortcuts:** Utilized **`1`** to activate the `Tomato` drawing tool, and **`Ctrl + Enter`** to submit and go to the next task.

🏆 **Milestone Achieved:** You successfully manually annotated **106 images** with absolute professional precision!

---

## 🤖 Step 5: The AI-Assisted Auto-Labeler Pipeline

Drawing 1,600+ boxes manually takes a lot of time. To speed this up by **5x to 10x**, we built a custom script **`scripts/auto_label.py`** that automates the remaining 1,530 images using **Active Learning**.

### 5.1 Auto-Labeler Mechanics (`scripts/auto_label.py`)
Here is how the automated pipeline works when you run `python -m scripts.auto_label`:

```mermaid
graph TD
    A[Export 106 annotations from Label Studio] --> B[Split into 90 Train / 16 Val]
    B --> C[Train 'Baby' YOLOv8 model for 25 epochs]
    C --> D[Load trained weights runs/baby_yolo_train/weights/best.pt]
    D --> E[Scan raw unripe/ripe/Rotten folders]
    E --> F[Run inference on remaining 1,530 images]
    F --> G[Generate YOLO format coordinate .txt files]
    G --> H[Distribute and stage all 1,636 files in datasets/]
```

### 5.2 Results
Once the pipeline finishes running, your entire **1,636-image dataset** is fully annotated, organized, and staged inside the workspace:
* `datasets/images/{train, val, test}`
* `datasets/labels/{train, val, test}`

---

## 🚀 Step 6: Next Steps (Final Model Training & Grading)

Once your dataset is fully staged by the auto-labeler, here are the steps to complete your system:

### 6.1 Train the Final YOLOv8 Detector
Train your final high-accuracy detector on all 1,600+ labeled images:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_yolo.ps1
```
This will produce your final weights at `runs/yolo_train/weights/best.pt`. Copy these to `models/yolo_best.pt`.

### 6.2 The Downstream Classifier (ResNet50)
1. We will write a cropping script to extract the tomato ROIs from `datasets/images/` using the bounding boxes.
2. The cropped images will automatically be saved under `classifier_dataset/train/` and `val/` directories under `ripe`, `unripe`, and `Rotten` classes.
3. We will train a ResNet50 model to classify these cropped tomato qualities.
4. Integrate both in `pipeline.py` to create the final production-ready grading application.
