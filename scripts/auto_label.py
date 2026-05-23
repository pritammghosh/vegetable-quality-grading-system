import os
import shutil
import random
from pathlib import Path
from ultralytics import YOLO

def main():
    # 1. Define paths
    export_dir = Path("c:/Users/prita/Downloads/project-2-at-2026-05-23-22-55-6c052f3e")
    raw_dataset_dir = Path("c:/Users/prita/Downloads/tomato final dataset/tomato final dataset")
    project_dir = Path(".")
    datasets_dir = project_dir / "datasets"

    print("🚀 Starting AI-Assisted Auto-Labeling Pipeline...")

    # Verify export dir exists
    if not export_dir.exists():
        print(f"❌ Error: Export directory not found at {export_dir}")
        return
    if not raw_dataset_dir.exists():
        print(f"❌ Error: Raw dataset directory not found at {raw_dataset_dir}")
        return

    # 2. Get list of manually annotated images
    manual_images_dir = export_dir / "images"
    manual_labels_dir = export_dir / "labels"
    
    manual_image_paths = sorted(list(manual_images_dir.glob("*")))
    print(f"📦 Found {len(manual_image_paths)} manually annotated images.")

    # 3. Clean and prepare datasets/ folders
    for folder in ["images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"]:
        path = datasets_dir / folder
        path.mkdir(parents=True, exist_ok=True)
        # Clean folder but keep .gitkeep
        for f in path.glob("*"):
            if f.name != ".gitkeep":
                if f.is_file():
                    f.unlink()

    # 4. Split and copy the 106 manual images (90% train, 10% val)
    random.seed(42)
    random.shuffle(manual_image_paths)
    
    split_idx = int(len(manual_image_paths) * 0.9)
    train_manual = manual_image_paths[:split_idx]
    val_manual = manual_image_paths[split_idx:]

    def copy_subset(subset, target):
        for img_path in subset:
            lbl_name = img_path.stem + ".txt"
            lbl_path = manual_labels_dir / lbl_name
            
            # Copy image
            shutil.copy2(img_path, datasets_dir / "images" / target / img_path.name)
            # Copy label if exists, else write empty file
            if lbl_path.exists():
                shutil.copy2(lbl_path, datasets_dir / "labels" / target / lbl_name)
            else:
                with open(datasets_dir / "labels" / target / lbl_name, "w") as f:
                    pass

    print("📂 Splitting manual annotations into train/val subsets...")
    copy_subset(train_manual, "train")
    copy_subset(val_manual, "val")
    print(f"   - Staged {len(train_manual)} manual images for training.")
    print(f"   - Staged {len(val_manual)} manual images for validation.")

    # 5. Train the "Baby" YOLOv8 Model on your 106 manual images (or skip if already trained)
    baby_weights = None
    for p in Path("runs").rglob("best.pt"):
        if "baby_yolo_train" in str(p):
            baby_weights = p
            break

    if baby_weights and baby_weights.exists():
        print(f"\nℹ️ Found pre-existing 'baby_yolo_train' weights at {baby_weights}.")
        print("   Skipping training and loading weights directly to save time!")
    else:
        print("\n🧠 Training the 'Baby' YOLOv8 model on your 106 manual images for 25 epochs...")
        model = YOLO("yolov8n.pt")
        model.train(
            data="data.yaml",
            epochs=25,
            imgsz=640,
            batch=16,
            project="runs",
            name="baby_yolo_train",
            exist_ok=True
        )
        
        # Re-check weights after training
        for p in Path("runs").rglob("best.pt"):
            if "baby_yolo_train" in str(p):
                baby_weights = p
                break

    # 6. Load the trained "Baby" weights
    if baby_weights is None or not baby_weights.exists():
        print("❌ Error: Trained weights for 'baby_yolo_train' not found under runs/ directory.")
        return
    
    print(f"\n✅ Loading weights from {baby_weights} for auto-labeling...")
    predictor = YOLO(str(baby_weights))

    # 7. Collect all the remaining raw images from 'ripe', 'unripe', and 'Rotten' folders
    print("\n🔍 Scanning raw folders for remaining images...")
    raw_image_paths = []
    manual_filenames = {p.name for p in manual_image_paths}
    
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for category in ["ripe", "unripe", "Rotten"]:
        cat_dir = raw_dataset_dir / category
        if cat_dir.exists():
            for p in cat_dir.rglob("*"):
                if p.suffix.lower() in exts and p.name not in manual_filenames:
                    raw_image_paths.append((p, category))

    print(f"📦 Found {len(raw_image_paths)} un-annotated images.")

    # 8. Distribute and auto-label the remaining 1,530 images
    # We split them: 70% to train, 20% to val, 10% to test
    random.shuffle(raw_image_paths)
    
    n_total = len(raw_image_paths)
    idx_val = int(n_total * 0.7)
    idx_test = int(n_total * 0.9)
    
    splits = {
        "train": raw_image_paths[:idx_val],
        "val": raw_image_paths[idx_val:idx_test],
        "test": raw_image_paths[idx_test:]
    }

    print("\n🤖 Running AI Auto-Labeling on remaining dataset...")
    
    for split_name, image_list in splits.items():
        print(f"   - Processing {len(image_list)} images for '{split_name}' split...")
        if not image_list:
            continue
            
        # Run predictions in batches to save memory
        batch_size = 32
        for i in range(0, len(image_list), batch_size):
            batch = image_list[i:i+batch_size]
            batch_paths = [str(item[0]) for item in batch]
            
            # Run inference using the trained baby model
            results = predictor.predict(batch_paths, conf=0.25, verbose=False)
            
            for (orig_path, category), res in zip(batch, results):
                dest_img_name = orig_path.name
                dest_lbl_name = orig_path.stem + ".txt"
                
                # 1. Copy image to datasets/images/{split}/
                shutil.copy2(orig_path, datasets_dir / "images" / split_name / dest_img_name)
                
                # 2. Write predicted bounding boxes to datasets/labels/{split}/
                lbl_path = datasets_dir / "labels" / split_name / dest_lbl_name
                with open(lbl_path, "w") as lf:
                    # Extract bounding box info in YOLO format
                    # boxes coordinates are: class_id, x_center, y_center, width, height (normalized)
                    for box in res.boxes:
                        cls_id = int(box.cls[0].item())
                        # YOLO outputs normalized xywh
                        xywh = box.xywhn[0].tolist()  # [x_center, y_center, width, height]
                        lf.write(f"{cls_id} {' '.join(map(str, xywh))}\n")

    print("\n🎉 ======================================================= 🎉")
    print("🚀 Auto-Labeling Complete! 🚀")
    print(f"All images have been successfully labeled and split:")
    for split_name in ["train", "val", "test"]:
        imgs_count = len(list((datasets_dir / "images" / split_name).glob("*"))) - 1 # excluding .gitkeep
        print(f"   - '{split_name}' set contains: {imgs_count} labeled images.")
    print("=========================================================")
    print("👉 Next step: You are now fully ready to train your final model!")
    print("   Run your main training script to train on all 1,600+ labeled images:")
    print("   powershell -ExecutionPolicy Bypass -File scripts/train_yolo.ps1")
    print("🎉 ======================================================= 🎉")

if __name__ == "__main__":
    main()
