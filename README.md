# AgriVision AI — Train YOLOv8 First (MVP)

Right now we keep it simple:

1) **Annotate** your 900 images (YOLO format)
2) **Train YOLOv8** on your dataset
3) **Test YOLOv8** on images and see bounding boxes

ResNet50 grading comes next (after YOLO works end-to-end).

## Step 1 — Setup (Windows)

> Recommended Python: **3.10 or 3.11**. (YOLOv8 can be flaky on Python 3.12.)

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

## Step 2 — Put your dataset here

After annotation/export, you should have:

```
datasets/
  images/{train,val,test}
  labels/{train,val,test}   # YOLO .txt labels
```

Update `data.yaml` if your class list differs.

## Step 3 — Train YOLOv8

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_yolo.ps1
```

After training, copy the best weights to:

`models/yolo_best.pt`

Typical location:

`runs/yolo_train/weights/best.pt`

## Step 4 — Test YOLOv8 on images

```powershell
powershell -ExecutionPolicy Bypass -File scripts/predict_yolo.ps1 -Source datasets\\images\\test
```

Outputs annotated images to: `runs/predict_out`

## Optional — Install Label Studio (when you start annotation)

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-annotation.txt
label-studio start
```
