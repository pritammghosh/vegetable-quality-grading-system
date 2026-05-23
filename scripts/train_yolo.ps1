$ErrorActionPreference = "Stop"

& .\.venv\Scripts\Activate.ps1

python -m src.train_yolo --data data.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16 --project runs --name yolo_train

