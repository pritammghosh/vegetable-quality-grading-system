$ErrorActionPreference = "Stop"

param(
  [Parameter(Mandatory = $true)]
  [string]$Source,
  [string]$Weights = "models/yolo_best.pt",
  [string]$Out = "runs/predict_out",
  [double]$Conf = 0.25
)

& .\.venv\Scripts\Activate.ps1

python -m src.predict_yolo --weights $Weights --source $Source --out $Out --conf $Conf

