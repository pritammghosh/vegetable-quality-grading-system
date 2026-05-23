$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
  if (Get-Command py -ErrorAction SilentlyContinue) {
    $pySpec = $null
    foreach ($cand in @("-3.11", "-3.10")) {
      try {
        py $cand -c "import sys; print(sys.version)" *> $null
        $pySpec = $cand
        break
      } catch {
      }
    }
    if ($null -ne $pySpec) {
      py $pySpec -m venv .venv
    } else {
      py -m venv .venv
      Write-Warning "Python 3.10/3.11 not found via py launcher; created venv with default Python. If installs fail, install Python 3.11 and re-run."
    }
  } else {
    python -m venv .venv
  }
}

& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "Done. Activate with: .\\.venv\\Scripts\\Activate.ps1"
