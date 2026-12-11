$ErrorActionPreference = "Stop"
$root = "D:\Robot_Anomaly_Detection"
$env:HF_HOME = "$root\.cache\hf"; $env:TMP = "$root\.cache\tmp"; $env:TEMP = $env:TMP
$py = "$root\.venv\Scripts\python.exe"
Set-Location "$root\fault-masking"
New-Item -ItemType Directory -Force "results\metrics\smoke_voraus_moment" | Out-Null
foreach ($s in "0.001", "0.005") {
    $exp = "smoke_voraus_moment/slope$s"
    & $py methods\moment\run_moment.py --dataset voraus --experiment $exp --ramp-slope $s --ramp-onset 100
    if ($LASTEXITCODE -ne 0) { throw "run_moment failed ($s)" }
    & $py scripts\compute_metrics.py --experiment $exp
}
