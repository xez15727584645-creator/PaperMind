param(
    [switch]$SmallModel,
    [switch]$Queued,
    [ValidateRange(1,16)][int]$Workers = 4,
    [ValidateRange(0,16)][int]$Slots = 0
)
if (!$Queued) { $Workers = 1 }
if (!$Slots) { $Slots = [Math]::Min($Workers, 4) }
$contextSize = 8192 * $Slots
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
if (!(Test-Path $python)) {
    $runtime = Join-Path $env:USERPROFILE ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
    if (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } elseif (Test-Path $runtime) {
        & $runtime -m venv .venv
    } else { throw "Install Python 3.12 first" }
    if ($LASTEXITCODE) { throw "Python 3.12 is required" }
}
& $python -m pip install -r requirements-neural.txt --disable-pip-version-check
if ($LASTEXITCODE) { throw "Dependency installation failed" }
if ($Queued) {
    & $python -m pip install -r requirements-service.txt --disable-pip-version-check
    if ($LASTEXITCODE) { throw "Service dependency installation failed" }
}
$modelName = if ($SmallModel) { "qwen.gguf" } else { "q3.gguf" }
$downloadFlag = if ($SmallModel) { "--qwen" } else { "--qwen3" }
& $python fetch_models.py $downloadFlag
if ($LASTEXITCODE) { throw "Model download failed" }
$binary = "reports/engine/llama-server.exe"
if (Test-Path "reports/gpu/llama-server.exe") {
    $binary = "reports/gpu/llama-server.exe"
}
if (!(Test-Path $binary)) {
    $url = "https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-win-cpu-x64.zip"
    curl.exe -fsSL --retry 3 $url -o reports/engine.zip
    if ($LASTEXITCODE) { throw "Engine download failed" }
    if ((Get-FileHash reports/engine.zip).Hash -ne "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef") {
        throw "Invalid engine checksum"
    }
    Expand-Archive -LiteralPath reports/engine.zip -DestinationPath reports/engine -Force
}
$process = Start-Process -FilePath $binary -ArgumentList "-m reports/models/$modelName --alias $modelName --host 127.0.0.1 --port 18765 -c $contextSize -t 4 -np $Slots -cb" -WindowStyle Hidden -PassThru
$previousModel = $env:PAPERMIND_MODEL
$previousWorkers = $env:PAPERMIND_WORKERS
try {
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        if ($process.HasExited) { throw "llama-server stopped; check port 18765" }
        try {
            $health = Invoke-RestMethod http://127.0.0.1:18765/health -TimeoutSec 2
            if ($health.status -eq "ok") { $ready = $true; break }
        } catch { Start-Sleep -Seconds 1 }
    }
    if (!$ready) { throw "Model startup timed out" }
    Write-Host "http://127.0.0.1:8765 - select local-gguf and rerank"
    $env:PAPERMIND_MODEL = $modelName
    $env:PAPERMIND_WORKERS = "$Workers"
    if ($Queued) { & $python local_queue.py } else { & $python app.py }
    if ($LASTEXITCODE) { throw "PaperMind could not start" }
} finally {
    $env:PAPERMIND_MODEL = $previousModel
    $env:PAPERMIND_WORKERS = $previousWorkers
    if (!$process.HasExited) { $process.Kill() }
}
