$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

$Python = Get-Command py -ErrorAction SilentlyContinue
if ($Python) {
    & py -3 -c "import sys; assert sys.version_info >= (3,10)"
    if ($LASTEXITCODE -ne 0) { throw "Python 3.10+ is required." }
    & py -3 -m venv (Join-Path $Root ".venv")
} else {
    $Python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $Python) { throw "Install Python 3.10+ from https://www.python.org/downloads/ and retry." }
    & python -c "import sys; assert sys.version_info >= (3,10)"
    if ($LASTEXITCODE -ne 0) { throw "Python 3.10+ is required." }
    & python -m venv (Join-Path $Root ".venv")
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install $Root
Write-Host ""
Write-Host "DOS-LLM installed."
Write-Host "Run: .\.venv\Scripts\dosllm.exe version"
Write-Host "Help: .\.venv\Scripts\dosllm.exe --help"
