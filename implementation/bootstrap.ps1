param([string]$Action = "app", [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest = @())
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$rt = Join-Path $PSScriptRoot '.runtime'
$env:UV_CACHE_DIR = "$rt\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$rt\python"
$env:UV_PYTHON_BIN_DIR = "$rt\bin"
$env:UV_NO_CONFIG = '1'
$env:UV_LINK_MODE = 'copy'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = $null
$env:PYTHONHOME = $null
$env:VIRTUAL_ENV = $null
$env:HF_HOME = "$rt\cache\huggingface"
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:GRADIO_TEMP_DIR = "$rt\cache\gradio"
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:TEMP = "$rt\temp"
$env:TMP = $env:TEMP
$env:HF_HUB_OFFLINE = if ($Action -eq 'download-model') { '0' } else { '1' }
New-Item -ItemType Directory -Force -Path $rt, $env:TEMP | Out-Null
$uv = "$rt\uv.exe"
$python = "$rt\env\Scripts\python.exe"
function Run([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE." }
}
if (!(Test-Path -LiteralPath $uv)) {
    $url = 'https://github.com/astral-sh/uv/releases/download/0.11.6/uv-x86_64-pc-windows-msvc.zip'
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile "$rt\temp\uv.zip"
    Expand-Archive -LiteralPath "$rt\temp\uv.zip" -DestinationPath "$rt\temp\uv" -Force
    Copy-Item -LiteralPath (Get-ChildItem "$rt\temp\uv" -Recurse -Filter uv.exe | Select-Object -First 1).FullName -Destination $uv
}
if (!(Test-Path -LiteralPath $python)) {
    if (!(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' })) {
        throw 'No NVIDIA graphics card was found. Terrain Studio needs an NVIDIA GPU with 8 GB of memory or more.'
    }
    Run $uv @('python', 'install', '3.12.9', '--no-bin', '--no-registry')
    Run $uv @('venv', '--managed-python', '--python', '3.12.9', "$rt\env")
}
# Only mark a complete install so interrupted setups can resume.
if (!(Test-Path -LiteralPath "$rt\env\installed.txt")) {
    Run $uv @('pip', 'install', '--python', $python, '--index-url', 'https://download.pytorch.org/whl/cu128',
        'torch==2.7.1+cu128', 'torchvision==0.22.1+cu128')
    Run $uv @('pip', 'install', '--python', $python, '-r', 'requirements.txt')
    Set-Content -LiteralPath "$rt\env\installed.txt" -Value (Get-Date -Format s) -Encoding utf8
}
$base = Join-Path $PSScriptRoot "models\base\$((Get-Content -LiteralPath settings.json -Raw | ConvertFrom-Json).base_model)"
$weights = 'model_index.json', 'text_encoder\model.safetensors', 'unet\diffusion_pytorch_model.safetensors',
           'vae\diffusion_pytorch_model.safetensors'
if ($Action -eq 'app' -and ($weights | Where-Object { !(Test-Path -LiteralPath (Join-Path $base $_)) })) {
    Write-Host 'First start: downloading Stable Diffusion 1.5 (about 4 GB). This happens only once.'
    $env:HF_HUB_OFFLINE = '0'
    Run $python @('-s', 'model.py', 'download-model')
    $env:HF_HUB_OFFLINE = '1'
}
$scripts = @{ 'app' = 'app.py'; 'prepare' = 'prepare.py'; 'sheet' = 'prepare.py'; 'cards' = 'prepare.py';
              'download-model' = 'model.py'; 'train' = 'train.py'; 'evaluate' = 'evaluate.py'; 'vae-check' = 'evaluate.py' }
if (!$scripts.ContainsKey($Action)) { throw "Unknown action '$Action'. Use one of: $($scripts.Keys -join ', ')." }
& $python -s $scripts[$Action] $Action @Rest
exit $LASTEXITCODE
