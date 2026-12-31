param(
    [switch]$Portable,
    [switch]$SkipTune,
    [switch]$SkipDownload,
    [string]$OrtLib = "",
    [string]$Vvm = "",
    [string]$ModelsPattern = "0.vvm",
    [int]$SampleRate = 24000,
    [int]$Runs = 3,
    [string]$PythonBin = "python"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VvVersion = "0.17.1"

# 1. Detect prebuilt Release archive layout vs source clone layout
$ReleaseBin = Join-Path $Root "bot_stream.exe"
$SourceBin = Join-Path $Root "voicevox_core\target\release\examples\bot_stream.exe"
$DicDir = Join-Path $Root "dl\open_jtalk_dic_v3"
$DicReady = Test-Path (Join-Path $DicDir "sys.dic")

if ((Test-Path $ReleaseBin) -and $DicReady) {
    $BinPath = $ReleaseBin
    Write-Host "[setup] Prebuilt Release package detected (skipping Rust/CMake build)."
} elseif ((Test-Path $SourceBin) -and $DicReady) {
    $BinPath = $SourceBin
    Write-Host "[setup] Existing source build and dic_v3 detected."
} else {
    $buildArgs = @{ PythonBin = $PythonBin }
    if (-not $Portable) {
        $buildArgs.NativeCpu = $true
        Write-Host "[setup] Local-PC max speed build (-C target-cpu=native enabled; pass -Portable for redistribution)"
    } else {
        Write-Host "[setup] Portable redistribution build (-C target-cpu=native disabled)"
    }
    & (Join-Path $PSScriptRoot "build_all.ps1") @buildArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $BinPath = $SourceBin
}

# 2. Resolve or download official VOICEVOX ONNX Runtime & VVM model
$DefaultOrt = Join-Path $Root "dl\product\voicevox_core\onnxruntime\lib\voicevox_onnxruntime.dll"
$DefaultVvm = Join-Path $Root "dl\product\voicevox_core\models\vvms\$ModelsPattern"

$resolvedOrt = if ($OrtLib) { $OrtLib } elseif ($env:VV_ORT_LIB) { $env:VV_ORT_LIB } else { $DefaultOrt }
$resolvedVvm = if ($Vvm) { $Vvm } elseif ($env:VV_VVM_PATH) { $env:VV_VVM_PATH } else { $DefaultVvm }

if ((-not (Test-Path $resolvedOrt) -or -not (Test-Path $resolvedVvm)) -and -not $SkipDownload) {
    Write-Host ""
    Write-Host "[setup] Official VOICEVOX ONNX Runtime / VVM model not found locally."
    Write-Host "[setup] Downloading from official VOICEVOX/voicevox_core ($VvVersion)..."
    Write-Host "[setup] Note: ORT and VVM files are governed by VOICEVOX's own terms of use."
    $dlDir = Join-Path $Root "dl\_downloader"
    $dlOut = Join-Path $Root "dl\product\voicevox_core"
    New-Item -ItemType Directory -Force -Path $dlDir, $dlOut | Out-Null
    $dlExe = Join-Path $dlDir "download-windows-x64.exe"
    if (-not (Test-Path $dlExe)) {
        $url = "https://github.com/VOICEVOX/voicevox_core/releases/download/$VvVersion/download-windows-x64.exe"
        Invoke-WebRequest -Uri $url -OutFile $dlExe -UseBasicParsing
    }
    & $dlExe --only onnxruntime --only models --models-pattern $ModelsPattern --devices cpu --output $dlOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (Test-Path $DefaultOrt) { $resolvedOrt = $DefaultOrt }
    if (Test-Path $DefaultVvm) { $resolvedVvm = $DefaultVvm }
}

if ($SkipTune) {
    Write-Host "[setup] Skipping autotune (-SkipTune)"
    exit 0
}

$pyCmd = Get-Command $PythonBin -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    Write-Host "[setup] Python not found; skipping CPU autotune (bot_stream still auto-detects thread count)."
    exit 0
}

if ((Test-Path $resolvedOrt) -and (Test-Path $resolvedVvm)) {
    Write-Host "[setup] Running CPU auto-tuner to generate vv-ttfa.env..."
    & $PythonBin (Join-Path $Root "tools\autotune.py") `
        --bin $BinPath `
        --ort $resolvedOrt `
        --vvm $resolvedVvm `
        --dict-dir $DicDir `
        --sample-rate $SampleRate `
        --runs $Runs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host ""
    Write-Host "[setup] Ready! Example:"
    Write-Host "  `"$BinPath`" --text `"こんにちは、テストです。`" --out out.wav"
} else {
    Write-Host ""
    Write-Host "[setup] ORT/VVM not found, so autotune was skipped."
    Write-Host "Place voicevox_onnxruntime.dll and $ModelsPattern under dl\product\voicevox_core\... or pass -OrtLib / -Vvm."
}
