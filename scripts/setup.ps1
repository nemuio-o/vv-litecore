param(
    [switch]$Portable,
    [switch]$SkipTune,
    [string]$OrtLib = "",
    [string]$Vvm = "",
    [int]$SampleRate = 24000,
    [int]$Runs = 3,
    [string]$PythonBin = "python"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$buildArgs = @{ PythonBin = $PythonBin }
if (-not $Portable) {
    $buildArgs.NativeCpu = $true
    Write-Host "[setup] Local-PC max speed build (-C target-cpu=native enabled; pass -Portable for redistribution)"
} else {
    Write-Host "[setup] Portable redistribution build (-C target-cpu=native disabled)"
}

& (Join-Path $PSScriptRoot "build_all.ps1") @buildArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($SkipTune) {
    Write-Host "[setup] Skipping autotune (-SkipTune)"
    exit 0
}

$resolvedOrt = if ($OrtLib) { $OrtLib } elseif ($env:VV_ORT_LIB) { $env:VV_ORT_LIB } else {
    $c = Join-Path $Root "dl\product\voicevox_core\onnxruntime\lib\voicevox_onnxruntime.dll"
    if (Test-Path $c) { $c } else { "" }
}
$resolvedVvm = if ($Vvm) { $Vvm } elseif ($env:VV_VVM_PATH) { $env:VV_VVM_PATH } else {
    $c = Join-Path $Root "dl\product\voicevox_core\models\vvms\0.vvm"
    if (Test-Path $c) { $c } else { "" }
}
$dicDir = Join-Path $Root "dl\open_jtalk_dic_v3"

if ($resolvedOrt -and $resolvedVvm -and (Test-Path $resolvedOrt) -and (Test-Path $resolvedVvm)) {
    Write-Host "[setup] Running CPU auto-tuner to generate vv-ttfa.env..."
    & $PythonBin (Join-Path $Root "tools\autotune.py") `
        --ort $resolvedOrt `
        --vvm $resolvedVvm `
        --dict-dir $dicDir `
        --sample-rate $SampleRate `
        --runs $Runs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host ""
    Write-Host "[setup] Build and dictionary are ready! ORT/VVM not found yet, so autotune was skipped."
    Write-Host "Place voicevox_onnxruntime.dll and 0.vvm under dl\product\voicevox_core\... (see README.md), then run:"
    Write-Host "  $PythonBin tools\autotune.py --ort <PATH_TO_ORT> --vvm <PATH_TO_VVM> --dict-dir dl\open_jtalk_dic_v3"
}
