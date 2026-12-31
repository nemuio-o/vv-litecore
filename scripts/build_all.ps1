param(
    [switch]$NativeCpu,
    [string]$PythonBin = "python"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($NativeCpu) {
    $env:RUSTFLAGS = "$($env:RUSTFLAGS) -C target-cpu=native".Trim()
    Write-Host "[build_all] Enabling -C target-cpu=native"
}

Write-Host "[build_all] Building bot_stream and dic_v2_tool..."
Push-Location (Join-Path $Root "voicevox_core")
try {
    cargo build -p voicevox_core --features load-onnxruntime --release --example bot_stream --example dic_v2_tool
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Write-Host "[build_all] Staging Open JTalk dictionary v3..."
& $PythonBin (Join-Path $Root "tools\build_openjtalk_dic_v2.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$DicOut = Join-Path $Root "dl\open_jtalk_dic_v3"
$StageDir = Join-Path $Root "tools\_dic_v2_stage"
$ToolExe = Join-Path $Root "voicevox_core\target\release\examples\dic_v2_tool.exe"

Write-Host "[build_all] Compiling Open JTalk dictionary v3 -> $DicOut..."
New-Item -ItemType Directory -Force -Path (Join-Path $Root "dl") | Out-Null
& $ToolExe build $StageDir $DicOut
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[build_all] Done!"
Write-Host "  Binary: $(Join-Path $Root 'voicevox_core\target\release\examples\bot_stream.exe')"
Write-Host "  Dict  : $DicOut"
