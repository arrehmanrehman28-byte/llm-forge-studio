$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot "../.."))

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-build.txt

$bundlePath = Join-Path (Get-Location) "dist/LLMForgeStudio"
$archivePath = Join-Path (Get-Location) "dist/LLMForgeStudio-windows-x64.zip"
if (Test-Path $bundlePath) { Remove-Item $bundlePath -Recurse -Force }
if (Test-Path $archivePath) { Remove-Item $archivePath -Force }

python -m PyInstaller --noconfirm --clean packaging/windows/LLMForgeStudio.spec
if (-not (Test-Path (Join-Path $bundlePath "LLMForgeStudio.exe"))) {
    throw "PyInstaller did not create dist/LLMForgeStudio/LLMForgeStudio.exe"
}
Copy-Item "packaging/windows/README.txt" $bundlePath
Copy-Item "LICENSE" $bundlePath

Compress-Archive -Path $bundlePath -DestinationPath $archivePath -CompressionLevel Optimal
Write-Host "Windows portable bundle created: $archivePath"
