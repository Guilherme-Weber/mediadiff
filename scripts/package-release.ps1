#Requires -Version 7.0
<#
.SYNOPSIS
    Packages a portable Windows x64 release archive of mediadiff with app-local runtime DLLs and SHA-256 checksums.
#>
[CmdletBinding()]
param(
    [string]$OutDir = "dist",
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    $cargoToml = Get-Content -Raw (Join-Path $repoRoot 'Cargo.toml')
    if ($cargoToml -notmatch '(?m)^version\s*=\s*"([^"]+)"') {
        throw "Could not parse package version from Cargo.toml"
    }
    $version = $Matches[1]
    Write-Host "Packaging mediadiff v$version (windows-x86_64)..."

    if (-not $SkipBuild) {
        cargo build --release --locked
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release --locked failed" }
    }

    $exe = Join-Path $repoRoot 'target\release\mediadiff.exe'
    if (-not (Test-Path $exe)) {
        throw "Release binary not found at $exe"
    }

    $outAbs = [System.IO.Path]::GetFullPath($OutDir)
    $stageName = "mediadiff-$version-x86_64-pc-windows-msvc"
    $stageDir = Join-Path $outAbs $stageName
    $zipPath = Join-Path $outAbs "$stageName.zip"
    $sumsPath = Join-Path $outAbs 'SHA256SUMS.txt'

    if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
    if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stageDir 'models') | Out-Null

    # Copy executable and top-level docs (English and Brazilian Portuguese).
    Copy-Item $exe (Join-Path $stageDir 'mediadiff.exe')
    foreach ($doc in @('README.md', 'README.pt-BR.md', 'CHANGELOG.md', 'CHANGELOG.pt-BR.md', 'SECURITY.md', 'LICENSE')) {
        $src = Join-Path $repoRoot $doc
        if (Test-Path $src) {
            Copy-Item $src (Join-Path $stageDir $doc)
        }
    }

    # Dereference and copy ONNX Runtime provider DLLs from target\release (skipping TensorRT unless needed).
    $releaseDir = Join-Path $repoRoot 'target\release'
    foreach ($dll in @('DirectML.dll', 'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll')) {
        $p = Join-Path $releaseDir $dll
        if (Test-Path $p) {
            $item = Get-Item $p
            $realSrc = if ($item.ResolvedTarget) {
                $item.ResolvedTarget
            } elseif ($item.LinkType -and $item.Target) {
                ($item.Target | Select-Object -First 1)
            } else {
                $item.FullName
            }
            Copy-Item $realSrc (Join-Path $stageDir $dll)
        }
    }

    # Bundle app-local VC++ dynamic CRT DLLs if available on the build host (for /MD portability).
    $sys32 = [Environment]::GetFolderPath('System')
    foreach ($crt in @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll')) {
        $p = Join-Path $sys32 $crt
        if (Test-Path $p) {
            Copy-Item $p (Join-Path $stageDir $crt)
        }
    }

    Compress-Archive -Path $stageDir -DestinationPath $zipPath -CompressionLevel Optimal

    $hash = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
    $sumLine = "$hash  $stageName.zip"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($sumsPath, "$sumLine`n", $utf8NoBom)

    Write-Host "Created: $zipPath"
    Write-Host "SHA-256: $sumLine"
    Get-ChildItem $stageDir | Select-Object Name, Length | Format-Table -AutoSize
} finally {
    Pop-Location
}
