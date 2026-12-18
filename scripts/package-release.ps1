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

    $targetRoot = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $repoRoot 'target' }
    $releaseDir = Join-Path $targetRoot 'release'
    $exe = Join-Path $releaseDir 'mediadiff.exe'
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

    # Copy executable, third-party notices, and top-level docs (English and Brazilian Portuguese).
    Copy-Item $exe (Join-Path $stageDir 'mediadiff.exe')
    foreach ($doc in @('README.md', 'README.pt-BR.md', 'CHANGELOG.md', 'CHANGELOG.pt-BR.md', 'SECURITY.md', 'LICENSE', 'THIRD_PARTY_NOTICES.txt')) {
        $src = Join-Path $repoRoot $doc
        if (-not (Test-Path $src)) {
            throw "Required release document missing: $src"
        }
        Copy-Item $src (Join-Path $stageDir $doc)
    }

    # Dereference and copy required ONNX Runtime provider DLLs from the release target dir.
    foreach ($dll in @('DirectML.dll', 'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll')) {
        $p = Join-Path $releaseDir $dll
        if (-not (Test-Path $p)) {
            throw "Required ONNX Runtime provider DLL missing from $releaseDir : $dll"
        }
        $item = Get-Item $p
        $rawTarget = if ($item.ResolvedTarget) {
            $item.ResolvedTarget
        } elseif ($item.LinkType -and $item.Target) {
            ($item.Target | Select-Object -First 1)
        } else {
            $item.FullName
        }
        $realSrc = if ([System.IO.Path]::IsPathRooted($rawTarget)) {
            $rawTarget
        } else {
            [System.IO.Path]::GetFullPath((Join-Path $releaseDir $rawTarget))
        }
        if (-not (Test-Path $realSrc) -or (Get-Item $realSrc).Length -le 0) {
            throw "Resolved DLL is missing or empty: $realSrc (from $p)"
        }
        Copy-Item $realSrc (Join-Path $stageDir $dll)
    }

    # Bundle required app-local VC++ dynamic CRT DLLs (for /MD portability).
    $sys32 = [Environment]::GetFolderPath('System')
    foreach ($crt in @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll')) {
        $p = Join-Path $sys32 $crt
        if (-not (Test-Path $p) -or (Get-Item $p).Length -le 0) {
            throw "Required VC++ runtime DLL missing or empty: $p"
        }
        Copy-Item $p (Join-Path $stageDir $crt)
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
