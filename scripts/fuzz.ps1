#Requires -Version 7.0
<#
.SYNOPSIS
    Runs all cargo-fuzz targets under fuzz/ for a fixed duration per target.
#>
[CmdletBinding()]
param(
    [int]$Seconds = 60,
    [string[]]$Targets = @(
        'format_sniff',
        'header_parse',
        'decode_image',
        'cache_blobs',
        'manifest_json',
        'verify_compare'
    )
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$fuzzToolchainFile = Join-Path $repoRoot 'fuzz\rust-toolchain.toml'
$toolchain = if ((Test-Path $fuzzToolchainFile) -and ((Get-Content -Raw $fuzzToolchainFile) -match 'channel\s*=\s*"([^"]+)"')) {
    $Matches[1]
} else {
    'nightly'
}
$targetList = $Targets | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ }

# Match MSVC C++ STL ASan annotation flags to prebuilt non-ASan ort-sys static libraries (avoids LNK2038).
if ($env:CXXFLAGS -notmatch '_DISABLE_STRING_ANNOTATION') {
    $env:CXXFLAGS = ("$env:CXXFLAGS /D_DISABLE_STRING_ANNOTATION /D_DISABLE_VECTOR_ANNOTATION").Trim()
}

# On MSVC two instrumentations end exception cleanup blocks in an illegal instruction (`ud2`), so
# a libjpeg error that `catch_unwind` handles looked like a crash: the indirect-call hook of
# coverage level 4 (cargo-fuzz's default; 3 keeps edge coverage) and ASan's stack frame marks
# (heap and global checks stay on).
# LLVM refuses a repeated option, so a second run in the same shell must not add them again.
if ($env:RUSTFLAGS -notmatch 'sanitizer-coverage-level') {
    $env:RUSTFLAGS = ("$env:RUSTFLAGS -Cllvm-args=-sanitizer-coverage-level=3 -Cllvm-args=-asan-stack=0").Trim()
}

# Add the MSVC Hostx64\x64 directory to PATH so clang_rt.asan_dynamic-x86_64.dll loads at runtime.
# It must be the default toolset, the one rustc links with: the GitHub runner has several, and the
# DLL of an older one stops the target at startup (missing `__sanitizer_weak_hook_memcmp`).
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$asanDir = $null
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsPath) {
        $version = (Get-Content -Raw (Join-Path $vsPath 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt')).Trim()
        $dir = Join-Path $vsPath "VC\Tools\MSVC\$version\bin\Hostx64\x64"
        if (Test-Path (Join-Path $dir 'clang_rt.asan_dynamic-x86_64.dll')) { $asanDir = $dir }
    }
}
if ($asanDir -and ($env:PATH -notlike "*$asanDir*")) {
    $env:PATH = "$asanDir;$env:PATH"
}

# Build every target once and run the executables directly. `cargo fuzz run` builds twice per
# target, and each time ort-sys recreates its DLL links and makes Cargo rebuild the whole crate.
$env:ASAN_OPTIONS = (@($env:ASAN_OPTIONS, 'detect_odr_violation=0') | Where-Object { $_ }) -join ':' # as cargo-fuzz does

Push-Location $repoRoot
try {
    cargo "+$toolchain" fuzz build
    if ($LASTEXITCODE -ne 0) { throw 'cargo fuzz build failed' }
    foreach ($target in $targetList) {
        Write-Host "=== Fuzzing $target ($Seconds s, toolchain $toolchain) ==="
        $corpus = "fuzz\corpus\$target"
        $artifacts = "fuzz\artifacts\$target"
        New-Item -ItemType Directory -Force $corpus, $artifacts | Out-Null
        & "fuzz\target\x86_64-pc-windows-msvc\release\$target.exe" "-artifact_prefix=$artifacts\" "-max_total_time=$Seconds" $corpus
        if ($LASTEXITCODE -ne 0) {
            throw "Fuzz target '$target' failed"
        }
    }
} finally {
    Pop-Location
}
