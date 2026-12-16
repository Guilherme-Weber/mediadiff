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
Push-Location $repoRoot
try {
    foreach ($target in $Targets) {
        Write-Host "=== Fuzzing $target ($Seconds s) ==="
        cargo fuzz run $target -- "-max_total_time=$Seconds"
        if ($LASTEXITCODE -ne 0) {
            throw "cargo fuzz failed on target '$target'"
        }
    }
} finally {
    Pop-Location
}
