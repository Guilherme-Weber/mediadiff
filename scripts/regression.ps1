#Requires -Version 7.0
<#
.SYNOPSIS
    Runs a side-by-side CLI scan regression between a baseline mediadiff binary (or GitHub release
    tag) and a candidate binary on a read-only folder of image copies.
.EXAMPLE
    pwsh -File scripts/regression.ps1 -Baseline v1.1.0 -Candidate D:\work\mediadiff.exe -CorpusDir D:\work\corpus
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$Baseline,

    [string]$Candidate = "",

    [Parameter(Mandatory)]
    [string]$CorpusDir,

    [string]$OutDir = "",

    [string]$Model = "",

    [string[]]$ExtraArgs = @(),

    [switch]$FailOnGreenDiff
)

$ErrorActionPreference = 'Stop'

function Resolve-CandidateExe([string]$PathArg) {
    if ($PathArg) {
        if (-not (Test-Path -LiteralPath $PathArg -PathType Leaf)) {
            throw "Candidate binary not found: $PathArg"
        }
        return (Resolve-Path -LiteralPath $PathArg).Path
    }
    $targetRoot = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path (Split-Path -Parent $PSScriptRoot) 'target' }
    $guess = Join-Path $targetRoot 'release\mediadiff.exe'
    if (-not (Test-Path -LiteralPath $guess -PathType Leaf)) {
        throw "Candidate binary not found at '$guess'. Pass -Candidate <path-to-mediadiff.exe>."
    }
    return $guess
}

function Resolve-BaselineExe([string]$Spec, [string]$WorkRoot) {
    if (Test-Path -LiteralPath $Spec -PathType Leaf) {
        return (Resolve-Path -LiteralPath $Spec).Path
    }
    if ($Spec -notmatch '^v\d+\.\d+\.\d+$') {
        throw "Baseline must be an existing .exe path or a release tag like 'v1.1.0' (got '$Spec')."
    }
    $ver = $Spec.Substring(1)
    $stage = Join-Path $WorkRoot "baseline-$Spec"
    $exe = Join-Path $stage "mediadiff-$ver-x86_64-pc-windows-msvc\mediadiff.exe"
    if (Test-Path -LiteralPath $exe -PathType Leaf) {
        return $exe
    }
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    $zipName = "mediadiff-$ver-x86_64-pc-windows-msvc.zip"
    $zipPath = Join-Path $stage $zipName
    $sumsPath = Join-Path $stage "SHA256SUMS.txt"
    $baseUrl = "https://github.com/Guilherme-Weber/mediadiff/releases/download/$Spec"

    Write-Host "Downloading baseline $Spec from GitHub Releases..."
    Invoke-WebRequest -Uri "$baseUrl/SHA256SUMS.txt" -OutFile $sumsPath
    Invoke-WebRequest -Uri "$baseUrl/$zipName" -OutFile $zipPath

    $expected = (Get-Content -LiteralPath $sumsPath | Where-Object { $_ -match [regex]::Escape($zipName) } | Select-Object -First 1)
    if (-not $expected -or ($expected -notmatch '^([0-9a-fA-F]{64})\s+')) {
        throw "Could not find SHA-256 entry for $zipName in SHA256SUMS.txt"
    }
    $wantHash = $Matches[1].ToLowerInvariant()
    $gotHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($gotHash -ne $wantHash) {
        throw "SHA-256 mismatch for $zipName (expected $wantHash, got $gotHash)"
    }
    Expand-Archive -LiteralPath $zipPath -DestinationPath $stage -Force
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw "Extracted baseline archive missing expected binary: $exe"
    }
    return $exe
}

function Invoke-ScanRun([string]$Label, [string]$Exe, [string]$Corpus, [string]$RunDir, [string]$ModelPath, [string[]]$Extra) {
    New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
    $cache = Join-Path $RunDir "cache.sqlite"
    $json = Join-Path $RunDir "report.json"
    $stdoutLog = Join-Path $RunDir "stdout.log"
    $stderrLog = Join-Path $RunDir "stderr.log"

    $argsList = @('scan', $Corpus, '--cache', $cache, '--json', $json)
    if ($ModelPath) {
        $argsList += @('--model', $ModelPath)
    }
    if ($Extra.Count -gt 0) {
        $argsList += $Extra
    }

    Write-Host "Running $Label ($Exe)..."
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -FilePath $Exe -ArgumentList $argsList -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
    $sw.Stop()
    if ($proc.ExitCode -ne 0) {
        $errTail = (Get-Content -LiteralPath $stderrLog -ErrorAction SilentlyContinue | Select-Object -Last 20) -join "`n"
        throw "$Label exited with code $($proc.ExitCode):`n$errTail"
    }
    $report = Get-Content -Raw -LiteralPath $json | ConvertFrom-Json -Depth 100
    return [pscustomobject]@{
        Label    = $Label
        Exe      = $Exe
        Seconds  = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        Report   = $report
        JsonPath = $json
    }
}

function Get-GreenGroupKeys($Report) {
    $set = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    if ($null -eq $Report.green_groups) {
        return $set
    }
    foreach ($g in $Report.green_groups) {
        $paths = @()
        foreach ($c in $g.copies) {
            foreach ($p in $c.paths) {
                $paths += $p.ToLowerInvariant()
            }
        }
        $key = ($paths | Sort-Object) -join '|'
        if ($key) { [void]$set.Add($key) }
    }
    return $set
}

if (-not (Test-Path -LiteralPath $CorpusDir -PathType Container)) {
    throw "CorpusDir not found: $CorpusDir"
}
$corpusAbs = (Resolve-Path -LiteralPath $CorpusDir).Path

if (-not $OutDir) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $OutDir = Join-Path ([System.IO.Path]::GetTempPath()) "mediadiff-regression-$stamp"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$baseExe = Resolve-BaselineExe -Spec $Baseline -WorkRoot $OutDir
$candExe = Resolve-CandidateExe -PathArg $Candidate

$baseRun = Invoke-ScanRun -Label "baseline" -Exe $baseExe -Corpus $corpusAbs `
    -RunDir (Join-Path $OutDir "baseline") -ModelPath $Model -Extra $ExtraArgs
$candRun = Invoke-ScanRun -Label "candidate" -Exe $candExe -Corpus $corpusAbs `
    -RunDir (Join-Path $OutDir "candidate") -ModelPath $Model -Extra $ExtraArgs

$baseGreen = Get-GreenGroupKeys $baseRun.Report
$candGreen = Get-GreenGroupKeys $candRun.Report

$addedGreen = @($candGreen | Where-Object { -not $baseGreen.Contains($_) })
$removedGreen = @($baseGreen | Where-Object { -not $candGreen.Contains($_) })

$bGreenCount = if ($baseRun.Report.green_groups) { @($baseRun.Report.green_groups).Count } else { 0 }
$cGreenCount = if ($candRun.Report.green_groups) { @($candRun.Report.green_groups).Count } else { 0 }
$bYellowCount = if ($baseRun.Report.yellow_alerts) { @($baseRun.Report.yellow_alerts).Count } else { 0 }
$cYellowCount = if ($candRun.Report.yellow_alerts) { @($candRun.Report.yellow_alerts).Count } else { 0 }

$md = @"
# mediadiff CLI Regression Report

- Corpus: ``$corpusAbs``
- Baseline: ``$baseExe``
- Candidate: ``$candExe``

| Metric | Baseline | Candidate | Delta |
| --- | ---: | ---: | ---: |
| Wall time (s) | $($baseRun.Seconds) | $($candRun.Seconds) | $([math]::Round($candRun.Seconds - $baseRun.Seconds, 2)) |
| Green groups | $bGreenCount | $cGreenCount | $($cGreenCount - $bGreenCount) |
| Yellow alerts | $bYellowCount | $cYellowCount | $($cYellowCount - $bYellowCount) |
| Added green groups | — | $($addedGreen.Count) | — |
| Removed green groups | — | $($removedGreen.Count) | — |
"@

$reportPath = Join-Path $OutDir "regression-report.md"
Set-Content -LiteralPath $reportPath -Value $md -Encoding utf8
Write-Host ""
Write-Host $md
Write-Host "Saved report: $reportPath"

if ($FailOnGreenDiff -and ($addedGreen.Count -gt 0 -or $removedGreen.Count -gt 0)) {
    throw "Green group set diverged (+$($addedGreen.Count) / -$($removedGreen.Count))."
}
