#requires -Version 7.0
<#
Deploy the finalized main-B retry contract directory.

Safety rules:
  * refuses to overwrite a non-empty remote directory;
  * copies the 10 evaluator sources from the frozen v2 code directory;
  * verifies SHA256SUMS.txt remotely;
  * optionally runs the production preflight and refuses to continue on FAIL.

This script does not train and does not create the training output root.
#>
[CmdletBinding()]
param(
    [string]$StageDir = 'D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\final',
    [string]$RemoteDir = '/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1',
    [string]$Server = 'root@connect.westd.seetacloud.com',
    [int]$Port = 49362,
    [string]$KeyPath = (Join-Path $env:USERPROFILE '.ssh\seetacloud_ed25519'),
    [string]$OldCodeDir = '/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2/code',
    [switch]$AllowEmptyExisting,
    [switch]$SkipCodeCopy,
    [switch]$RunPreflight
)

$ErrorActionPreference = 'Stop'

function Invoke-Ssh {
    param([string]$Command)
    & ssh -i $KeyPath -p $Port $Server $Command
    if ($LASTEXITCODE -ne 0) { throw "ssh failed ($LASTEXITCODE): $Command" }
}

function Invoke-Scp {
    param([string[]]$Sources, [string]$Target)
    & scp -r -i $KeyPath -P $Port @Sources $Target
    if ($LASTEXITCODE -ne 0) { throw "scp failed ($LASTEXITCODE): $Sources -> $Target" }
}

if (-not (Test-Path -LiteralPath (Join-Path $StageDir 'SHA256SUMS.txt'))) {
    throw "StageDir has no SHA256SUMS.txt: $StageDir"
}
if (-not (Test-Path -LiteralPath (Join-Path $StageDir 'DEPLOY_MANIFEST.json'))) {
    throw "StageDir has no DEPLOY_MANIFEST.json: $StageDir"
}

$remoteState = (& ssh -i $KeyPath -p $Port $Server "if [ -e '$RemoteDir' ]; then if [ -z `"`$(find '$RemoteDir' -mindepth 1 -maxdepth 1 -print -quit)`" ]; then echo EMPTY; else echo NONEMPTY; fi; else echo ABSENT; fi").Trim()
if ($LASTEXITCODE -ne 0) { throw 'remote existence check failed' }
Write-Host "Remote state: $remoteState ($RemoteDir)"
if ($remoteState -eq 'NONEMPTY') { throw "Remote directory is not empty; refusing to overwrite: $RemoteDir" }
if ($remoteState -eq 'EMPTY' -and -not $AllowEmptyExisting) { throw "Remote directory exists; use -AllowEmptyExisting only after an explicit decision: $RemoteDir" }

Invoke-Ssh "mkdir -p '$RemoteDir/code'"
if (-not $SkipCodeCopy) {
    Invoke-Ssh "cp -a '$OldCodeDir/.' '$RemoteDir/code/' && rm -rf '$RemoteDir/code/__pycache__'"
    Write-Host "Copied evaluator code from $OldCodeDir"
}

$items = Get-ChildItem -LiteralPath $StageDir -Force
foreach ($item in $items) {
    if ($item.PSIsContainer) {
        Invoke-Scp @($item.FullName) "${Server}:${RemoteDir}/"
    } else {
        Invoke-Scp @($item.FullName) "${Server}:${RemoteDir}/"
    }
}

Invoke-Ssh "cd '$RemoteDir' && sha256sum -c SHA256SUMS.txt"
Write-Host 'Remote SHA256SUMS.txt verification passed.'

if ($RunPreflight) {
    Invoke-Ssh "cd '$RemoteDir' && /root/miniconda3/bin/python preflight_mainB_retry.py --contract-dir '$RemoteDir' --report '$RemoteDir/preflight_report.json'"
    Write-Host "Preflight report: $RemoteDir/preflight_report.json"
}
else {
    Write-Host "Preflight not run. Run manually before training:"
    $preflightCommand = "cd '$RemoteDir' && /root/miniconda3/bin/python preflight_mainB_retry.py --contract-dir '$RemoteDir' --report '$RemoteDir/preflight_report.json'"
    Write-Host ("  ssh -i `"" + $KeyPath + "`" -p " + $Port + " " + $Server + " `"" + $preflightCommand + "`"")
}

Invoke-Ssh "ls -la '$RemoteDir' && echo '--- code ---' && ls -la '$RemoteDir/code'"
