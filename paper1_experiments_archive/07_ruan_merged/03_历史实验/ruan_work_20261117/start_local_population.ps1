$localProject = 'D:\codex工作区\森林\ruan_work_20261117'
$localArchive = 'G:\第一篇论文\19_本地正式冻结_20261117'
if (-not (Test-Path -LiteralPath (Join-Path $localArchive 'pilot_independent_verification.json'))) { throw 'Pilot independent verification has not passed' }
$pidPath = Join-Path $localArchive 'local_scan.pid'
if (Test-Path -LiteralPath $pidPath) {
    $oldPid = [int](Get-Content -LiteralPath $pidPath)
    if (Get-Process -Id $oldPid -ErrorAction SilentlyContinue) { throw 'Scan process already exists; inspect instead of starting another' }
}
Copy-Item -LiteralPath (Join-Path $localProject 'local_population_scan.py') -Destination $localArchive
$localScan = Start-Process -FilePath 'D:\anaconda\python.exe' -ArgumentList @('-I','-B','-X','utf8',('"' + (Join-Path $localProject 'local_population_scan.py') + '"')) -WindowStyle Hidden -WorkingDirectory $localProject -RedirectStandardOutput (Join-Path $localArchive 'full_scan.log') -RedirectStandardError (Join-Path $localArchive 'full_scan.stderr.log') -PassThru
$localScan.Id | Set-Content -LiteralPath $pidPath
@{started_pid=$localScan.Id;output=$localArchive;scope='train+validation only';frozen=$false;uploaded=$false} | ConvertTo-Json
