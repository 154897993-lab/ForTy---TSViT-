param(
  [Parameter(Mandatory=$true)][string]$RunId,
  [string]$Key = 'C:\Users\lenovo\.ssh\ken-spot-key.pem',
  [string]$Target = 'ubuntu@3.35.135.220',
  [int]$SleepSeconds = 25
)
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run id' }
$scriptDir = $PSScriptRoot
$L = Split-Path $scriptDir -Parent
$local = Join-Path $L ('runs\' + $RunId)
New-Item -ItemType Directory -Force -Path $local | Out-Null
$log = Join-Path $local 'pull_loop.log'
function Log([string]$msg) {
  $line = ('{0} {1}' -f (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'), $msg)
  Add-Content -LiteralPath $log -Value $line -Encoding UTF8
  Write-Output $line
}
$remote = "/opt/dlami/nvme/p012_00109/runs/$RunId"
$opts = @('-i',$Key,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2')
$py = 'D:\Anaconda\envs\chong-paper1\python.exe'
Log "puller_start run_id=$RunId local=$local"
while ($true) {
  $listScript = "/opt/dlami/nvme/p012_00109/src/list_ready.sh"
  $items = & ssh @opts $Target "bash $listScript $RunId" 2>>$log
  if ($LASTEXITCODE) { Log 'ssh_unavailable'; Start-Sleep -Seconds 3; continue }
  foreach ($line in $items) {
    if ($line -cnotmatch '^([A-Za-z0-9_-]+) ([a-f0-9]{64})$') { continue }
    $seq = $Matches[1]; $hash = $Matches[2]
    $dst = Join-Path $local ($seq + '.tar.gz')
    if (!(Test-Path -LiteralPath $dst)) {
      $part = $dst + '.part'
      & scp @opts -q "${Target}:$remote/outbox/$seq.tar.gz" $part 2>>$log
      if ($LASTEXITCODE) { Log "scp_retry $seq"; Start-Sleep -Seconds 2; continue }
      $got = (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash.ToLower()
      if ($got -ne $hash) { Log "hash_mismatch $seq got=$got"; Remove-Item -LiteralPath $part -Force; continue }
      Move-Item -LiteralPath $part -Destination $dst -ErrorAction Stop
    }
    $got2 = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLower()
    if ($got2 -ne $hash) { Log "conflict $seq"; continue }
    $verifyOut = & $py (Join-Path $scriptDir 'verify_packet.py') --packet $dst --run-dir $local --seq $seq 2>&1
    if ($LASTEXITCODE) { Log "verify_failed $seq $($verifyOut -join ' | ')"; Start-Sleep -Seconds 2; continue }
    Log "verified $seq $($verifyOut -join ' ')"
    & ssh @opts $Target "cd $remote && cp outbox/$seq.ready ack/$seq.tmp && mv ack/$seq.tmp ack/$seq" 2>>$log
    if ($LASTEXITCODE) { Log "ack_retry $seq" } else { Log "acked $seq" }
  }
  Start-Sleep -Seconds $SleepSeconds
}

