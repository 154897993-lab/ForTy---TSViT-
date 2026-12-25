param([switch]$Once)
# Step3 160k GPU-A pipeline monitor.
# Polls every 2 min; EXITS on the first anomaly (driver dead / failed / stopped /
# stop flag / low RAM / low disk / error lines) or key milestone (fastcheck result,
# handoff, gate report, pipeline complete). Exiting raises a Claude notification.
# Restart this script after handling each event.
$ErrorActionPreference = "Stop"

$key        = "$env:USERPROFILE\.ssh\forest-key.pem"
$remote     = "ubuntu@184.73.81.241"
$pollSec    = 120
$maxSshFail = 10   # tolerate ~20 min transient sshd/KEX outages before alerting

$remoteCmd = @'
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
echo "SNAP_TS=$(date -u +%FT%TZ)"
DPID=$(cat "$W/pipeline/driver.pid" 2>/dev/null || echo 0)
echo "DRIVER_PID=$DPID"
if [ -n "$DPID" ] && [ "$DPID" != "0" ] && kill -0 "$DPID" 2>/dev/null && ps -p "$DPID" -o args= 2>/dev/null | grep -q "run_pipeline_gaohui.sh"; then
  echo "DRIVER_ALIVE=1"
else
  echo "DRIVER_ALIVE=0"
fi
if [ -f "$W/pipeline/PIPELINE_COMPLETE" ]; then echo "COMPLETE=1"; else echo "COMPLETE=0"; fi
"$PY" - "$W/pipeline/PIPELINE_STATUS.json" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    d = {}
print("STATE=%s" % d.get("state", ""))
print("STAGE=%s" % d.get("stage", ""))
print("PHASE=%s" % d.get("phase", ""))
print("DETAIL=%s" % str(d.get("detail", "")).replace("\n", " "))
PYEOF
echo "STOP_FLAGS=$(ls $W/pipeline/FASTCHECK_STOP_* 2>/dev/null | xargs -r -n1 basename | paste -sd, -)"
echo "WARN_FLAGS=$(ls $W/pipeline/FASTCHECK_WARN_* 2>/dev/null | xargs -r -n1 basename | paste -sd, -)"
echo "FAILED_FLAGS=$(ls $W/pipeline/FASTCHECK_FAILED_* 2>/dev/null | xargs -r -n1 basename | paste -sd, -)"
echo "FASTCHECKS=$(ls $W/fastcheck/*.json 2>/dev/null | xargs -r -n1 basename | paste -sd, -)"
echo "HANDOFFS=$(ls $W/handoff/*_handoff.json 2>/dev/null | xargs -r -n1 basename | paste -sd, -)"
echo "GATES=$(ls $W/pipeline/reports/*gate*.json 2>/dev/null | xargs -r -n1 basename | paste -sd, -)"
ERRCOUNT=$(grep -hcE "PIPELINE ERROR|training FAILED|eval FAILED|Traceback|CUDA out of memory|Killed" "$W/logs/pipeline.log" "$W/logs/pipeline_v15.log" 2>/dev/null | awk '{s+=$1} END{print s+0}')
echo "ERRCOUNT=${ERRCOUNT:-0}"
echo "MEM_AVAIL_MB=$(free -m | awk '/^Mem:/{print $7}')"
echo "DISK_AVAIL_KB=$(df --output=avail -k / | tail -1 | tr -d ' ')"
LASTLOG=$(ls -t $W/logs/*.log 2>/dev/null | grep -v -E "pipeline.log|eval|fastcheck" | head -1)
echo "CURRENT_LOG=$LASTLOG"
echo "LAST_TRAIN_LINE=$(tail -1 "$LASTLOG" 2>/dev/null | cut -c1-220)"
echo "END_SNAPSHOT=1"
'@

function Get-Snapshot {
    $out = & ssh -i $key -o BatchMode=yes -o ConnectTimeout=15 $remote $remoteCmd 2>&1
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "ssh exit code $code" }
    $h = @{}
    foreach ($line in $out) {
        $s = [string]$line
        $i = $s.IndexOf("=")
        if ($i -gt 0) { $h[$s.Substring(0, $i)] = $s.Substring($i + 1) }
    }
    if (-not $h.ContainsKey("END_SNAPSHOT")) { throw "incomplete snapshot" }
    return $h
}

function To-Set([string]$csv) {
    $set = @{}
    foreach ($x in ($csv -split ",")) { if ($x) { $set[$x] = $true } }
    return $set
}

function New-Items([hashtable]$seen, [string]$csv) {
    $res = @()
    foreach ($x in ($csv -split ",")) {
        if ($x -and -not $seen.ContainsKey($x)) { $res += $x }
    }
    return $res
}

function Emit-Event([string]$kind, [string]$reason, [hashtable]$s) {
    Write-Output "[EVENT] $kind"
    Write-Output "[REASON] $reason"
    Write-Output "[RESTART_HINT] restart scripts/monitor_step3_pipeline.ps1 after handling"
    Write-Output "[SNAPSHOT]"
    foreach ($k in ($s.Keys | Sort-Object)) { Write-Output ("  {0}={1}" -f $k, $s[$k]) }
    exit 0
}

Write-Output "[START] $(Get-Date -Format o) poll=${pollSec}s remote=$remote"
$first = $true
$sshFail = 0
$seenFast = @{}
$seenHand = @{}
$seenGate = @{}
$errBase = 0

while ($true) {
    try {
        $s = Get-Snapshot
        $sshFail = 0
    } catch {
        $sshFail++
        Write-Output "[WARN] $(Get-Date -Format o) ssh failure $sshFail/$maxSshFail : $($_.Exception.Message)"
        if ($sshFail -ge $maxSshFail) {
            Write-Output "[EVENT] REMOTE_UNREACHABLE"
            Write-Output "[REASON] $sshFail consecutive SSH failures"
            exit 0
        }
        Start-Sleep -Seconds $pollSec
        continue
    }

    if ($Once) {
        Write-Output "[ONCE] $(Get-Date -Format o)"
        foreach ($k in ($s.Keys | Sort-Object)) { Write-Output ("  {0}={1}" -f $k, $s[$k]) }
        exit 0
    }

    if ($first) {
        $seenFast = To-Set ($s["FASTCHECKS"])
        $seenHand = To-Set ($s["HANDOFFS"])
        $seenGate = To-Set ($s["GATES"])
        $errBase = 0
        [void][int]::TryParse($s["ERRCOUNT"], [ref]$errBase)
        Write-Output ("[BASELINE] {0} stage={1} phase={2} state={3} driver_alive={4} complete={5} errcount={6} fastcheck=[{7}] handoff=[{8}] gate=[{9}]" -f `
            $s["SNAP_TS"], $s["STAGE"], $s["PHASE"], $s["STATE"], $s["DRIVER_ALIVE"], $s["COMPLETE"], $errBase,
            $s["FASTCHECKS"], $s["HANDOFFS"], $s["GATES"])
        $first = $false

        if ($s["STOP_FLAGS"]) { Emit-Event "FASTCHECK_STOP" ("stop flag present at baseline: " + $s["STOP_FLAGS"]) $s }
        $state0 = [string]$s["STATE"]
        if ($state0 -in @("failed", "stopped")) { Emit-Event ("PIPELINE_STATE_" + $state0.ToUpper()) "state at baseline" $s }
        if ($s["COMPLETE"] -eq "0" -and $s["DRIVER_ALIVE"] -eq "0") { Emit-Event "DRIVER_DEAD" "driver not alive and pipeline not complete (baseline)" $s }
        Start-Sleep -Seconds $pollSec
        continue
    }

    if ($s["COMPLETE"] -eq "1") { Emit-Event "PIPELINE_COMPLETE" "all 7 stages complete" $s }
    if ($s["STOP_FLAGS"]) { Emit-Event "FASTCHECK_STOP" ("stop flag: " + $s["STOP_FLAGS"]) $s }
    if ($s["WARN_FLAGS"]) { Emit-Event "FASTCHECK_WARN" ("report-only warning: " + $s["WARN_FLAGS"]) $s }
    if ($s["FAILED_FLAGS"]) { Emit-Event "FASTCHECK_FAILED" ("fastcheck failure flag: " + $s["FAILED_FLAGS"]) $s }
    $state = [string]$s["STATE"]
    if ($state -in @("failed", "stopped")) { Emit-Event ("PIPELINE_STATE_" + $state.ToUpper()) ("driver state " + $state + " detail=" + $s["DETAIL"]) $s }
    if ($s["DRIVER_ALIVE"] -eq "0") { Emit-Event "DRIVER_DEAD" "driver not alive and pipeline not complete" $s }

    $mem = 0; [void][int]::TryParse($s["MEM_AVAIL_MB"], [ref]$mem)
    $disk = 0L; [void][long]::TryParse($s["DISK_AVAIL_KB"], [ref]$disk)
    if ($mem -gt 0 -and $mem -lt 500) { Emit-Event "MEMORY_LOW" ("available RAM $mem MB < 500 MB") $s }
    if ($disk -gt 0 -and $disk -lt 3000000) { Emit-Event "DISK_LOW" ("root available $disk KB < 3 GB") $s }

    $errNow = 0; [void][int]::TryParse($s["ERRCOUNT"], [ref]$errNow)
    if ($errNow -gt $errBase) { Emit-Event "ERROR_LINES" ("error-pattern lines increased $errBase -> $errNow") $s }

    $newFast = @(New-Items $seenFast $s["FASTCHECKS"])
    $newHand = @(New-Items $seenHand $s["HANDOFFS"])
    $newGate = @(New-Items $seenGate $s["GATES"])
    if ($newFast.Count -gt 0) {
        foreach ($x in $newFast) { $seenFast[$x] = $true }
        Emit-Event "FASTCHECK_RESULT" ("new fastcheck: " + ($newFast -join ", ")) $s
    }
    if ($newHand.Count -gt 0) {
        foreach ($x in $newHand) { $seenHand[$x] = $true }
        Emit-Event "HANDOFF_READY" ("new handoff: " + ($newHand -join ", ")) $s
    }
    if ($newGate.Count -gt 0) {
        foreach ($x in $newGate) { $seenGate[$x] = $true }
        Emit-Event "GATE_REPORT" ("new gate report: " + ($newGate -join ", ")) $s
    }

    Write-Output ("[OK] {0} stage={1} phase={2} state={3} driver={4} mem={5}MB disk={6}KB" -f `
        $s["SNAP_TS"], $s["STAGE"], $s["PHASE"], $s["STATE"], $s["DRIVER_ALIVE"], $mem, $disk)
    Start-Sleep -Seconds $pollSec
}
