param(
  [ValidateSet("start","resume","pull","collect","selftest")][string]$Mode="selftest",
  [ValidateSet("VA")][string]$SingleHost,
  [string]$VA="ubuntu@54.236.11.198",
  [string]$Seoul="ubuntu@3.35.135.220",
  [string]$VaKey="$HOME\.ssh\forest-key.pem",
  [string]$SeoulKey="$HOME\.ssh\ken-spot-key.pem"
)
$ErrorActionPreference="Stop"
$base=Split-Path $PSScriptRoot -Parent
$py="D:\Anaconda\envs\chong-paper1\python.exe"
$entry=Join-Path $PSScriptRoot "independent_grid_val.py"
$work=Join-Path $base 'iv100_8c61a4dd'
$dir="/opt/dlami/nvme/p012_stageB_prep/iv100_8c61a4dd"
$routes=@(
 @{name='va';address=$VA;key=$VaKey;python='/opt/dlami/nvme/p012_venv/bin/python'},
 @{name='seoul';address=$Seoul;key=$SeoulKey;python='/opt/dlami/nvme/p012_00109/venv/bin/python'}
)
$single=($SingleHost -eq 'VA')
if ($single) {
    # One deployment, two logical output namespaces. Never use the retired address.
    $dir += '_single_va'
    $work += '_single_va'
    $routes[1]=@{name='seoul';address=$VA;key=$VaKey;python=$routes[0].python}
    $servers=@(@{name='both';address=$VA;key=$VaKey;python=$routes[0].python})
} else {
    $servers=$routes
}
$points=Import-Csv -LiteralPath (Join-Path $base 'independent_grid_val_manifest.csv')
$owners=@{}
foreach ($row in $points) {
    if ($owners.ContainsKey($row.patch_id)) { throw 'Duplicate locked patch' }
    $owners[$row.patch_id]=$row.node
}
function Test-GridRouting {
    $groups=@($points | Group-Object node)
    if ($groups.Count -ne 2 -or $owners.Count -ne 100 -or ($routes.name -join ',') -ne 'va,seoul') { throw 'Invalid node plan' }
    foreach ($route in $routes) {
        if (@($points | Where-Object { $_.node -eq $route.name }).Count -ne 50) { throw 'Wrong logical quota' }
        if ($single -and ($route.address -ne $VA -or $route.key -ne $VaKey -or $route.python -ne $servers[0].python)) { throw 'VA routing mismatch' }
    }
    if ($single -and ($servers.Count -ne 1 -or $servers[0].name -ne 'both')) { throw 'Duplicate deployment' }
    if (!$single -and $servers.Count -ne 2) { throw 'Dual deployment mismatch' }
    Write-Output "Routing PASS: $($servers.name -join ',') -> va=50 seoul=50"
}
Test-GridRouting
function Invoke-GridLocalCheck {
    $gitBash=Join-Path (Split-Path (Split-Path (Get-Command git.exe).Source -Parent) -Parent) 'bin\bash.exe'
    $workers=@()
    foreach($server in $servers) {
        $output=@(& $gitBash (Join-Path $PSScriptRoot 'run_grid.sh') $server.name $server.python --selftest)
        if ($LASTEXITCODE) { throw 'Offline dispatch failed' }
        $workers+=$output
    }
    if (($workers | Sort-Object) -join ',' -ne 'seoul,va') { throw "Worker mismatch: $workers" }
    Write-Output 'Bash worker dispatch PASS'
    & $py -B $entry --selftest
    if ($LASTEXITCODE) { throw 'Manifest or local checks failed' }
}
if ($Mode -eq 'selftest') { Invoke-GridLocalCheck; return }
if ($Mode -eq 'start') {
    Invoke-GridLocalCheck
    New-Item -ItemType Directory -Path $work -Force | Out-Null
    $tar=Join-Path $work 'bundle.tar.gz'
    if (!(Test-Path -LiteralPath $tar)) {
        & $py -B $entry --bundle $tar
        if ($LASTEXITCODE) { throw 'Bundle build failed' }
    }
    $digest=(Get-FileHash $tar -Algorithm SHA256).Hash.ToLower()
}
if ($Mode -in @('start','resume')) {
    foreach($s in $servers) {
        $node=$s.name
        $opts=@('-i',$s.key,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12')
        $addr=$s.address
        if ($single) {
            # A completed 722-1023 receipt alone does not establish that the 512-721 copies are here.
            $probe="cd /opt/dlami/nvme/p012_stageB_prep/stac && "+'for i in {00000..01023}; do test -s shard_$i.meta.json && test -s shard_$i.jsonl.gz || echo $i; done'
            $missing=@(& ssh @opts $addr $probe)
            if ($LASTEXITCODE) { throw 'VA STAC inventory failed' }
            if ($missing.Count) { throw "VA missing $($missing.Count) STAC pairs. First missing: $($missing | Select-Object -First 10). Complete cache before starting." }
        }
        if ($Mode -eq 'start') {
            & ssh @opts $addr "mountpoint -q /opt/dlami/nvme && test -x $($s.python) && test -d /opt/dlami/nvme/p012_stageB_prep/stac"
            if ($LASTEXITCODE) { throw "Check $node storage" }
            & ssh @opts $addr "mountpoint -q /opt/dlami/nvme && test -x $($s.python) && mkdir -p $dir && cd $dir && (test ! -f locked.sha || grep -qx $digest locked.sha)"
            if ($LASTEXITCODE) { throw "Check $node identity or frozen bundle" }
            & scp @opts -q $tar ($addr+':'+$dir+'/upload.part')
            if ($LASTEXITCODE) { throw "Upload failed $node" }
            & ssh @opts $addr "cd $dir && echo '$digest  upload.part' | sha256sum -c - && tar -xzf upload.part && echo $digest > locked.sha"
            if ($LASTEXITCODE) { throw "Remote checksum $node" }
        }
        $session="iv100_$node"
        & ssh @opts $addr "cd $dir && test ! -e state/STOP.json && (tmux has-session -t $session 2>/dev/null || tmux new-session -d -s $session 'bash run_grid.sh $node $($s.python) >> run.log 2>&1')"
        if ($LASTEXITCODE) { throw "Check $node tmux/Spot" }
    }
}
if ($Mode -ne 'collect') {
    $until=(Get-Date).AddHours(8)
    do {
        $total=0
        foreach($s in $routes) {
            $node=$s.name
            $addr=$s.address
            $dest=Join-Path $work $node
            New-Item -ItemType Directory -Path $dest -Force | Out-Null
            $opts=@('-i',$s.key,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12')
            $list=& ssh @opts $addr ("cd "+$dir+"/"+$node+'/packets 2>/dev/null || exit 0; for f in *.ready; do test -f "$f" && echo "$f" "$(cat "$f")"; done; exit 0')
            if ($LASTEXITCODE) { Write-Warning "Retry $node"; continue }
            foreach($line in $list) {
                if ($line -cnotmatch '^([0-9]+)\.tar\.ready ([0-9a-f]{64})$') { continue }
                $id=$Matches[1];$hash=$Matches[2];$dst=Join-Path $dest "$id.tar.gz"
                if ($owners[$id] -ne $node) { throw "Unexpected point $id in $node" }
                if (!(Test-Path -LiteralPath $dst)) {
                    & scp @opts -q ($addr+':'+$dir+'/'+$node+'/packets/'+$id+'.tar.gz') "$dst.part"
                    if ($LASTEXITCODE) { continue }
                    if ((Get-FileHash "$dst.part").Hash -ne $hash) { throw "Transfer hash $id" }
                    Move-Item -LiteralPath "$dst.part" -Destination $dst
                }
                if ((Get-FileHash $dst).Hash -ne $hash) { throw "Locked packet drift $id" }
                Set-Content -LiteralPath (Join-Path $dest "$id.tar.ready") -Value $hash -Encoding ascii
                $total++
            }
        }
        Write-Output "Verified points $total/100"
        if ($total -eq 100) { break }
        if ((Get-Date) -gt $until) { throw 'Incomplete. Check run.log and missing STAC shards before resume.' }
        Start-Sleep -Seconds 25
    } while ($true)
}
& $py -B $entry --collect $work
if ($LASTEXITCODE) { throw 'Collection incomplete' }
