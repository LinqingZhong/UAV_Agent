param(
  [Parameter(Mandatory=$true)][string]$Script,
  [string[]]$CopyDir = @(), [string[]]$CopyTo = @(),
  [string]$Log = 'D:\uav_runs\owl_fetch\owl_last.txt',
  [scriptblock]$After = $null,
  [int]$TimeoutSec = 240,
  # auto  : drone reachable without touching Wi-Fi (a 2nd WLAN adapter on the AP) -> dual; otherwise switch
  # dual  : never touch Wi-Fi (laptop keeps BHI-free on the other adapter, so this session never drops)
  # switch: the original single-adapter flow: connect the AP -> run -> always switch back to BHI-free
  [ValidateSet('auto', 'dual', 'switch')][string]$Mode = 'auto',
  [string]$DroneHost = '192.168.2.20',
  [string]$ApProfile = 'owl3_ap-2fb24e5695e37dc9',
  [string]$HomeProfile = 'BHI-free'
)
# Connect to the drone, optionally scp a directory, upload + run a local bash script, and (switch mode)
# always switch back to BHI-free. One process for the whole round trip so the session survives the flip.
# -After: scriptblock run while still on the AP (PC-side checks against the drone).
# Dual mode setup (once per machine): the 2nd adapter joins the AP (netsh wlan connect name=<AP> interface="Wi-Fi 3"),
# and its interface metric must be HIGHER than the BHI-free adapter's so internet stays on BHI-free:
#   Set-NetIPInterface -InterfaceAlias 'Wi-Fi 3' -AddressFamily IPv4 -InterfaceMetric 120     (admin, persists)
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
$opts = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=NUL', '-o', 'ConnectTimeout=8', '-o', 'LogLevel=ERROR')
$H = "visbot@$DroneHost"
function Show-Wifi { netsh wlan show interfaces | Select-String '^\s*Name|^\s*SSID|^\s*State' | ForEach-Object { $_.Line.Trim() } }
function Ts { Get-Date -Format HH:mm:ss }
function Drone-Reachable { (ping -n 1 -w 1500 $DroneHost | Select-String -Quiet 'TTL=') }
function Route-Hint {
  # Which adapter reaches the drone, and does a default route through the drone AP outrank BHI-free?
  $r = Find-NetRoute -RemoteIPAddress $DroneHost -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($r) { $ip = (Get-NetIPAddress -InterfaceAlias $r.InterfaceAlias -AddressFamily IPv4 -ErrorAction SilentlyContinue | Select-Object -First 1).IPAddress; Write-Output "[$(Ts)] drone via $($r.InterfaceAlias) ($ip)" }
  $defs = Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue | Sort-Object { $_.RouteMetric + $_.InterfaceMetric }
  if ($defs.Count -ge 2 -and $defs[0].NextHop -like '192.168.2.*') {
    $bad = $defs[0].InterfaceAlias
    Write-Output "[$(Ts)] WARNING: default route prefers '$bad' (drone AP, no internet). Fix (admin): Set-NetIPInterface -InterfaceAlias '$bad' -AddressFamily IPv4 -InterfaceMetric 120"
  }
}
$name = [IO.Path]::GetFileNameWithoutExtension($Script)
$sh = [IO.File]::ReadAllText($Script).TrimStart([char]0xFEFF) -replace "`r", ""
$lf = Join-Path $env:TEMP "$name.lf.sh"
[IO.File]::WriteAllText($lf, $sh, (New-Object System.Text.UTF8Encoding $false))
if ($Mode -eq 'auto') { if (Drone-Reachable) { $Mode = 'dual' } else { $Mode = 'switch' } }
$dual = $Mode -eq 'dual'
try {
  if ($dual) {
    Write-Output "[$(Ts)] mode=dual: Wi-Fi untouched"
    Route-Hint
    if (-not (Drone-Reachable)) { throw "drone $DroneHost not reachable on the dual-adapter path" }
  } else {
    Write-Output "[$(Ts)] mode=switch: connect owl AP"
    netsh wlan connect name=$ApProfile | Out-Null
    $ip = $null
    for ($i = 0; $i -lt 25; $i++) { Start-Sleep -Seconds 2; $if = Get-NetIPAddress -InterfaceAlias 'Wi-Fi' -AddressFamily IPv4 -ErrorAction SilentlyContinue | Select-Object -First 1; if ($if -and $if.IPAddress -like '192.168.2.*') { $ip = $if.IPAddress; break } }
    Write-Output "[$(Ts)] ip=$ip"; Show-Wifi
    if (-not $ip) { throw 'no AP address' }
  }
  for ($k = 0; $k -lt $CopyDir.Count; $k++) {
    $src = $CopyDir[$k]; $dst = $CopyTo[$k]
    $full = (Resolve-Path -LiteralPath $src).Path
    $leaf = Split-Path $full -Leaf
    $parent = Split-Path $full -Parent
    Write-Output "[$(Ts)] scp -r $leaf -> ${H}:$dst"
    & ssh @opts $H "mkdir -p $dst" 2>&1
    Push-Location $parent
    try { & scp @opts -r -q $leaf "${H}:$dst" 2>&1 } finally { Pop-Location }
  }
  & scp @opts $lf "${H}:/tmp/$name.lf.sh" 2>&1
  Write-Output "[$(Ts)] run $name.lf.sh on drone"
  # Bound the remote run: a hung script must never leave the laptop stuck on the drone AP (no internet).
  & ssh @opts -o ServerAliveInterval=10 -o ServerAliveCountMax=3 $H "timeout --signal=TERM --kill-after=10 $TimeoutSec bash /tmp/$name.lf.sh 2>&1; echo remote exit=$?" 2>&1 | Tee-Object -FilePath $Log
  if ($After) { Write-Output "[$(Ts)] -After (PC side, still on AP)"; & $After }
}
catch { Write-Output "FAILED: $_" }
finally {
  if ($dual) { Write-Output "[$(Ts)] dual mode: Wi-Fi untouched" }
  else {
    Write-Output "[$(Ts)] back to $HomeProfile"
    netsh wlan connect name=$HomeProfile | Out-Null
    for ($i = 0; $i -lt 30; $i++) { Start-Sleep -Seconds 2; if ((netsh wlan show interfaces | Select-String "^\s*SSID\s*:\s*$HomeProfile")) { break } }
  }
  Show-Wifi
}