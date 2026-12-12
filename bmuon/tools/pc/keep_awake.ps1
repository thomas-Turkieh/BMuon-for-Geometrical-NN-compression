# Keeps the Windows PC out of idle sleep (modern standby) while the night guard runs: a sleeping PC
# freezes night_guard.sh, so lost ranks are not restarted. The display may still turn off. Closing the
# lid still puts the PC to sleep. Stops by itself (and releases the request) when no night_guard.sh
# process is left, checked every 5 min. Start it detached, e.g.
#   Invoke-CimMethod Win32_Process Create @{CommandLine='powershell -NoProfile -WindowStyle Hidden -File <repo>\bmuon\tools\pc\keep_awake.ps1'}
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$k = Add-Type -MemberDefinition $sig -Name Power -Namespace KeepAwake -PassThru
$ES_CONTINUOUS = [uint32]2147483648      # 0x80000000
$ES_SYSTEM_REQUIRED = [uint32]1          # 0x00000001
while ($true) {
  [void]$k::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
  Start-Sleep -Seconds 300
  $g = Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -like '*night_guard.sh*' }
  if (-not $g) { break }
}
[void]$k::SetThreadExecutionState($ES_CONTINUOUS)
