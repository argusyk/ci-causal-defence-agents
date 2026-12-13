# Starts the D3 final-run scheduler detached from any terminal, IDE or Claude session: the process is created by
# Windows (WMI Win32_Process.Create), so it is not part of the caller's process tree and closing the app or the
# terminal does not stop it. Hidden console window. Safe to run any number of times: a second scheduler exits at
# once while one is running (results/final/scheduler.lock), and finished tasks are never repeated.
# After a reboot or power loss: run this again (or start_final_detached.cmd); interrupted tasks resume from their
# checkpoints. Log: D3_causal_rl/results/final_scheduler_log.txt (appended).
$research = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $research ".venv\Scripts\python.exe"
$cmd = "`"$py`" -E D3_causal_rl/experiments/final_scheduler.py --log D3_causal_rl/results/final_scheduler_log.txt"
# Packages: a process outside the Claude desktop app sees the app's MSIX-redirected user site through
# research/.venv/Lib/site-packages/zz_claude_msix_user_site.pth (see experiments/final_env.py).
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow = [uint16]0}
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd; CurrentDirectory = $research; ProcessStartupInformation = $si }
if ($r.ReturnValue -ne 0) { Write-Error "start failed, WMI return value $($r.ReturnValue)"; exit 1 }
"D3 final scheduler started detached, pid $($r.ProcessId)"
