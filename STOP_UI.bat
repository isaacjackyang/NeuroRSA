@echo off
setlocal
set "NEURORSA_STOP_PORT=%~1"
if not defined NEURORSA_STOP_PORT set "NEURORSA_STOP_PORT=8088"

powershell.exe -NoProfile -NonInteractive -Command ^
    "$ErrorActionPreference = 'Stop';" ^
    "try {" ^
    "    $port = 0;" ^
    "    if (-not [int]::TryParse($env:NEURORSA_STOP_PORT, [ref]$port) -or $port -lt 1 -or $port -gt 65535) { throw 'Usage: STOP_UI.bat [port]' }" ^
    "    $listeners = @(Get-NetTCPConnection -State Listen | Where-Object { $_.LocalAddress -eq '127.0.0.1' -and $_.LocalPort -eq $port });" ^
    "    if (!$listeners.Count) { Write-Host ('No Studio listener on port ' + $port + '.'); exit 0 }" ^
    "    $owner = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $listeners[0].OwningProcess);" ^
    "    if (!$owner -or $owner.CommandLine -notmatch '(?:^|\s)-m\s+neurorsa\.cli\s+studio(?:\s|$)') { throw ('Port ' + $port + ' is owned by a different process.') }" ^
    "    $api = 'http://127.0.0.1:' + $port + '/studio/api';" ^
    "    $session = Invoke-RestMethod ($api + '/session') -TimeoutSec 15;" ^
    "    if ($null -eq $session.prime_count) { throw 'The listener did not identify itself as NeuroRSA Studio.' }" ^
    "    if ($session.active_run -or $session.active_adaptive -or $session.active_exports) { throw 'Studio has active work. Pause or finish the job and let any save or export complete first.' }" ^
    "    if (!$session.PSObject.Properties['active_exports'] -and $session.capabilities -contains 'adaptive_export') {" ^
    "        $studies = (Invoke-RestMethod ($api + '/adaptive') -TimeoutSec 15).studies;" ^
    "        foreach ($study in $studies) {" ^
    "            $detail = Invoke-RestMethod ($api + '/adaptive/' + [uri]::EscapeDataString($study.id)) -TimeoutSec 15;" ^
    "            if ($null -ne $detail.manual_export_percent) { throw 'Studio is exporting a model. Wait for the export to finish first.' }" ^
    "        }" ^
    "    }" ^
    "    $process = Get-Process -Id $owner.ProcessId;" ^
    "    $current = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $owner.ProcessId);" ^
    "    if (!$current -or $current.CreationDate -ne $owner.CreationDate) { throw 'The Studio process changed. Run STOP_UI.bat again.' }" ^
    "    Stop-Process -InputObject $process;" ^
    "    if (!$process.WaitForExit(5000)) { throw 'Timed out waiting for Studio to exit.' }" ^
    "    Write-Host ('NeuroRSA Studio stopped on port ' + $port + '.');" ^
    "} catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }"
exit /b %errorlevel%
