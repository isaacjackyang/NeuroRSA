@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "NEURORSA_STUDIO_URL=http://127.0.0.1:8088/"
set "NEURORSA_STUDIO_PYTHON=.venv\Scripts\python.exe"

rem Reuse the existing Studio instance if it is already listening.
powershell.exe -NoProfile -NonInteractive -Command ^
    "try { $session = Invoke-RestMethod ($env:NEURORSA_STUDIO_URL + 'studio/api/session') -TimeoutSec 1 -ErrorAction Stop; if ($null -ne $session.prime_count) { exit 0 } } catch {}; exit 1"
if not errorlevel 1 (
    start "" "%NEURORSA_STUDIO_URL%"
    popd
    exit /b 0
)

rem Prefer the CUDA environment when it can see a GPU.
if exist ".venv-cuda\Scripts\python.exe" (
    ".venv-cuda\Scripts\python.exe" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
    if not errorlevel 1 set "NEURORSA_STUDIO_PYTHON=.venv-cuda\Scripts\python.exe"
)

if not exist "%NEURORSA_STUDIO_PYTHON%" (
    echo Python virtual environment not found. Follow the setup steps in README.md.
    pause
    popd
    exit /b 1
)

rem Open the browser once Studio responds; keep the server in this console.
start "" /b powershell.exe -NoProfile -NonInteractive -Command ^
    "for ($i = 0; $i -lt 60; $i++) { try { $session = Invoke-RestMethod ($env:NEURORSA_STUDIO_URL + 'studio/api/session') -TimeoutSec 1 -ErrorAction Stop; if ($null -ne $session.prime_count) { Start-Process $env:NEURORSA_STUDIO_URL; break } } catch {}; Start-Sleep -Milliseconds 250 }"

echo Starting NeuroRSA Studio at %NEURORSA_STUDIO_URL%
echo Press Ctrl+C in this window to stop Studio.
"%NEURORSA_STUDIO_PYTHON%" -m neurorsa.cli studio
set "NEURORSA_STUDIO_EXIT=%errorlevel%"
if not "%NEURORSA_STUDIO_EXIT%"=="0" pause
popd
exit /b %NEURORSA_STUDIO_EXIT%
