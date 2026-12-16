@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
if exist "runtime\python.exe" (
  "runtime\python.exe" launcher.py --offline %*
  if errorlevel 1 goto failed
  exit /b 0
)
if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" (
  echo This release supports Windows x64 only.
  goto failed
)
if not exist ".realai" mkdir ".realai"
if not exist ".realai\uv.exe" (
  echo Downloading verified uv runtime manager...
  powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $p=Join-Path (Get-Location) '.realai\uv.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.8.24/uv-x86_64-pc-windows-msvc.zip' -OutFile $p; if ((Get-FileHash $p -Algorithm SHA256).Hash.ToLowerInvariant() -ne '5055be7909a844f703c54e8846d14ab676c34be6ea0d969ee74c5747feaedda0') { throw 'uv checksum mismatch' }; Expand-Archive -Path $p -DestinationPath '.realai' -Force; Remove-Item $p"
  if errorlevel 1 goto failed
)
set "UV_PYTHON_INSTALL_DIR=%CD%\.realai\python"
set "UV_CACHE_DIR=%CD%\.realai\cache"
set "UV_NO_PROGRESS=1"
if not exist ".realai\installed-v1" (
  echo Installing Python and CPU packages. This can take several minutes.
  ".realai\uv.exe" venv --clear --python 3.12 --managed-python ".realai\venv"
  if errorlevel 1 goto failed
  ".realai\uv.exe" pip install --python ".realai\venv\Scripts\python.exe" torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 goto failed
  ".realai\uv.exe" pip install --python ".realai\venv\Scripts\python.exe" -r requirements.txt
  if errorlevel 1 goto failed
  echo 1>".realai\installed-v1"
)
".realai\venv\Scripts\python.exe" launcher.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo Real or AI could not start. Check the message above, internet connection and free disk space.
echo If the installation folder was moved, delete only the .realai\installed-v1 marker and try again.
pause
exit /b 1
