@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PYEXE="
py -3.12 -c "import sys" >nul 2>&1 && set "PYEXE=py -3.12"
if not defined PYEXE python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1 && set "PYEXE=python"
if not defined PYEXE (
  echo [DSS] Khong tim thay Python 3.12. Cai Python 3.12 64-bit tu https://www.python.org/downloads/ roi chay lai file nay.
  goto :fail
)

if not exist ".venv\Scripts\python.exe" (
  echo [DSS] Tao moi truong Python .venv ...
  %PYEXE% -m venv .venv || goto :fail
)
echo [DSS] Cai thu vien, can Internet, lan dau mat khoang 5-15 phut ...
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu || goto :fail
echo [DSS] Kiem tra co so du lieu ...
".venv\Scripts\python.exe" -m app.db.migrate || goto :fail

echo.
echo [DSS] Cai dat xong. Chay ChayStreamlit.bat hoac ChayReact.bat de mo giao dien.
pause
exit /b 0

:fail
echo.
echo [DSS] Cai dat chua xong, xem thong bao loi phia tren.
pause
exit /b 1
