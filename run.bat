
@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo       AquaSentinel AI - Launcher
echo ========================================

where python >nul 2>&1
if errorlevel 1 (
    echo ERREUR : Python est introuvable.
    echo Installe Python 3.10 ou plus recent.
    pause
    exit /b 1
)

python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 (
    echo ERREUR : Python 3.10 minimum est requis.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creation de l'environnement virtuel...
    python -m venv .venv
    if errorlevel 1 goto error
)

echo Activation de l'environnement...
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto error

if not exist ".venv\app-deps-installed" (
    echo Installation des dependances...
    python -m pip install --upgrade pip
    if errorlevel 1 goto error

    python -m pip install -r requirements-app.txt
    if errorlevel 1 goto error

    echo installed> ".venv\app-deps-installed"
)

echo Verification technique...
python scripts\smoke_test.py
if errorlevel 1 goto error

echo Demarrage de AquaSentinel AI...
python -m streamlit run app\main.py
if errorlevel 1 goto error

goto end

:error
echo.
echo Une erreur est survenue.
echo Lis le message ci-dessus pour identifier le probleme.
pause
exit /b 1

:end
pause
