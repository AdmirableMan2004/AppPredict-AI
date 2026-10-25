@echo off
title AppPredict AI - Servidor Local
echo ====================================================
echo          Iniciando AppPredict AI - Fast Setup
echo ====================================================
echo.

:: 1. Verificar si existe Python en la máquina del compañero
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] No se encontro Python instalado o no esta en el PATH.
    echo Por favor instala Python 3.10 o superior y marca la casilla "Add Python to PATH".
    pause
    exit /b
)

:: 2. Crear entorno virtual si no existe
if not exist venv (
    echo [1/3] Creando entorno virtual 'venv'...
    python -m venv venv
    echo [2/3] Instalando dependencias (esto tardara solo unos minutos)...
    call .\venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .\venv\Scripts\activate.bat
)

:: 3. Lanzar navegador y levantar servidor
echo [3/3] Abriendo navegador y ejecutando servidor FastAPI...
start http://127.0.0.1:8000
python -m uvicorn app.main:app --reload

pause