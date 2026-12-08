@echo off
title Auditor Deportivo Cuantitativo - Servidor Local
color 0A
cd /d "D:\Proyectos\auditor-deportivo"

echo ========================================================
echo   INICIANDO AUDITOR DEPORTIVO CUANTITATIVO (LOCALHOST)
echo ========================================================
echo.

:: 1. Limpiar procesos anteriores colgados en el puerto 8501
taskkill /F /IM streamlit.exe /T >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| find ":8501" ^| find "LISTENING"') do taskkill /F /PID %%a >nul 2>&1

:: 2. Abrir el navegador tras 3 segundos de margen para que arranque el servidor
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8501"

:: 3. Iniciar Streamlit en modo limpio (sin pedir correo ni abrir doble pestana)
python -m streamlit run src\panel_control.py --server.port 8501 --server.headless true --browser.gatherUsageStats false

pause
