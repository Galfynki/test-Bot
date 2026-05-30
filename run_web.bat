@echo off
chcp 65001 >nul
cd /d "%~dp0"

set HOST=0.0.0.0
set PORT=8080
set DEBUG=false

echo.
echo Запуск веб-сервера МУИВ...
echo Если с телефона не открывается — запустите open_firewall.bat от администратора.
echo.

py -3 web_app.py
pause
