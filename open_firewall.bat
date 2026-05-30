@echo off
chcp 65001 >nul
echo ============================================
echo  Разрешить доступ к МУИВ с других устройств
echo  (нужны права администратора)
echo ============================================
echo.

net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Запуск от имени администратора...
    powershell -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set PORT=8080
if not "%1"=="" set PORT=%1

netsh advfirewall firewall delete rule name="MUIV Web %PORT%" >nul 2>&1
netsh advfirewall firewall add rule name="MUIV Web %PORT%" dir=in action=allow protocol=TCP localport=%PORT% profile=any enable=yes

if %errorlevel% equ 0 (
    echo [OK] Порт %PORT% открыт в брандмауэре Windows.
    echo.
    echo С другого устройства в той же Wi-Fi откройте:
    for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4"') do echo   http://%%a:%PORT%
) else (
    echo [ОШИБКА] Не удалось добавить правило.
)

echo.
pause
