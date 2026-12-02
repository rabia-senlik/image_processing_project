@echo off
title Diniz Adient - Sunucu Stack (Docker Compose)
echo ========================================================================
echo  DINIZ ADIENT - SPS KALITE KONTROL SUNUCUSU BASLATILIYOR (Docker)
echo ========================================================================
echo.
docker compose up -d --build
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [HATA] Docker servisi calismiyor olabilir! Docker Desktop'in acik oldugundan emin olun.
    pause
    exit /b 1
)
echo.
echo ========================================================================
echo  TUM SERVISLER BASARIYLA AYAGA KALKTI!
echo  1) Operator Monitoru (Canli OK/NOK HMI) : http://localhost:8000
echo  2) Kalite Dashboard & PDF Raporlama     : http://localhost:8501
echo ========================================================================
echo.
echo Operator Canli HMI ekrani tarayicida aciliyor...
timeout /t 3 /nobreak >nul
start "" "http://localhost:8000"
echo.
echo Durdurmak icin: docker compose down
echo Loglari gormek icin: docker compose logs -f
pause
