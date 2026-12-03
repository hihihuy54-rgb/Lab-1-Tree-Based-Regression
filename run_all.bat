@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 1/2 TIEN XU LY DU LIEU ===
python process.py
if errorlevel 1 (
    echo Loi khi xu ly du lieu.
    pause
    exit /b 1
)
echo === 2/2 HUAN LUYEN VA SO SANH ===
python model.py
if errorlevel 1 (
    echo Loi khi huan luyen. Kiem tra pip install -r requirements.txt
    pause
    exit /b 1
)
echo XONG! Xem outputs\comparison.md
pause
