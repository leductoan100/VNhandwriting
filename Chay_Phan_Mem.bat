@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo Đang khởi động Phần mềm Soạn Thảo Chữ Viết Tay Cá Nhân (5 Dạng • Nối Nét • Chu Kỳ 8)...
python app_server.py
pause
