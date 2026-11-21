@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Đang cài đặt bộ 3 Font chữ viết tay (Đẹp - Trung bình - Xấu) vào Windows của bạn...
python install_fonts.py
echo.
echo Lưu ý trong MS Word: Nhấn Ctrl+D -^> sang thẻ Advanced -^> tích chọn "Use Contextual Alternates" để bật xoay vòng 3 kiểu!
pause
