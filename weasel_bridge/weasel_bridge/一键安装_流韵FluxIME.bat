@echo off
chcp 65001 >nul
title 流韵输入法 FluxIME v9.0 一键安装程序

:: 自动请求管理员权限（用于静默安装官方签名版小狼毫）
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo 正在请求管理员权限以完成小狼毫与流韵输入法一键安装...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0weasel_bridge\install_weasel_bridge.ps1"
echo.
pause
