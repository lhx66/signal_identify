@echo off
chcp 65001 > nul
echo ========================================
echo FPGA示波器控制台 V2.0 打包脚本
echo ========================================
echo.

echo [1/4] 检查环境...
python --version
if errorlevel 1 (
    echo 错误: Python未安装或未添加到PATH
    pause
    exit /b 1
)

echo.
echo [2/4] 检查依赖...
pip show pyinstaller > nul 2>&1
if errorlevel 1 (
    echo 正在安装 PyInstaller...
    pip install pyinstaller
)

pip show bleak > nul 2>&1
if errorlevel 1 (
    echo 正在安装 bleak...
    pip install bleak
)

echo.
echo [3/4] 清理旧文件...
if exist "build" (
    echo 删除 build 目录...
    rmdir /s /q build
)
if exist "dist" (
    echo 删除 dist 目录...
    rmdir /s /q dist
)
if exist "__pycache__" (
    rmdir /s /q __pycache__
)

echo.
echo [4/4] 开始打包...
echo 使用配置文件: FPGA示波器控制台V2.spec
pyinstaller --clean FPGA示波器控制台V2.spec

if errorlevel 1 (
    echo.
    echo ========================================
    echo 打包失败！
    echo ========================================
    pause
    exit /b 1
)

echo.
echo ========================================
echo 打包成功！
echo ========================================
echo.
echo 可执行文件位置:
echo %cd%\dist\FPGA示波器控制台V2.exe
echo.

if exist "dist\FPGA示波器控制台V2.exe" (
    echo [完成] 文件大小:
    dir "dist\FPGA示波器控制台V2.exe" | find "FPGA"
    echo.

    set /p run="是否运行程序? (Y/N): "
    if /i "%run%"=="Y" (
        echo 启动程序...
        start "" "dist\FPGA示波器控制台V2.exe"
    )
) else (
    echo 警告: 未找到生成的可执行文件
)

echo.
pause
