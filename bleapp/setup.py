import sys
from cx_Freeze import setup, Executable

# 依赖的模块
build_exe_options = {
    "packages": ["tkinter", "bleak", "asyncio", "threading", "time"],
    "excludes": [],
    "include_files": []
}

# GUI应用不显示控制台
base = None
if sys.platform == "win32":
    base = "Win32GUI"

setup(
    name="高速示波器控制台",
    version="1.0",
    description="FPGA示波器BLE控制程序",
    options={"build_exe": build_exe_options},
    executables=[Executable("main.py", base=base, target_name="示波器控制台.exe")]
)