import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import tkinter.font as tkFont
import threading
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import sys

try:
    from bleak import BleakScanner, BleakClient
except ImportError:
    print("请安装bleak库: pip install bleak")
    BleakScanner = None
    BleakClient = None

class FPGACommandProtocol:
    """FPGA指令协议处理类"""

    # 帧头和帧尾
    FRAME_HEADER = [0xAA, 0x55]
    FRAME_TAIL = [0x0D]

    @staticmethod
    def calculate_checksum(length, cmd, data):
        """计算校验和: LEN ^ CMD ^ DATA0 ^ DATA1 ^ ... ^ DATAn"""
        checksum = length ^ cmd
        for byte in data:
            checksum ^= byte
        return checksum

    @staticmethod
    def build_command(cmd, data=None):
        """构建完整的指令帧

        Args:
            cmd: 指令编号 (0x01-0x7F)
            data: 数据列表，默认为空

        Returns:
            完整的指令帧字节列表
        """
        if data is None:
            data = []

        # 计算数据区长度 (CMD + DATA字节数)
        length = 1 + len(data)

        # 计算校验和
        checksum = FPGACommandProtocol.calculate_checksum(length, cmd, data)

        # 构建完整帧: AA 55 [LEN] [CMD] [DATA...] [CHECKSUM] 0D
        frame = FPGACommandProtocol.FRAME_HEADER.copy()
        frame.append(length)
        frame.append(cmd)
        frame.extend(data)
        frame.append(checksum)
        frame.extend(FPGACommandProtocol.FRAME_TAIL)

        return frame

class OscilloscopeController:
    def __init__(self, root):
        self.root = root
        self.root.title("FPGA示波器控制台 V2.0 - 新指令协议")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')

        # 设置现代化字体 - 使用元组形式更稳定
        self.default_font = ("微软雅黑", 10)
        self.header_font = ("微软雅黑", 12, "bold")
        self.title_font = ("微软雅黑", 14, "bold")

        print(f"[UI] 字体初始化完成: {self.default_font}")

        self.client = None
        self.connection_type = "ble"
        self.connected = False
        self.scan_thread = None
        self.receive_thread = None
        self.loop = None
        self.executor = ThreadPoolExecutor(max_workers=2)

        # ESP32工作模式 - 已无需区分，所有功能常驻运行
        # self.esp32_mode = "command"  # "command" 或 "waveform"

        # 防重复发送
        self.last_command_time = 0

        # 波形显示相关
        self.waveform_data = []  # 存储当前帧的波形数据
        self.waveform_packets = {}  # 存储接收到的波形包 {packet_num: data}
        self.expected_packets = 128  # 期望的包总数 (2048/16=128包)
        self.waveform_receiving = False  # 是否正在接收一帧波形

        self.setup_modern_ui()

    def setup_modern_ui(self):
        # 创建主容器
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 标题区域
        title_frame = tk.Frame(main_container, bg='#2c3e50', height=60)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        title_frame.pack_propagate(False)

        title_label = tk.Label(title_frame, text="FPGA示波器控制台 V2.0",
                              font=self.title_font, fg='white', bg='#2c3e50')
        title_label.pack(side=tk.LEFT, padx=20, pady=15)

        # 连接状态指示器
        self.status_indicator = tk.Label(title_frame, text="●", font=("Arial", 16),
                                        fg='#e74c3c', bg='#2c3e50')
        self.status_indicator.pack(side=tk.RIGHT, padx=20, pady=15)

        self.status_text = tk.Label(title_frame, text="未连接",
                                   font=self.default_font, fg='white', bg='#2c3e50')
        self.status_text.pack(side=tk.RIGHT, padx=(0, 5), pady=15)

        # 创建主面板容器
        main_panel = tk.Frame(main_container, bg='#f0f0f0')
        main_panel.pack(fill=tk.BOTH, expand=True)

        # 左侧控制面板（使用滚动区域）
        left_panel = tk.Frame(main_panel, bg='#f0f0f0', width=550)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)

        # 创建Canvas和垂直/水平Scrollbar
        canvas = tk.Canvas(left_panel, bg='#f0f0f0', highlightthickness=0)
        v_scrollbar = ttk.Scrollbar(left_panel, orient="vertical", command=canvas.yview)
        h_scrollbar = ttk.Scrollbar(left_panel, orient="horizontal", command=canvas.xview)
        scrollable_frame = tk.Frame(canvas, bg='#f0f0f0')

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)

        # 布局Canvas和滚动条
        canvas.grid(row=0, column=0, sticky="nsew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar.grid(row=1, column=0, sticky="ew")

        # 配置grid权重
        left_panel.grid_rowconfigure(0, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        # 右侧信息面板
        right_panel = tk.Frame(main_panel, bg='#f0f0f0')
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 设置左侧控制面板（所有控制放在scrollable_frame中）
        self.setup_connection_panel(scrollable_frame)
        # self.setup_mode_panel(scrollable_frame)  # 已无需区分模式
        self.setup_sampling_control(scrollable_frame)
        self.setup_waveform_control(scrollable_frame)
        self.setup_trigger_control(scrollable_frame)
        self.setup_display_control(scrollable_frame)
        self.setup_fft_control(scrollable_frame)
        self.setup_alarm_control(scrollable_frame)  # 添加警报控制面板
        self.setup_measurement_control(scrollable_frame)  # 添加测量控制面板
        self.setup_quick_actions(scrollable_frame)

        # 设置右侧信息面板
        self.setup_info_panel(right_panel)

        # 绑定鼠标滚轮事件
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def setup_connection_panel(self, parent):
        # 连接控制面板
        conn_frame = self.create_modern_frame(parent, "设备连接")
        conn_frame.pack(fill=tk.X, pady=(0, 15))

        # 按钮容器
        btn_container = tk.Frame(conn_frame, bg='white')
        btn_container.pack(fill=tk.X, padx=15, pady=10)

        self.scan_btn = self.create_modern_button(btn_container, "扫描设备", self.start_scan, '#3498db')
        self.scan_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.connect_btn = self.create_modern_button(btn_container, "连接", self.connect_device, '#27ae60', state='disabled')
        self.connect_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.disconnect_btn = self.create_modern_button(btn_container, "断开", self.disconnect_device, '#e74c3c', state='disabled')
        self.disconnect_btn.pack(side=tk.LEFT)

        # 设备列表
        list_frame = tk.Frame(conn_frame, bg='white')
        list_frame.pack(fill=tk.X, padx=15, pady=(0, 15))

        tk.Label(list_frame, text="设备列表:", font=self.default_font, bg='white').pack(anchor=tk.W)

        self.device_tree = ttk.Treeview(list_frame, columns=("name", "address", "rssi"),
                                       show="tree headings", height=4)
        self.device_tree.pack(fill=tk.X, pady=(5, 0))

        self.device_tree.heading("#0", text="设备")
        self.device_tree.heading("name", text="设备名称")
        self.device_tree.heading("address", text="MAC地址")
        self.device_tree.heading("rssi", text="信号强度")

        self.device_tree.column("#0", width=80)
        self.device_tree.column("name", width=120)
        self.device_tree.column("address", width=120)
        self.device_tree.column("rssi", width=80)

    def setup_mode_panel(self, parent):
        # 模式切换面板
        mode_frame = self.create_modern_frame(parent, "ESP32工作模式")
        mode_frame.pack(fill=tk.X, pady=(0, 15))

        mode_container = tk.Frame(mode_frame, bg='white')
        mode_container.pack(fill=tk.X, padx=15, pady=10)

        # 当前模式显示
        self.mode_label = tk.Label(mode_container, text="当前模式: 命令模式",
                                   font=self.header_font, bg='white', fg='#2c3e50')
        self.mode_label.pack(anchor=tk.W, pady=(0, 10))

        # 模式说明
        mode_desc = tk.Label(mode_container,
                            text="命令模式: 转发FPGA示波器命令\n波形识别模式: 连续识别波形并显示结果",
                            font=('Segoe UI', 8), bg='white', fg='#7f8c8d', justify=tk.LEFT)
        mode_desc.pack(anchor=tk.W, pady=(0, 10))

        # 模式切换按钮
        btn_frame = tk.Frame(mode_container, bg='white')
        btn_frame.pack(fill=tk.X)

        self.mode_command_btn = self.create_modern_button(btn_frame, "命令模式",
                                                          lambda: self.switch_esp32_mode("command"),
                                                          '#27ae60')
        self.mode_command_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.mode_waveform_btn = self.create_modern_button(btn_frame, "波形识别模式",
                                                           lambda: self.switch_esp32_mode("waveform"),
                                                           '#95a5a6')
        self.mode_waveform_btn.pack(side=tk.LEFT)

    def setup_sampling_control(self, parent):
        """采样控制类 (0x01-0x0F)"""
        frame = self.create_modern_frame(parent, "采样控制 (0x01-0x0F)")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        # 0x01 采集模式
        mode_frame = tk.Frame(container, bg='white')
        mode_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(mode_frame, text="采集模式:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(mode_frame, "正常", lambda: self.send_fpga_cmd(0x01, [0x00]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(mode_frame, "峰值检测", lambda: self.send_fpga_cmd(0x01, [0x01]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(mode_frame, "平均模式", lambda: self.send_fpga_cmd(0x01, [0x02]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)

        # 0x02 平均次数
        avg_frame = tk.Frame(container, bg='white')
        avg_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(avg_frame, text="平均次数:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.avg_spinbox = tk.Spinbox(avg_frame, from_=1, to=256, width=10, font=self.default_font)
        self.avg_spinbox.pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(avg_frame, "设置", lambda: self.set_average_count(), '#27ae60', width=8).pack(side=tk.LEFT)

        # 0x03 采样率分频
        div_frame = tk.Frame(container, bg='white')
        div_frame.pack(fill=tk.X)

        tk.Label(div_frame, text="分频系数 (0-15):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.div_spinbox = tk.Spinbox(div_frame, from_=0, to=15, width=10, font=self.default_font)
        self.div_spinbox.pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(div_frame, "设置", lambda: self.set_sample_div(), '#27ae60', width=8).pack(side=tk.LEFT)

    def setup_waveform_control(self, parent):
        """波形控制类 (0x10-0x1F)"""
        frame = self.create_modern_frame(parent, "波形控制 (0x10-0x1F)")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        # 0x10 水平刻度
        h_scale_frame = tk.Frame(container, bg='white')
        h_scale_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(h_scale_frame, text="水平刻度 (0-15):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.h_scale_var = tk.IntVar(value=5)
        tk.Scale(h_scale_frame, from_=0, to=15, orient=tk.HORIZONTAL, variable=self.h_scale_var,
                length=150, command=lambda v: self.send_fpga_cmd(0x10, [int(v)])).pack(side=tk.LEFT)

        # 0x11 水平偏移
        h_offset_frame = tk.Frame(container, bg='white')
        h_offset_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(h_offset_frame, text="水平偏移 (0-65535):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.h_offset_spinbox = tk.Spinbox(h_offset_frame, from_=0, to=65535, width=10, font=self.default_font)
        self.h_offset_spinbox.pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(h_offset_frame, "设置", lambda: self.set_h_offset(), '#27ae60', width=8).pack(side=tk.LEFT)

        # 0x12/0x13 垂直偏移
        v_offset_frame = tk.Frame(container, bg='white')
        v_offset_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(v_offset_frame, text="垂直偏移:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.v_offset_spinbox = tk.Spinbox(v_offset_frame, from_=-32768, to=32767, width=10, font=self.default_font)
        self.v_offset_spinbox.pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(v_offset_frame, "CH0", lambda: self.set_v_offset(0), '#9b59b6', width=6).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(v_offset_frame, "CH1", lambda: self.set_v_offset(1), '#9b59b6', width=6).pack(side=tk.LEFT, padx=2)

        # 0x14/0x15 垂直刻度
        v_scale_frame = tk.Frame(container, bg='white')
        v_scale_frame.pack(fill=tk.X)

        tk.Label(v_scale_frame, text="垂直刻度 (0-15):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.v_scale_spinbox = tk.Spinbox(v_scale_frame, from_=0, to=15, width=10, font=self.default_font)
        self.v_scale_spinbox.pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(v_scale_frame, "CH0", lambda: self.set_v_scale(0), '#1abc9c', width=6).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(v_scale_frame, "CH1", lambda: self.set_v_scale(1), '#1abc9c', width=6).pack(side=tk.LEFT, padx=2)

    def setup_trigger_control(self, parent):
        """触发控制类 (0x50-0x5F)"""
        frame = self.create_modern_frame(parent, "触发控制 (0x50-0x5F)")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        # 0x50 触发使能
        enable_frame = tk.Frame(container, bg='white')
        enable_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(enable_frame, text="触发使能:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(enable_frame, "开启", lambda: self.send_fpga_cmd(0x50, [0x01]), '#27ae60', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(enable_frame, "关闭", lambda: self.send_fpga_cmd(0x50, [0x00]), '#e74c3c', width=8).pack(side=tk.LEFT, padx=2)

        # 0x51 触发源
        src_frame = tk.Frame(container, bg='white')
        src_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(src_frame, text="触发源:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(src_frame, "CH0", lambda: self.send_fpga_cmd(0x51, [0x00]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(src_frame, "CH1", lambda: self.send_fpga_cmd(0x51, [0x01]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)

        # 0x52 触发模式
        mode_frame = tk.Frame(container, bg='white')
        mode_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(mode_frame, text="触发模式:", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        mode_btns = tk.Frame(mode_frame, bg='white')
        mode_btns.pack(fill=tk.X)

        modes = [
            ("不触发", 0), ("上升沿", 1), ("下降沿", 2), ("双边沿", 3),
            ("高电平", 4), ("低电平", 5), ("窗口内", 6), ("窗口外", 7)
        ]
        for i, (name, val) in enumerate(modes):
            btn = self.create_modern_button(mode_btns, name,
                                           lambda v=val: self.send_fpga_cmd(0x52, [v]),
                                           '#9b59b6', width=8)
            btn.grid(row=i//4, column=i%4, padx=2, pady=2)

        # 0x53/0x54 触发阈值
        threshold_frame = tk.Frame(container, bg='white')
        threshold_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(threshold_frame, text="触发阈值:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.threshold_spinbox = tk.Spinbox(threshold_frame, from_=-32768, to=32767, width=10, font=self.default_font)
        self.threshold_spinbox.pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(threshold_frame, "上阈值", lambda: self.set_trigger_threshold(True), '#f39c12', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(threshold_frame, "下阈值", lambda: self.set_trigger_threshold(False), '#f39c12', width=8).pack(side=tk.LEFT, padx=2)

        # 0x57 触发类型
        type_frame = tk.Frame(container, bg='white')
        type_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(type_frame, text="触发类型:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(type_frame, "自动", lambda: self.send_fpga_cmd(0x57, [0x00]), '#1abc9c', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(type_frame, "正常", lambda: self.send_fpga_cmd(0x57, [0x01]), '#1abc9c', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(type_frame, "单次", lambda: self.send_fpga_cmd(0x57, [0x02]), '#1abc9c', width=8).pack(side=tk.LEFT, padx=2)

        # 0x59 运行/停止
        run_frame = tk.Frame(container, bg='white')
        run_frame.pack(fill=tk.X)

        tk.Label(run_frame, text="运行控制:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(run_frame, "▶ 运行", lambda: self.send_fpga_cmd(0x59, [0x01]), '#27ae60', width=10).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(run_frame, "■ 停止", lambda: self.send_fpga_cmd(0x59, [0x00]), '#e74c3c', width=10).pack(side=tk.LEFT, padx=2)

    def setup_display_control(self, parent):
        """显示控制类 (0x30-0x4F)"""
        frame = self.create_modern_frame(parent, "显示控制 (0x30-0x4F)")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        # 显示使能（新协议：每个元素独立控制）
        enable_frame = tk.Frame(container, bg='white')
        enable_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(enable_frame, text="显示使能:", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        # 使用新的指令：0x30-0x39
        enable_controls = [
            ("CH0", 0x30), ("CH1", 0x31), ("光标A", 0x32), ("光标B", 0x33),
            ("触发标记", 0x34), ("网格", 0x35), ("边框", 0x36),
            ("频谱", 0x37), ("时频图", 0x38), ("FFT峰值", 0x39)
        ]

        enable_row1 = tk.Frame(enable_frame, bg='white')
        enable_row1.pack(fill=tk.X, pady=2)
        enable_row2 = tk.Frame(enable_frame, bg='white')
        enable_row2.pack(fill=tk.X, pady=2)

        for i, (name, cmd) in enumerate(enable_controls):
            row = enable_row1 if i < 5 else enable_row2
            btn_on = self.create_modern_button(row, f"{name}开",
                                              lambda c=cmd: self.send_fpga_cmd(c, [0x01]),
                                              '#27ae60', width=8)
            btn_on.pack(side=tk.LEFT, padx=2)
            btn_off = self.create_modern_button(row, f"{name}关",
                                               lambda c=cmd: self.send_fpga_cmd(c, [0x00]),
                                               '#e74c3c', width=8)
            btn_off.pack(side=tk.LEFT, padx=2)

        # 0x3A-0x3D 余辉和亮度控制
        persistence_frame = tk.Frame(container, bg='white')
        persistence_frame.pack(fill=tk.X, pady=(10, 10))

        tk.Label(persistence_frame, text="余辉控制:", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        pers_btns = tk.Frame(persistence_frame, bg='white')
        pers_btns.pack(fill=tk.X)

        self.create_modern_button(pers_btns, "余辉开", lambda: self.send_fpga_cmd(0x3A, [0x01]), '#27ae60', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(pers_btns, "余辉关", lambda: self.send_fpga_cmd(0x3A, [0x00]), '#e74c3c', width=8).pack(side=tk.LEFT, padx=2)

        # 余辉模式
        pers_mode_frame = tk.Frame(container, bg='white')
        pers_mode_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(pers_mode_frame, text="余辉模式:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        modes = [("关闭", 0), ("1秒", 1), ("2秒", 2), ("5秒", 3), ("无限", 4)]
        for name, val in modes:
            self.create_modern_button(pers_mode_frame, name,
                                     lambda v=val: self.send_fpga_cmd(0x3B, [v]),
                                     '#9b59b6', width=6).pack(side=tk.LEFT, padx=2)

        # 0x3E 显示模式（从0x35改为0x3E）
        disp_mode_frame = tk.Frame(container, bg='white')
        disp_mode_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(disp_mode_frame, text="显示模式:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(disp_mode_frame, "点模式", lambda: self.send_fpga_cmd(0x3E, [0x00]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(disp_mode_frame, "矢量模式", lambda: self.send_fpga_cmd(0x3E, [0x01]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)

        # 0x40-0x4B 颜色控制
        color_frame = tk.Frame(container, bg='white')
        color_frame.pack(fill=tk.X)

        tk.Label(color_frame, text="波形颜色:", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        # CH0快速颜色
        colors = [("红", 0xFF0000), ("绿", 0x00FF00), ("蓝", 0x0000FF), ("黄", 0xFFFF00), ("青", 0x00FFFF), ("紫", 0xFF00FF)]
        color_ch0_btns = tk.Frame(color_frame, bg='white')
        color_ch0_btns.pack(fill=tk.X)

        tk.Label(color_ch0_btns, text="CH0:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        for name, rgb in colors:
            self.create_modern_button(color_ch0_btns, name,
                                     lambda c=rgb: self.set_color(0x40, c),
                                     '#e67e22', width=6).pack(side=tk.LEFT, padx=2)

        # CH1快速颜色
        color_ch1_btns = tk.Frame(color_frame, bg='white')
        color_ch1_btns.pack(fill=tk.X, pady=(5, 0))

        tk.Label(color_ch1_btns, text="CH1:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        for name, rgb in colors:
            self.create_modern_button(color_ch1_btns, name,
                                     lambda c=rgb: self.set_color(0x41, c),
                                     '#9b59b6', width=6).pack(side=tk.LEFT, padx=2)

        # 自定义颜色设置
        custom_color_frame = tk.Frame(container, bg='white')
        custom_color_frame.pack(fill=tk.X, pady=(10, 0))

        tk.Label(custom_color_frame, text="自定义颜色 (RGB 0-255):", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        rgb_input_frame = tk.Frame(custom_color_frame, bg='white')
        rgb_input_frame.pack(fill=tk.X)

        tk.Label(rgb_input_frame, text="R:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        self.color_r_spinbox = tk.Spinbox(rgb_input_frame, from_=0, to=255, width=5, font=self.default_font)
        self.color_r_spinbox.pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(rgb_input_frame, text="G:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        self.color_g_spinbox = tk.Spinbox(rgb_input_frame, from_=0, to=255, width=5, font=self.default_font)
        self.color_g_spinbox.pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(rgb_input_frame, text="B:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        self.color_b_spinbox = tk.Spinbox(rgb_input_frame, from_=0, to=255, width=5, font=self.default_font)
        self.color_b_spinbox.pack(side=tk.LEFT, padx=(0, 10))

        # 选择颜色对象
        tk.Label(rgb_input_frame, text="应用到:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(10, 5))
        self.color_target_var = tk.StringVar(value="CH0")
        color_targets = [
            ("CH0", 0x40), ("CH1", 0x41), ("触发", 0x42), ("光标A", 0x43),
            ("光标B", 0x44), ("网格", 0x45), ("边框", 0x46), ("频谱", 0x47)
        ]
        self.color_target_map = dict(color_targets)

        target_menu = ttk.Combobox(rgb_input_frame, textvariable=self.color_target_var,
                                   values=[name for name, _ in color_targets],
                                   width=8, state='readonly')
        target_menu.pack(side=tk.LEFT, padx=(0, 10))

        self.create_modern_button(rgb_input_frame, "设置颜色",
                                 lambda: self.set_custom_color(),
                                 '#27ae60', width=10).pack(side=tk.LEFT)

    def setup_fft_control(self, parent):
        """FFT控制类 (0x20-0x2F)"""
        frame = self.create_modern_frame(parent, "FFT控制 (0x20-0x2F)")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        # 0x20 频谱水平偏移
        h_offset_frame = tk.Frame(container, bg='white')
        h_offset_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(h_offset_frame, text="频谱水平偏移 (0-8191):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.fft_h_offset_spinbox = tk.Spinbox(h_offset_frame, from_=0, to=8191, width=10, font=self.default_font)
        self.fft_h_offset_spinbox.pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(h_offset_frame, "设置", lambda: self.set_fft_h_offset(), '#27ae60', width=8).pack(side=tk.LEFT)

        # 0x21 频谱水平刻度
        h_scale_frame = tk.Frame(container, bg='white')
        h_scale_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(h_scale_frame, text="频谱水平刻度 (0-15):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.fft_h_scale_var = tk.IntVar(value=5)
        tk.Scale(h_scale_frame, from_=0, to=15, orient=tk.HORIZONTAL, variable=self.fft_h_scale_var,
                length=150, command=lambda v: self.send_fpga_cmd(0x21, [int(v)])).pack(side=tk.LEFT)

        # 0x22 频谱垂直刻度
        v_scale_frame = tk.Frame(container, bg='white')
        v_scale_frame.pack(fill=tk.X)

        tk.Label(v_scale_frame, text="频谱垂直刻度 (0-15):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.fft_v_scale_var = tk.IntVar(value=5)
        tk.Scale(v_scale_frame, from_=0, to=15, orient=tk.HORIZONTAL, variable=self.fft_v_scale_var,
                length=150, command=lambda v: self.send_fpga_cmd(0x22, [int(v)])).pack(side=tk.LEFT)

    def setup_alarm_control(self, parent):
        """警报控制类 (0x60-0x6F)"""
        frame = self.create_modern_frame(parent, "警报控制 (0x60-0x6F)")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        # 0x60/0x61 电压告警
        voltage_frame = tk.Frame(container, bg='white')
        voltage_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(voltage_frame, text="电压告警 (-32768~32767):", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        v_input = tk.Frame(voltage_frame, bg='white')
        v_input.pack(fill=tk.X)

        tk.Label(v_input, text="上限:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        self.alarm_v_upper_spinbox = tk.Spinbox(v_input, from_=-32768, to=32767, width=8, font=self.default_font)
        self.alarm_v_upper_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(v_input, "设置", lambda: self.set_alarm_voltage(True), '#e74c3c', width=6).pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(v_input, text="下限:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(10, 5))
        self.alarm_v_lower_spinbox = tk.Spinbox(v_input, from_=-32768, to=32767, width=8, font=self.default_font)
        self.alarm_v_lower_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(v_input, "设置", lambda: self.set_alarm_voltage(False), '#e74c3c', width=6).pack(side=tk.LEFT)

        # 0x62/0x63 占空比告警
        duty_frame = tk.Frame(container, bg='white')
        duty_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(duty_frame, text="占空比告警 (0-100%):", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        d_input = tk.Frame(duty_frame, bg='white')
        d_input.pack(fill=tk.X)

        tk.Label(d_input, text="上限:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        self.alarm_duty_upper_spinbox = tk.Spinbox(d_input, from_=0, to=100, width=8, font=self.default_font)
        self.alarm_duty_upper_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(d_input, "设置", lambda: self.set_alarm_duty(True), '#f39c12', width=6).pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(d_input, text="下限:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(10, 5))
        self.alarm_duty_lower_spinbox = tk.Spinbox(d_input, from_=0, to=100, width=8, font=self.default_font)
        self.alarm_duty_lower_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(d_input, "设置", lambda: self.set_alarm_duty(False), '#f39c12', width=6).pack(side=tk.LEFT)

        # 0x64/0x65 频率告警
        freq_frame = tk.Frame(container, bg='white')
        freq_frame.pack(fill=tk.X)

        tk.Label(freq_frame, text="频率告警 (Hz, 0-16777215):", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        f_input = tk.Frame(freq_frame, bg='white')
        f_input.pack(fill=tk.X)

        tk.Label(f_input, text="上限:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        self.alarm_freq_upper_spinbox = tk.Spinbox(f_input, from_=0, to=16777215, width=10, font=self.default_font)
        self.alarm_freq_upper_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(f_input, "设置", lambda: self.set_alarm_freq(True), '#9b59b6', width=6).pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(f_input, text="下限:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(10, 5))
        self.alarm_freq_lower_spinbox = tk.Spinbox(f_input, from_=0, to=16777215, width=10, font=self.default_font)
        self.alarm_freq_lower_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(f_input, "设置", lambda: self.set_alarm_freq(False), '#9b59b6', width=6).pack(side=tk.LEFT)

    def setup_measurement_control(self, parent):
        """测量控制类 (0x70-0x7F)"""
        frame = self.create_modern_frame(parent, "测量控制 (0x70-0x7F)")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        # 0x70 测量源
        source_frame = tk.Frame(container, bg='white')
        source_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(source_frame, text="测量源:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.create_modern_button(source_frame, "CH0", lambda: self.send_fpga_cmd(0x70, [0x00]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(source_frame, "CH1", lambda: self.send_fpga_cmd(0x70, [0x01]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)
        self.create_modern_button(source_frame, "Math", lambda: self.send_fpga_cmd(0x70, [0x02]), '#3498db', width=8).pack(side=tk.LEFT, padx=2)

        # 0x71/0x72 门控位置
        gate_frame = tk.Frame(container, bg='white')
        gate_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(gate_frame, text="门控位置 (0-65535):", font=self.default_font, bg='white').pack(anchor=tk.W, pady=(0, 5))

        gate_input = tk.Frame(gate_frame, bg='white')
        gate_input.pack(fill=tk.X)

        tk.Label(gate_input, text="起始:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 5))
        self.gate_start_spinbox = tk.Spinbox(gate_input, from_=0, to=65535, width=10, font=self.default_font)
        self.gate_start_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(gate_input, "设置", lambda: self.set_gate_pos(True), '#1abc9c', width=6).pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(gate_input, text="结束:", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(10, 5))
        self.gate_end_spinbox = tk.Spinbox(gate_input, from_=0, to=65535, width=10, font=self.default_font)
        self.gate_end_spinbox.pack(side=tk.LEFT, padx=(0, 5))
        self.create_modern_button(gate_input, "设置", lambda: self.set_gate_pos(False), '#1abc9c', width=6).pack(side=tk.LEFT)

        # 0x73 刷新间隔
        refresh_frame = tk.Frame(container, bg='white')
        refresh_frame.pack(fill=tk.X)

        tk.Label(refresh_frame, text="刷新间隔 (0-15, 点数=2^(N+1)):", font=self.default_font, bg='white').pack(side=tk.LEFT, padx=(0, 10))
        self.refresh_interval_var = tk.IntVar(value=5)
        tk.Scale(refresh_frame, from_=0, to=15, orient=tk.HORIZONTAL, variable=self.refresh_interval_var,
                length=150, command=lambda v: self.send_fpga_cmd(0x73, [int(v)])).pack(side=tk.LEFT)

    def setup_quick_actions(self, parent):
        """快速操作"""
        frame = self.create_modern_frame(parent, "快速操作")
        frame.pack(fill=tk.X, pady=(0, 15))

        container = tk.Frame(frame, bg='white')
        container.pack(fill=tk.X, padx=15, pady=10)

        print("[UI] 创建快速操作按钮...")

        # 使用create_modern_button创建按钮（和其他按钮一样）
        # 创建按钮框架来居中显示
        # btn_frame = tk.Frame(container, bg='white')
        # btn_frame.pack(anchor='center')  # 改为靠左对齐

        btn1 = self.create_modern_button(container, "复位所有设置", self.reset_all, '#e74c3c')
        btn1.pack(anchor='w', pady=2, padx=5)
        print(f"[UI] 按钮1: text='{btn1.cget('text')}', fg='{btn1.cget('fg')}', bg='{btn1.cget('bg')}'")

        btn2 = self.create_modern_button(container, "自动触发+运行", self.quick_auto_run, '#27ae60')
        btn2.pack(anchor='w', pady=2, padx=5)
        print(f"[UI] 按钮2: text='{btn2.cget('text')}', fg='{btn2.cget('fg')}', bg='{btn2.cget('bg')}'")

        btn3 = self.create_modern_button(container, "上升沿触发CH0", self.quick_rising_ch0, '#3498db')
        btn3.pack(anchor='w', pady=2, padx=5)
        print(f"[UI] 按钮3: text='{btn3.cget('text')}', fg='{btn3.cget('fg')}', bg='{btn3.cget('bg')}'")

    def setup_info_panel(self, parent):
        # 创建上下分割的容器
        main_container = tk.Frame(parent, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True)

        # 上半部分：波形显示区域
        waveform_frame = self.create_modern_frame(main_container, "波形显示")
        waveform_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # 波形显示容器
        waveform_container = tk.Frame(waveform_frame, bg='white')
        waveform_container.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        # 创建Canvas用于绘制波形
        self.waveform_canvas = tk.Canvas(waveform_container, bg='black', height=300)
        self.waveform_canvas.pack(fill=tk.BOTH, expand=True)

        # 波形控制按钮
        waveform_control = tk.Frame(waveform_frame, bg='white')
        waveform_control.pack(fill=tk.X, padx=15, pady=(0, 15))

        self.create_modern_button(waveform_control, "清除波形", self.clear_waveform, '#95a5a6').pack(side=tk.LEFT)
        self.waveform_status_label = tk.Label(waveform_control, text="等待波形数据...",
                                            font=self.default_font, bg='white', fg='#7f8c8d')
        self.waveform_status_label.pack(side=tk.RIGHT)

        # 下半部分：数据显示区域（缩小）
        info_frame = self.create_modern_frame(main_container, "FPGA数据输出")
        info_frame.pack(fill=tk.X)

        # 创建文本显示区域
        text_container = tk.Frame(info_frame, bg='white')
        text_container.pack(fill=tk.X, padx=15, pady=10)

        self.receive_text = scrolledtext.ScrolledText(text_container, height=12,
                                                     font=('Consolas', 9), bg='#2c3e50', fg='#ecf0f1',
                                                     insertbackground='white')
        self.receive_text.pack(fill=tk.X)

        # 控制按钮
        control_frame = tk.Frame(info_frame, bg='white')
        control_frame.pack(fill=tk.X, padx=15, pady=(0, 15))

        self.create_modern_button(control_frame, "清除输出", self.clear_receive, '#95a5a6').pack(side=tk.RIGHT)

    def create_modern_frame(self, parent, title):
        """创建现代化的框架"""
        frame = tk.Frame(parent, bg='#f0f0f0')

        # 标题栏
        title_bar = tk.Frame(frame, bg='#34495e', height=35)
        title_bar.pack(fill=tk.X)
        title_bar.pack_propagate(False)

        title_label = tk.Label(title_bar, text=title, font=self.header_font,
                              fg='white', bg='#34495e')
        title_label.pack(side=tk.LEFT, padx=15, pady=8)

        # 内容区域
        content = tk.Frame(frame, bg='white', relief=tk.RAISED, bd=1)
        content.pack(fill=tk.BOTH, expand=True)

        return frame

    def create_modern_button(self, parent, text, command, color='#3498db', state='normal', width=None):
        """创建现代化按钮"""
        btn = tk.Button(parent, text=text, command=command,
                       font=self.default_font, fg='white', bg=color,
                       relief=tk.RAISED, bd=1, padx=10, pady=5,
                       activebackground=self.darken_color(color),
                       activeforeground='white', state=state,
                       cursor='hand2')
        if width:
            btn.config(width=width)

        # 添加hover效果
        def on_enter(e):
            if btn['state'] != 'disabled':
                btn.config(bg=self.darken_color(color), relief=tk.SUNKEN)

        def on_leave(e):
            if btn['state'] != 'disabled':
                btn.config(bg=color, relief=tk.RAISED)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

        return btn

    def darken_color(self, color):
        """将颜色调暗"""
        color_map = {
            '#3498db': '#2980b9',
            '#27ae60': '#229954',
            '#e74c3c': '#c0392b',
            '#f39c12': '#e67e22',
            '#9b59b6': '#8e44ad',
            '#1abc9c': '#16a085',
            '#e67e22': '#d35400',
            '#8e44ad': '#7d3c98',
            '#95a5a6': '#7f8c8d'
        }
        return color_map.get(color, color)

    # ==================== 命令发送函数 ====================

    def send_fpga_cmd(self, cmd, data=None):
        """发送FPGA命令（新协议）"""
        if not self.connected or not self.client:
            messagebox.showwarning("警告", "请先连接ESP32设备")
            return

        # 防重复发送（100ms内只能发送一次）
        current_time = time.time()
        if current_time - self.last_command_time < 0.1:
            return
        self.last_command_time = current_time

        # 构建命令帧
        frame = FPGACommandProtocol.build_command(cmd, data)

        # 发送命令
        def send_in_thread():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                cmd_bytes_data = bytes(frame)
                loop.run_until_complete(self.async_send_data(cmd_bytes_data))
            finally:
                loop.close()

        threading.Thread(target=send_in_thread, daemon=True).start()

        # 添加发送确认
        cmd_hex = ' '.join([f'{b:02X}' for b in frame])
        self.append_to_receive(f"[发送] {cmd_hex}\n", "#f39c12")

    def set_average_count(self):
        """设置平均次数"""
        count = int(self.avg_spinbox.get())
        if count == 256:
            count = 0  # 0表示256次
        self.send_fpga_cmd(0x02, [count])

    def set_sample_div(self):
        """设置采样率分频"""
        div = int(self.div_spinbox.get())
        self.send_fpga_cmd(0x03, [div & 0x0F])

    def set_h_offset(self):
        """设置水平偏移"""
        offset = int(self.h_offset_spinbox.get())
        h = (offset >> 8) & 0xFF
        l = offset & 0xFF
        self.send_fpga_cmd(0x11, [h, l])

    def set_fft_h_offset(self):
        """设置频谱水平偏移 (13bit)"""
        offset = int(self.fft_h_offset_spinbox.get())
        # 13bit: H[4:0]=bit[12:8], L=bit[7:0]
        h = (offset >> 8) & 0x1F  # 只取低5位
        l = offset & 0xFF
        self.send_fpga_cmd(0x20, [h, l])

    def set_v_offset(self, channel):
        """设置垂直偏移"""
        offset = int(self.v_offset_spinbox.get())
        # 转换为16bit有符号数
        if offset < 0:
            offset = 0x10000 + offset
        h = (offset >> 8) & 0xFF
        l = offset & 0xFF
        cmd = 0x12 if channel == 0 else 0x13
        self.send_fpga_cmd(cmd, [h, l])

    def set_v_scale(self, channel):
        """设置垂直刻度"""
        scale = int(self.v_scale_spinbox.get())
        cmd = 0x14 if channel == 0 else 0x15
        self.send_fpga_cmd(cmd, [scale & 0x0F])

    def set_trigger_threshold(self, is_upper):
        """设置触发阈值"""
        threshold = int(self.threshold_spinbox.get())
        # 转换为16bit有符号数
        if threshold < 0:
            threshold = 0x10000 + threshold
        h = (threshold >> 8) & 0xFF
        l = threshold & 0xFF
        cmd = 0x53 if is_upper else 0x54
        self.send_fpga_cmd(cmd, [h, l])

    def set_color(self, cmd, rgb):
        """设置颜色"""
        r = (rgb >> 16) & 0xFF
        g = (rgb >> 8) & 0xFF
        b = rgb & 0xFF
        self.send_fpga_cmd(cmd, [r, g, b])

    def set_custom_color(self):
        """设置自定义颜色"""
        try:
            r = int(self.color_r_spinbox.get())
            g = int(self.color_g_spinbox.get())
            b = int(self.color_b_spinbox.get())
            target = self.color_target_var.get()
            cmd = self.color_target_map.get(target, 0x40)
            self.send_fpga_cmd(cmd, [r, g, b])
            self.append_to_receive(f"[颜色] {target}设置为 RGB({r},{g},{b})\n", "#27ae60")
        except Exception as e:
            messagebox.showerror("错误", f"设置颜色失败: {str(e)}")

    def set_alarm_voltage(self, is_upper):
        """设置电压告警"""
        if is_upper:
            value = int(self.alarm_v_upper_spinbox.get())
            cmd = 0x60
        else:
            value = int(self.alarm_v_lower_spinbox.get())
            cmd = 0x61

        # 转换为16bit有符号数
        if value < 0:
            value = 0x10000 + value
        h = (value >> 8) & 0xFF
        l = value & 0xFF
        self.send_fpga_cmd(cmd, [h, l])

    def set_alarm_duty(self, is_upper):
        """设置占空比告警"""
        if is_upper:
            value = int(self.alarm_duty_upper_spinbox.get())
            cmd = 0x62
        else:
            value = int(self.alarm_duty_lower_spinbox.get())
            cmd = 0x63

        h = (value >> 8) & 0xFF
        l = value & 0xFF
        self.send_fpga_cmd(cmd, [h, l])

    def set_alarm_freq(self, is_upper):
        """设置频率告警 (24bit)"""
        if is_upper:
            freq = int(self.alarm_freq_upper_spinbox.get())
            cmd = 0x64
        else:
            freq = int(self.alarm_freq_lower_spinbox.get())
            cmd = 0x65

        # 24bit: H=bit[23:16], M=bit[15:8], L=bit[7:0]
        h = (freq >> 16) & 0xFF
        m = (freq >> 8) & 0xFF
        l = freq & 0xFF
        self.send_fpga_cmd(cmd, [h, m, l])

    def set_gate_pos(self, is_start):
        """设置门控位置"""
        if is_start:
            pos = int(self.gate_start_spinbox.get())
            cmd = 0x71
        else:
            pos = int(self.gate_end_spinbox.get())
            cmd = 0x72

        h = (pos >> 8) & 0xFF
        l = pos & 0xFF
        self.send_fpga_cmd(cmd, [h, l])

    def reset_all(self):
        """复位所有设置"""
        if messagebox.askyesno("确认", "确定要复位所有设置吗？"):
            # 发送一系列复位命令
            self.send_fpga_cmd(0x01, [0x00])  # 正常采集
            self.send_fpga_cmd(0x50, [0x00])  # 关闭触发
            self.send_fpga_cmd(0x59, [0x00])  # 停止运行
            self.append_to_receive("[系统] 已复位所有设置\n", "#27ae60")

    def quick_auto_run(self):
        """快速操作：自动触发+运行"""
        self.send_fpga_cmd(0x50, [0x01])  # 使能触发
        time.sleep(0.05)
        self.send_fpga_cmd(0x57, [0x00])  # 自动触发
        time.sleep(0.05)
        self.send_fpga_cmd(0x59, [0x01])  # 运行
        self.append_to_receive("[快速操作] 已启动自动触发模式\n", "#27ae60")

    def quick_rising_ch0(self):
        """快速操作：CH0上升沿触发"""
        self.send_fpga_cmd(0x50, [0x01])  # 使能触发
        time.sleep(0.05)
        self.send_fpga_cmd(0x51, [0x00])  # CH0
        time.sleep(0.05)
        self.send_fpga_cmd(0x52, [0x01])  # 上升沿
        time.sleep(0.05)
        self.send_fpga_cmd(0x57, [0x01])  # 正常触发
        time.sleep(0.05)
        self.send_fpga_cmd(0x59, [0x01])  # 运行
        self.append_to_receive("[快速操作] 已设置CH0上升沿触发\n", "#27ae60")

    # ==================== ESP32模式切换 ====================
    # 已无需区分模式，所有功能常驻运行

    # ==================== 蓝牙连接功能 ====================

    def start_scan(self):
        if BleakScanner is None:
            messagebox.showerror("错误", "蓝牙库未安装，请安装bleak库")
            return

        self.scan_btn.config(state="disabled", text="扫描中...")
        self.device_tree.delete(*self.device_tree.get_children())

        self.scan_thread = threading.Thread(target=self.run_async_scan)
        self.scan_thread.daemon = True
        self.scan_thread.start()

    def run_async_scan(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self.scan_devices())
        finally:
            self.loop.close()

    async def scan_devices(self):
        try:
            devices = await BleakScanner.discover(timeout=8.0, return_adv=True)

            esp32_devices = []
            for device_addr, (device, adv_data) in devices.items():
                name = device.name or "未知设备"
                if self.is_esp32_device(device):
                    esp32_devices.append(device)
                    rssi = f"{adv_data.rssi} dBm" if adv_data.rssi else "未知"
                    self.root.after(0, self.add_device_to_tree, name, device.address, rssi)

            if not esp32_devices:
                self.root.after(0, messagebox.showinfo, "扫描结果",
                    "未发现ESP32设备\n\n提示：\n1. 确保ESP32已上电且BLE功能已开启\n2. 确保ESP32设置为可发现模式")

        except Exception as e:
            self.root.after(0, messagebox.showerror, "扫描错误", f"扫描设备时发生错误: {str(e)}")
        finally:
            self.root.after(0, self.scan_complete)

    def is_esp32_device(self, device):
        if not device.name:
            return False

        target_device_names = ["ESP32-智能示波器", "高速示波器", "一二三四五"]

        if device.name in target_device_names:
            return True

        esp32_patterns = ["ESP32", "esp32", "ESP_", "esp_", "高速示波器", "一二三四五", "FPGA", "Oscilloscope"]
        device_name_upper = device.name.upper()
        return any(pattern.upper() in device_name_upper for pattern in esp32_patterns)

    def add_device_to_tree(self, name, addr, rssi="未知"):
        self.device_tree.insert("", "end", text="ESP32", values=(name, addr, rssi))

    def scan_complete(self):
        self.scan_btn.config(state="normal", text="扫描设备")
        if not self.connected:
            self.connect_btn.config(state="normal")

    def connect_device(self):
        selection = self.device_tree.selection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个ESP32设备")
            return

        item = self.device_tree.item(selection[0])
        name, addr, rssi = item['values']

        self.connect_btn.config(state="disabled", text="连接中...")

        connect_thread = threading.Thread(target=self.run_async_connect, args=(addr, name))
        connect_thread.daemon = True
        connect_thread.start()

    def run_async_connect(self, addr, name):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self.do_connect(addr, name))
        finally:
            loop.close()

    async def do_connect(self, addr, name):
        try:
            self.client = BleakClient(addr)
            await self.client.connect()

            self.connected = True
            self.connection_type = "ble"
            self.root.after(0, self.connection_success, name, addr)

            self.executor.submit(self.run_receive_loop)

        except Exception as e:
            self.root.after(0, self.connection_failed, str(e))

    def connection_success(self, name, addr):
        self.status_text.config(text=f"已连接 {name}")
        self.status_indicator.config(fg='#27ae60')
        self.connect_btn.config(state="disabled", text="连接")
        self.disconnect_btn.config(state="normal")
        self.scan_btn.config(state="disabled")

        self.append_to_receive("=== FPGA示波器连接成功 ===\n", "#27ae60")
        self.append_to_receive("协议版本: V2.0 (AA 55 新协议)\n", "#3498db")
        self.append_to_receive("功能: 命令控制 + 波形识别 + 数据显示\n", "#3498db")

    def connection_failed(self, error):
        messagebox.showerror("连接失败", f"连接设备失败: {error}")
        self.connect_btn.config(state="normal", text="连接")

    def disconnect_device(self):
        self.connected = False
        if self.client:
            self.executor.submit(self.async_disconnect)

    def async_disconnect(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            if self.client and self.client.is_connected:
                loop.run_until_complete(self.safe_disconnect())
            self.client = None
        except Exception as e:
            print(f"断开连接时出错: {e}")
        finally:
            try:
                loop.run_until_complete(asyncio.sleep(0.1))
                loop.close()
            except:
                pass
            self.root.after(0, self.update_ui_after_disconnect)

    async def safe_disconnect(self):
        try:
            if self.client and self.client.is_connected:
                await self.client.disconnect()
                await asyncio.sleep(0.2)
        except Exception as e:
            print(f"安全断开连接时出错: {e}")

    def update_ui_after_disconnect(self):
        self.connection_type = None
        self.status_text.config(text="未连接")
        self.status_indicator.config(fg='#e74c3c')
        self.connect_btn.config(state="normal", text="连接")
        self.disconnect_btn.config(state="disabled")
        self.scan_btn.config(state="normal")

    # ==================== 数据通信功能 ====================

    def run_receive_loop(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self.receive_data())
        finally:
            loop.close()

    async def receive_data(self):
        try:
            # 主通道UUID - 用于命令和识别结果
            CHARACTERISTIC_UUID = "dbeea5eb-7770-4c67-8bb5-f8b4c0cf191a"
            # 波形数据UUID - 用于波形数据包
            WAVEFORM_UUID = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"

            if self.client and self.client.is_connected:
                notification_enabled = False
                waveform_notification_enabled = False

                try:
                    # 主通道通知处理器 - 处理命令和识别结果
                    def notification_handler(sender, data):
                        try:
                            if self.connected and data:
                                decoded_data = data.decode('utf-8', errors='ignore')
                                self.root.after(0, self.append_to_receive,
                                    f"{decoded_data}\n", "#27ae60")
                        except Exception as e:
                            print(f"处理主通道通知数据时出错: {e}")

                    # 波形数据通知处理器 - 处理波形数据包
                    def waveform_notification_handler(sender, data):
                        try:
                            if self.connected and data:
                                self.root.after(0, self.process_waveform_packet, data)
                        except Exception:
                            pass

                    # 启用主通道通知
                    try:
                        await self.client.start_notify(CHARACTERISTIC_UUID, notification_handler)
                        notification_enabled = True
                    except Exception:
                        notification_enabled = False

                    # 启用波形数据通知
                    try:
                        await self.client.start_notify(WAVEFORM_UUID, waveform_notification_handler)
                        waveform_notification_enabled = True
                    except Exception:
                        pass

                except Exception:
                    notification_enabled = False

                try:
                    while self.connected and self.client.is_connected:
                        if not self.connected:
                            break

                        # 如果通知未启用，尝试轮询读取
                        if not notification_enabled:
                            try:
                                data = await self.client.read_gatt_char(CHARACTERISTIC_UUID)
                                if data and self.connected:
                                    # 检查是否是波形数据包（以0xBB开头）
                                    if len(data) >= 18 and data[0] == 0xBB:
                                        self.root.after(0, self.process_waveform_packet, data)
                                    else:
                                        decoded_data = data.decode('utf-8', errors='ignore')
                                        self.root.after(0, self.append_to_receive,
                                            f"{decoded_data}\n", "#3498db")
                            except Exception as read_error:
                                if not self.connected:
                                    break

                        # 如果波形通知未启用，尝试轮询读取波形数据
                        elif not waveform_notification_enabled:
                            try:
                                wave_data = await self.client.read_gatt_char(WAVEFORM_UUID)
                                if wave_data and self.connected:
                                    self.root.after(0, self.process_waveform_packet, wave_data)
                            except Exception as wave_read_error:
                                if not self.connected:
                                    break

                        for _ in range(20):
                            if not self.connected:
                                break
                            await asyncio.sleep(0.1)

                finally:
                    # 停止通知
                    if notification_enabled:
                        try:
                            await self.client.stop_notify(CHARACTERISTIC_UUID)
                            print("主通道通知功能已停止")
                        except:
                            pass

                    if waveform_notification_enabled:
                        try:
                            await self.client.stop_notify(WAVEFORM_UUID)
                            print("波形数据通知功能已停止")
                        except:
                            pass

        except Exception as e:
            if self.connected:
                print(f"接收数据时发生错误: {e}")

    async def async_send_data(self, data):
        """发送数据到ESP32"""
        try:
            SERVICE_UUID = "f2e543ec-24cf-4cec-ab99-26a57f59966d"
            CHARACTERISTIC_UUID = "dbeea5eb-7770-4c67-8bb5-f8b4c0cf191a"

            if self.client and self.client.is_connected:
                if isinstance(data, bytes):
                    await self.client.write_gatt_char(CHARACTERISTIC_UUID, data)
                else:
                    byte_data = data.encode('latin-1')
                    await self.client.write_gatt_char(CHARACTERISTIC_UUID, byte_data)
        except Exception as e:
            print(f"发送数据失败: {e}")
            self.root.after(0, messagebox.showerror, "发送错误", f"发送命令失败: {str(e)}")

    # ==================== UI辅助功能 ====================

    def append_to_receive(self, text, color="#ecf0f1"):
        """添加文本到接收区域"""
        self.receive_text.config(state="normal")

        start_pos = self.receive_text.index(tk.INSERT)
        self.receive_text.insert(tk.END, text)
        end_pos = self.receive_text.index(tk.INSERT)

        tag_name = f"color_{color.replace('#', '')}"
        self.receive_text.tag_add(tag_name, start_pos, end_pos)
        self.receive_text.tag_config(tag_name, foreground=color)

        self.receive_text.see(tk.END)
        self.receive_text.config(state="disabled")

    def clear_receive(self):
        """清除接收区域"""
        self.receive_text.config(state="normal")
        self.receive_text.delete(1.0, tk.END)
        self.receive_text.config(state="disabled")

    def clear_waveform(self):
        """清除波形显示"""
        self.waveform_canvas.delete("all")
        self.waveform_data = []
        self.waveform_packets = {}
        self.waveform_receiving = False
        self.waveform_status_label.config(text="等待波形数据...")

    def process_waveform_packet(self, data):
        """处理波形数据包"""
        try:
            # 检查数据包格式: [0xBB] [包号] [16字节数据]
            if len(data) != 18 or data[0] != 0xBB:  # 1+1+16=18字节
                return

            packet_num = data[1]
            wave_data = data[2:18]  # 固定16字节数据

            # 调试信息：显示接收到的包信息
            print(f"[调试] 接收包 #{packet_num}, 数据长度: {len(wave_data)}, 总包长: {len(data)}字节")

            # 如果是包0，开始新的一帧，清除之前的数据
            if packet_num == 0:
                self.waveform_packets = {0: wave_data}
                self.waveform_receiving = True
                self.waveform_status_label.config(text=f"接收波形数据... 1/{self.expected_packets}")
                print(f"[调试] 开始新帧，期望接收 {self.expected_packets} 个包")
            elif self.waveform_receiving and packet_num < self.expected_packets:
                # 添加到当前帧的包集合
                self.waveform_packets[packet_num] = wave_data
                received_count = len(self.waveform_packets)
                self.waveform_status_label.config(text=f"接收波形数据... {received_count}/{self.expected_packets}")
                print(f"[调试] 已接收 {received_count}/{self.expected_packets} 个包")

                # 检查是否接收完所有包
                if len(self.waveform_packets) == self.expected_packets:
                    self.assemble_waveform_frame()

        except Exception as e:
            pass  # 静默处理错误，避免干扰波形显示

    def assemble_waveform_frame(self):
        """组装完整的波形帧并绘制"""
        try:
            if len(self.waveform_packets) != self.expected_packets:
                return

            # 组装完整的2048字节数据 - 按包号顺序组装
            full_data = bytearray()
            for packet_num in range(self.expected_packets):
                if packet_num in self.waveform_packets:
                    full_data.extend(self.waveform_packets[packet_num])
                else:
                    return  # 如果缺少包就放弃这一帧

            # 确保数据长度正确（应该正好是2048字节）
            if len(full_data) < 2048:
                # 数据不完整，放弃这一帧
                return

            # 转换为1024个12位ADC值（小端格式）
            self.waveform_data = []
            for i in range(0, 2048, 2):  # 确保只处理前2048字节
                if i + 1 < 2048:
                    # 小端格式：低字节在前
                    low_byte = full_data[i]
                    high_byte = full_data[i + 1]
                    adc_value = (high_byte << 8) | low_byte
                    # 限制在12位范围内 (0-4095)
                    adc_value &= 0xFFF
                    self.waveform_data.append(adc_value)

            # 确保1024个数据点完整接收
            if len(self.waveform_data) == 1024:
                self.draw_waveform()
                self.waveform_status_label.config(text="波形显示完成")

            # 重置接收状态，准备下一帧
            self.waveform_packets = {}
            self.waveform_receiving = False

        except Exception as e:
            # 出错时重置状态，准备下一帧
            self.waveform_packets = {}
            self.waveform_receiving = False

    def draw_waveform(self):
        """绘制波形图像 - 确保每帧1024个点同时显示"""
        try:
            if not self.waveform_data or len(self.waveform_data) != 1024:
                return

            # 获取Canvas尺寸
            self.waveform_canvas.update()
            canvas_width = self.waveform_canvas.winfo_width()
            canvas_height = self.waveform_canvas.winfo_height()

            if canvas_width <= 1 or canvas_height <= 1:
                # Canvas尺寸无效，延迟重试
                self.root.after(50, self.draw_waveform)
                return

            # 清除之前绘制的内容，实现帧刷新
            self.waveform_canvas.delete("all")

            # 绘制背景网格
            try:
                self.draw_grid(canvas_width, canvas_height)
            except:
                pass

            # 计算绘制参数
            margin = 20
            draw_width = canvas_width - 2 * margin
            draw_height = canvas_height - 2 * margin

            # 确保1024个数据点完整绘制
            num_points = 1024
            x_scale = draw_width / (num_points - 1)

            # ADC数据范围 (0-4095)，映射到画布坐标
            adc_min = 0
            adc_max = 4095
            y_scale = draw_height / (adc_max - adc_min)
            y_offset = margin + draw_height

            # 计算所有1024个波形点的屏幕坐标
            points = []
            for i, adc_value in enumerate(self.waveform_data):
                x = margin + i * x_scale
                y = y_offset - (adc_value - adc_min) * y_scale
                points.extend([x, y])

            # 一次性绘制完整的波形线条，确保1024个点同时显示
            if len(points) >= 4:
                self.waveform_canvas.create_line(points, fill='#00ff00', width=2, smooth=False, tags="waveform")

            # 绘制坐标轴信息
            try:
                self.draw_axis_info(canvas_width, canvas_height, margin)
            except:
                pass

        except Exception as e:
            pass  # 静默处理错误，避免干扰波形显示

    def draw_grid(self, width, height):
        """绘制背景网格"""
        try:
            # 网格间距
            grid_spacing = 50

            # 绘制垂直网格线
            for x in range(0, width, grid_spacing):
                self.waveform_canvas.create_line(x, 0, x, height, fill='#333333', width=1, tags="grid")

            # 绘制水平网格线
            for y in range(0, height, grid_spacing):
                self.waveform_canvas.create_line(0, y, width, y, fill='#333333', width=1, tags="grid")

            # 绘制中心线（ADC值2048对应的位置）
            center_y = height // 2
            self.waveform_canvas.create_line(0, center_y, width, center_y, fill='#666666', width=2, tags="center_line")

        except Exception as e:
            print(f"绘制网格时出错: {e}")

    def draw_axis_info(self, width, height, margin):
        """绘制坐标轴信息"""
        try:
            # 创建信息文本
            info_text = f"采样点: {len(self.waveform_data)} | ADC范围: 0-4095"

            # 绘制信息文本
            self.waveform_canvas.create_text(margin, margin,
                                           text=info_text,
                                           fill='white',
                                           anchor='nw',
                                           font=('Consolas', 10),
                                           tags="info")

            # 绘制Y轴刻度值
            adc_values = [0, 1024, 2048, 3072, 4095]
            for adc_val in adc_values:
                # 计算Y位置
                y_ratio = (4095 - adc_val) / 4095.0  # 反转Y轴，因为Canvas坐标系统向下为正
                y_pos = margin + y_ratio * (height - 2 * margin)

                # 绘制刻度线和标签
                self.waveform_canvas.create_line(margin - 5, y_pos, margin, y_pos,
                                               fill='white', width=1, tags="axis")
                self.waveform_canvas.create_text(margin - 10, y_pos,
                                               text=str(adc_val),
                                               fill='white',
                                               anchor='e',
                                               font=('Consolas', 8),
                                               tags="axis")

        except Exception as e:
            print(f"绘制坐标轴信息时出错: {e}")


    def on_closing(self):
        """程序关闭时的清理工作"""
        print("程序正在关闭...")

        try:
            self.connected = False

            if hasattr(self, 'executor') and self.executor:
                self.executor.shutdown(wait=False)

            if self.client:
                self.client = None

            print("程序关闭完成")

        except Exception as e:
            print(f"关闭时出错: {e}")
        finally:
            self.root.quit()
            self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = OscilloscopeController(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
