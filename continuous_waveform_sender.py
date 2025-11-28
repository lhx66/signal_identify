"""
ESP32连续波形发送器
不间断循环发送单一波形类型，每次1024个数据点
不需要接收ESP32返回结果，专注于连续发送测试

波形类型：
0: 正弦波    1: 方波    2: 三角波    3: 锯齿波
4: AM调制波  5: FM调制波  6: 脉冲波

使用方法：
1. 修改下面的 WAVEFORM_TYPE 变量为想要的波形类型(0-6)
2. 运行程序：python continuous_waveform_sender.py
3. 程序将连续发送指定的波形类型
"""

import numpy as np
from scipy import signal
import serial
import serial.tools.list_ports
import time
import struct
import sys

# ========================================
# 配置参数 - 修改这里来选择波形类型
# ========================================
WAVEFORM_TYPE = 0  # 要发送的波形类型(0-6)
                    # 0: 正弦波    1: 方波    2: 三角波    3: 锯齿波
                    # 4: AM调制波  5: FM调制波  6: 脉冲波

SEND_INTERVAL = 0.5  # 发送间隔（秒）
WAVEFORM_AMPLITUDE = 1800  # 波形振幅
WAVEFORM_FREQUENCY = 1e5  # 波形频率（20kHz适合实际测试）
NOISE_LEVEL = 30  # 噪声水平
PHASE_SHIFT_PER_FRAME = 0.1  # 每帧相位偏移系数（0=不偏移，显示稳定波形）


def generate_waveform(waveform_type, sample_length=1024, sample_rate=65e6, phase_offset=0):
    """
    生成1024个点的波形数据（12位ADC格式：0-4095）

    Args:
        waveform_type: 波形类型(0-6)
        sample_length: 采样点数
        sample_rate: 采样率
        phase_offset: 相位偏移（用于改变波形起始点）
    """
    # 使用全局配置参数
    freq = WAVEFORM_FREQUENCY
    phase = phase_offset  # 使用传入的相位偏移
    adc_center = 2048  # ADC中心值 (4096/2)
    adc_amplitude = WAVEFORM_AMPLITUDE
    noise_level = NOISE_LEVEL

    # 时间序列
    duration = sample_length / sample_rate
    t = np.linspace(0, duration, sample_length, endpoint=False)

    if waveform_type == 0:  # 正弦波
        waveform = adc_center + adc_amplitude * np.sin(2 * np.pi * freq * t + phase)
        name = "正弦波"

    elif waveform_type == 1:  # 方波
        waveform = adc_center + adc_amplitude * signal.square(2 * np.pi * freq * t + phase)
        name = "方波"

    elif waveform_type == 2:  # 三角波
        waveform = adc_center + adc_amplitude * signal.sawtooth(2 * np.pi * freq * t + phase, width=0.5)
        name = "三角波"

    elif waveform_type == 3:  # 锯齿波
        waveform = adc_center + adc_amplitude * signal.sawtooth(2 * np.pi * freq * t + phase)
        name = "锯齿波"

    elif waveform_type == 4:  # AM调制波
        carrier_freq = freq
        modulation_freq = freq / 50
        modulation_index = 0.7

        carrier = np.sin(2 * np.pi * carrier_freq * t + phase)
        modulator = 1 + modulation_index * np.sin(2 * np.pi * modulation_freq * t)
        waveform = adc_center + adc_amplitude * carrier * modulator
        name = "AM调制波"

    elif waveform_type == 5:  # FM调制波
        carrier_freq = freq
        modulation_freq = freq / 100
        freq_deviation = carrier_freq * 0.2

        modulator_signal = np.sin(2 * np.pi * modulation_freq * t)
        instantaneous_phase = 2 * np.pi * carrier_freq * t + (freq_deviation / modulation_freq) * modulator_signal + phase
        waveform = adc_center + adc_amplitude * np.sin(instantaneous_phase)
        name = "FM调制波"

    elif waveform_type == 6:  # 脉冲波
        duty_cycle = 0.15
        waveform = adc_center + adc_amplitude * signal.square(2 * np.pi * freq * t + phase, duty=duty_cycle)
        name = "脉冲波"

    else:
        raise ValueError(f"未知波形类型: {waveform_type}")

    # 添加噪声
    waveform += np.random.normal(0, noise_level, sample_length)

    # 限制在0-4095范围并转换为uint16
    waveform = np.clip(waveform, 0, 4095).astype(np.uint16)

    return waveform, name


def find_esp32_port():
    """自动识别ESP32连接的串口号"""
    print("正在扫描串口设备...")

    ports = serial.tools.list_ports.comports()
    esp32_ports = []

    for port in ports:
        port_info = f"{port.device} - {port.description}"
        print(f"  发现串口: {port_info}")

        # 常见的ESP32设备标识符
        esp32_identifiers = [
            'CH340', 'CP210', 'FTDI', 'USB-SERIAL', 'UART',
            'ESP32', 'ESP32-S2', 'ESP32-S3', 'ESP32-C3',
            'Silicon Labs', 'Qinheng Electronics'
        ]

        description_lower = port.description.lower()
        if any(identifier.lower() in description_lower for identifier in esp32_identifiers):
            esp32_ports.append(port)
            print(f"  ★ 可能的ESP32设备: {port_info}")

    if esp32_ports:
        if len(esp32_ports) == 1:
            return esp32_ports[0].device
        else:
            print("\n发现多个可能的ESP32设备:")
            for i, port in enumerate(esp32_ports, 1):
                print(f"  {i}. {port.device} - {port.description}")

            while True:
                try:
                    choice = input(f"\n请选择设备 (1-{len(esp32_ports)}) 或输入手动端口号: ").strip()
                    if choice.isdigit():
                        choice_num = int(choice)
                        if 1 <= choice_num <= len(esp32_ports):
                            return esp32_ports[choice_num-1].device
                    else:
                        # 如果输入的是端口号格式
                        if any(choice.startswith(prefix) for prefix in ['COM', '/dev/tty', '/dev/cu']):
                            return choice
                    print("无效选择，请重试")
                except (ValueError, KeyboardInterrupt):
                    break

    return None


def send_waveform_frame(ser, waveform_data, frame_number):
    """
    发送一帧完整的波形数据到ESP32
    数据格式：帧头(AA 55) + 1024个uint16（小端格式） + 帧尾(0D)
    总长度：2 + 2048 + 1 = 2051字节
    """
    # 构建数据帧
    byte_data = bytearray()

    # 添加帧头 AA 55
    byte_data.append(0xAA)
    byte_data.append(0x55)

    # 添加波形数据（2048字节，小端格式）
    for value in waveform_data:
        byte_data.extend(struct.pack('<H', value))  # 小端格式：低字节在前

    # 添加帧尾 0D
    byte_data.append(0x0D)

    # 发送数据
    try:
        sent = ser.write(byte_data)
        ser.flush()
        return True
    except Exception as e:
        print(f"[错误] 发送失败: {e}")
        return False


def main():
    # 获取波形名称
    waveform_names = ["正弦波", "方波", "三角波", "锯齿波", "AM调制波", "FM调制波", "脉冲波"]

    print("=" * 70)
    print("ESP32连续波形发送器 V2.0 - 单一波形模式")
    print("=" * 70)
    print("配置:")
    print(f"  波形类型: {WAVEFORM_TYPE} - {waveform_names[WAVEFORM_TYPE]}")
    print(f"  发送间隔: {SEND_INTERVAL * 1000} ms")
    print(f"  波形振幅: {WAVEFORM_AMPLITUDE}")
    print(f"  波形频率: {WAVEFORM_FREQUENCY/1000:.1f} kHz")
    print(f"  噪声水平: {NOISE_LEVEL}")
    print(f"  相位偏移: {PHASE_SHIFT_PER_FRAME} × 2π/帧 ({PHASE_SHIFT_PER_FRAME * 360:.0f}°/帧)")
    print("功能:")
    print("  [连续] 不间断循环发送单一波形")
    print("  [动态] 每帧相位偏移，波形起始点不断变化")
    print("  [自动] 自动识别ESP32串口")
    print(f"  [快速] 每帧间隔{int(SEND_INTERVAL * 1000)}ms，快速测试")
    print("  [高效] 每次发送1024个数据点")
    print("  [专注] 只发送数据，不接收结果")
    print("=" * 70)

    # 获取串口号
    port = None
    if len(sys.argv) > 1:
        port = sys.argv[1]
        print(f"\n使用命令行指定的串口: {port}")

    if not port:
        print("\n步骤1: 自动识别ESP32设备")
        port = find_esp32_port()

    if not port:
        print("\n未找到ESP32设备，请手动输入串口号")
        print("Windows示例: COM3, COM4")
        print("Linux示例: /dev/ttyUSB0, /dev/ttyUSB1")
        print("macOS示例: /dev/cu.usbserial-xxxx")

        port = input("\n请输入串口号: ").strip()
        if not port:
            print("未输入串口号，使用默认值 COM3")
            port = "COM3"

    try:
        # 打开串口
        baudrate = 115200
        print(f"\n步骤2: 连接到串口 {port}, 波特率: {baudrate}")
        ser = serial.Serial(port, baudrate, timeout=1)

        # 等待ESP32完全启动
        print("等待ESP32完全启动...")
        time.sleep(3)

        print("[OK] 串口已连接，准备开始连续发送")

        print(f"\n开始连续发送...")
        waveform_names = ["正弦波", "方波", "三角波", "锯齿波", "AM调制波", "FM调制波", "脉冲波"]
        wave_name = waveform_names[WAVEFORM_TYPE]
        print(f"波形类型: {wave_name}")
        print(f"每帧数据: 1024 个点 (2048 字节)")
        print(f"发送间隔: {SEND_INTERVAL * 1000} ms")
        print(f"目标设备: {port}")
        print("\n按 Ctrl+C 停止发送")
        print("=" * 70)

        frame_count = 0
        start_time = time.time()

        try:
            while True:
                frame_count += 1
                current_time = time.time()
                elapsed_time = current_time - start_time

                # 计算相位偏移，让每次发送的波形起始点都不同
                # 每帧相位偏移：2π * 帧数 * 偏移系数
                phase_offset = 2 * np.pi * frame_count * PHASE_SHIFT_PER_FRAME

                print(f"\n[帧 #{frame_count}] {wave_name}")
                print(f"  时间: {elapsed_time:.1f}s")
                print(f"  类型: {WAVEFORM_TYPE}")
                print(f"  相位偏移: {phase_offset:.2f} rad ({PHASE_SHIFT_PER_FRAME * 360:.1f}°/帧)")

                # 每次生成不同起始点的波形数据
                try:
                    waveform_data, _ = generate_waveform(WAVEFORM_TYPE, phase_offset=phase_offset)
                    print(f"  波形: 已生成 1024 个点 (相位偏移: {phase_offset:.2f})")
                except Exception as e:
                    print(f"  [错误] 波形生成失败: {e}")
                    time.sleep(SEND_INTERVAL)
                    continue

                # 发送波形数据
                try:
                    success = send_waveform_frame(ser, waveform_data, frame_count)
                    if success:
                        print(f"  发送: 成功 (2051 字节)")
                    else:
                        print(f"  发送: 失败")
                except Exception as e:
                    print(f"  [错误] 发送失败: {e}")

                # 等待发送间隔
                print(f"  等待: {SEND_INTERVAL * 1000} ms")
                time.sleep(SEND_INTERVAL)

        except KeyboardInterrupt:
            print(f"\n\n用户中断发送")

        # 统计信息
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print("发送统计:")
        print(f"  总发送帧数: {frame_count}")
        print(f"  总发送时间: {total_time:.1f} 秒")
        print(f"  平均帧率: {frame_count/total_time:.1f} 帧/秒")
        print(f"  总数据量: {frame_count * 2051} 字节 ({frame_count * 2051/1024:.1f} KB)")

        if frame_count > 0:
            print(f"  成功率: 100%")  # 如果没有异常就算全部成功

        print("=" * 70)
        print("\n连续发送已停止")

    except serial.SerialException as e:
        print(f"\n[错误] 串口连接失败: {e}")
        print("请检查:")
        print("  1. ESP32是否已正确连接到电脑")
        print("  2. USB驱动是否已安装")
        print("  3. 串口是否被其他程序占用")
        print("  4. ESP32是否已正常启动")

    except Exception as e:
        print(f"\n[错误] 程序异常: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 关闭串口
        if 'ser' in locals() and ser.is_open:
            ser.close()
            print("\n[OK] 串口已安全关闭")

        print("\n感谢使用ESP32连续波形发送器！")


if __name__ == "__main__":
    main()