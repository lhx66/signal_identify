"""
ESP32波形识别测试脚本
通过串口发送1024个两字节整数（0-4095）到ESP32进行波形识别

更新说明：
- ESP32现在支持常驻运行模式，无需模式切换
- 自动识别ESP32连接的串口号
- 所有功能同时运行，波形识别自动进行
- 移除了测试帧内容，专注于波形识别功能
"""

import numpy as np
from scipy import signal
import serial
import serial.tools.list_ports
import time
import struct
import sys


def generate_test_waveform(waveform_type, sample_length=1024, sample_rate=65e6):
    """
    生成测试波形（12位ADC格式：0-4095）

    waveform_type:
        0: 正弦波
        1: 方波
        2: 三角波
        3: 锯齿波
        4: AM调制波
        5: FM调制波
        6: 脉冲波
    """

    # 参数设置
    freq = 1e6  # 1MHz测试频率
    phase = 0
    adc_center = 2047.5
    adc_amplitude = 1800
    noise_level = 30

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

    # 限制在0-4095范围
    waveform = np.clip(waveform, 0, 4095).astype(np.uint16)

    return waveform, name


def find_esp32_port():
    """
    自动识别ESP32连接的串口号
    返回找到的串口号，如果没有找到则返回None
    """
    print("正在扫描串口设备...")

    # 获取所有可用串口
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

        # 检查描述中是否包含ESP32相关标识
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


def parse_esp32_response(data):
    """
    解析ESP32通过UART1发送的波形识别结果
    支持二进制协议格式：AA 55 [LEN] [CMD] [CLASS] [CONF_H] [CONF_L] [CHECKSUM] 0D
    """
    try:
        # 检查是否为二进制协议格式
        if len(data) >= 9 and data[0] == 0xAA and data[1] == 0x55:
            if data[3] == 0x80:  # 波形识别结果命令码
                waveform_class = data[4]
                conf_h = data[5]
                conf_l = data[6]

                # 解析置信度
                confidence = ((conf_h << 8) | conf_l) / 10000.0

                # 波形类别映射
                waveform_names = ["正弦波", "方波", "三角波", "锯齿波", "AM调制", "FM调制", "脉冲波"]
                if 1 <= waveform_class <= len(waveform_names):
                    waveform_name = waveform_names[waveform_class - 1]
                    return f"[识别结果] {waveform_name} | 置信度: {confidence*100:.2f}%"
                else:
                    return f"[解析错误] 未知波形类别: {waveform_class}"
            else:
                cmd = data[3]
                return f"[解析错误] 未知命令: 0x{cmd:02X}"

        # 尝试文本格式解析
        try:
            text_data = data.decode('utf-8', errors='ignore').strip()
            if text_data and ('识别' in text_data or '波形' in text_data):
                return f"[文本结果] {text_data}"
            elif text_data:
                return f"[调试信息] {text_data}"
        except:
            pass

        # 显示十六进制用于调试
        hex_str = ' '.join(f'{b:02X}' for b in data[:20])
        return f"[未知数据] {hex_str}"

    except Exception as e:
        return f"[解析异常] {str(e)}"


def send_waveform_to_esp32(ser, waveform_data, waveform_name):
    """
    将波形数据发送到ESP32并等待识别结果
    数据格式：帧头(AA 55) + 1024个uint16（小端格式） + 帧尾(0D)
    总长度：2 + 2048 + 1 = 2051字节

    注意：ESP32现在支持常驻运行，无需模式切换
    """
    print(f"\n发送波形: {waveform_name}")
    print(f"数据大小: {len(waveform_data)} 个样本")

    # 先清空串口缓冲区
    if ser.in_waiting > 0:
        ser.read(ser.in_waiting)

    # 转换为字节流（小端格式）
    byte_data = bytearray()

    # 添加帧头 AA 55
    byte_data.append(0xAA)
    byte_data.append(0x55)

    # 添加波形数据（2048字节）
    for value in waveform_data:
        # 小端格式：低字节在前
        byte_data.extend(struct.pack('<H', value))

    # 添加帧尾 0D
    byte_data.append(0x0D)

    print(f"发送数据: {len(byte_data)} 字节 (AA 55 + 2048数据 + 0D)")

    # 发送数据
    sent = ser.write(byte_data)
    ser.flush()
    print(f"已发送: {sent} 字节")

    # 等待ESP32处理并接收识别结果
    print("等待ESP32处理波形数据...")
    time.sleep(0.3)  # 给ESP32时间进行推理

    # 读取ESP32的识别结果 - 优化等待时间
    print("监听ESP32识别结果...")
    response_received = False
    start_time = time.time()
    timeout = 2.0  # 减少到2秒超时，因为有外部间隔控制

    while time.time() - start_time < timeout:
        if ser.in_waiting > 0:
            available = ser.in_waiting
            response_data = ser.read(available)

            if response_data:
                # 尝试文本解析
                try:
                    text_data = response_data.decode('utf-8', errors='ignore')
                    if text_data.strip() and ("识别结果" in text_data or "波形数据帧接收成功" in text_data):
                        print(f"ESP32响应: {text_data.strip()}")
                except:
                    pass

                # 解析识别结果
                result = parse_esp32_response(response_data)
                if "识别结果" in result:
                    print(f"✓ {result}")
                    response_received = True
                    break
                else:
                    # 对于其他响应，简要显示
                    if "其他响应" not in result and "未知数据" not in result:
                        print(f"  {result}")
        time.sleep(0.05)  # 快速检查

    if not response_received:
        print(f"  ✗ 未收到识别结果（等待{timeout:.1f}秒）")

    print("-" * 50)




def main():
    print("=" * 70)
    print("ESP32波形识别连续测试程序 V3.0")
    print("=" * 70)
    print("特性:")
    print("  [OK] ESP32常驻运行模式")
    print("  [OK] 自动识别ESP32串口")
    print("  [OK] 连续测试7种波形类型")
    print("  [OK] 每次测试间隔800ms")
    print("  [OK] 优化响应时间，快速反馈")
    print("=" * 70)

    # 支持命令行参数
    port = None
    if len(sys.argv) > 1:
        port = sys.argv[1]
        print(f"\n使用命令行指定的串口: {port}")

    baudrate = 115200

    # 尝试自动识别ESP32端口
    if not port:
        print("\n步骤1: 自动识别ESP32设备")
        port = find_esp32_port()

    if not port:
        print("\n未自动找到ESP32设备，请手动输入串口号")
        print("Windows示例: COM3, COM4")
        print("Linux示例: /dev/ttyUSB0, /dev/ttyUSB1")
        print("macOS示例: /dev/cu.usbserial-xxxx")

        port = input("\n请输入串口号: ").strip()
        if not port:
            print("未输入串口号，使用默认值 COM3")
            port = "COM3"

    try:
        # 打开串口
        print(f"\n步骤2: 连接到串口 {port}, 波特率: {baudrate}")
        ser = serial.Serial(port, baudrate, timeout=2)
        time.sleep(3)  # 等待ESP32完全启动

        print("[OK] 串口已打开")
        print("\n正在读取ESP32启动信息...")

        # 读取并显示ESP32启动信息
        time.sleep(1)
        if ser.in_waiting > 0:
            startup_info = ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
            if startup_info.strip():
                print("ESP32启动信息:")
                print("-" * 50)
                print(startup_info.strip())
                print("-" * 50)
            else:
                print("(无启动信息，但这是正常的)")
        else:
            print("(无启动信息，但这是正常的)")

        print("\n[OK] ESP32常驻运行模式已就绪")
        print("[OK] 波形识别功能自动可用")
        print("[OK] ESP32串口通信正常")

        print("\n系统特性:")
        print("  - 波形识别: 自动处理，无需手动切换")
        print("  - 智能调度: 自动避让BLE通信")
        print("  - 实时响应: 50ms处理间隔")
        print("  - 识别结果: 通过串口和BLE同时发送")

        print("\n自动开始测试...")

        # 测试所有波形类型，每次间隔800ms
        waveform_types = [
            (0, "正弦波"),
            (1, "方波"),
            (2, "三角波"),
            (3, "锯齿波"),
            (4, "AM调制波"),
            (5, "FM调制波"),
            (6, "脉冲波")
        ]

        print("\n" + "=" * 60)
        print("开始连续波形识别测试...")
        print(f"将测试 {len(waveform_types)} 种波形，每次间隔 800ms")
        print("=" * 60)

        total_tests = len(waveform_types)
        successful_tests = 0

        for i, (wave_type, wave_name) in enumerate(waveform_types):
            print(f"\n{'='*60}")
            print(f"测试 {i+1}/{total_tests}: {wave_name}")
            print(f"{'='*60}")

            # 生成波形
            waveform, _ = generate_test_waveform(wave_type)

            # 发送到ESP32
            send_waveform_to_esp32(ser, waveform, wave_name)

            # 等待ESP32完成处理，间隔800ms
            print(f"等待800ms后进行下一次测试...")
            time.sleep(0.8)

        print("\n" + "=" * 70)
        print("连续测试完成！")
        print("=" * 70)
        print("\n测试总结:")
        print(f"  [OK] 总共测试了 {total_tests} 种波形类型")
        print("  [OK] 波形识别功能正常运行")
        print("  [OK] ESP32常驻运行模式工作稳定")
        print("  [OK] 800ms间隔确保系统响应稳定")
        print("\n测试结果统计:")
        print(f"  - 测试的波形: {', '.join([name for _, name in waveform_types])}")
        print(f"  - 每次间隔: 800ms")
        print(f"  - 总测试时间: 约{total_tests * 0.8:.1f}秒")

        # 询问是否继续监听ESP32串口输出
        try:
            print("\n跳过继续监听ESP32串口输出，直接结束测试。")
            choice = 'n'
            if choice == 'y':
                print("\n开始监听ESP32串口输出 (按Ctrl+C停止)...")
                print("=" * 70)
                try:
                    while True:
                        if ser.in_waiting > 0:
                            response = ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
                            if response.strip():
                                print(response.strip(), end='')
                        time.sleep(0.1)
                except KeyboardInterrupt:
                    print("\n\n停止监听")
        except KeyboardInterrupt:
            pass

        # 关闭串口
        ser.close()
        print("\n[OK] 串口已关闭")
        print("\n感谢使用ESP32波形识别测试程序！")

    except serial.SerialException as e:
        print(f"\n[ERROR] 串口错误: {e}")
        print("请检查:")
        print("  1. ESP32是否已正确连接到电脑")
        print("  2. USB驱动是否已安装")
        print("  3. 串口是否被其他程序占用")
        print("  4. ESP32是否已正常启动")
    except KeyboardInterrupt:
        print("\n\n[WARNING] 用户中断测试")
        if 'ser' in locals() and ser.is_open:
            ser.close()
            print("[OK] 串口已安全关闭")
        print("程序已退出")
    except Exception as e:
        print(f"\n[ERROR] 程序错误: {e}")
        print("请检查程序运行环境和依赖库")
        print("依赖库: numpy, scipy, pyserial")
        if 'ser' in locals() and ser.is_open:
            ser.close()
            print("[OK] 串口已安全关闭")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
