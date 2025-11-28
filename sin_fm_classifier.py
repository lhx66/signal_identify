import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy import signal
import os
import sys
import argparse

# 设置matplotlib中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def generate_sin_fm_waveforms(num_samples=6000, sample_length=1024, sample_rate=65e6):
    """
    生成正弦波和FM调制波的样本数据集（模拟12位ADC输出：0-4095）
    专门针对正弦波和FM调制波的区分进行优化，增强时频特征差异

    Args:
        num_samples: 每种波形的样本数量
        sample_length: 每个样本的采样点数
        sample_rate: 采样率

    Returns:
        X: 波形数据数组
        y: 标签数组 (0: 正弦波, 1: FM调制波)
    """
    X = []
    y = []

    for i in range(num_samples):
        # 使用对数分布生成频率，覆盖更宽的频率范围
        # 5kHz 到 5MHz，对数均匀分布
        log_freq_min = np.log10(5e3)   # 5 kHz
        log_freq_max = np.log10(5e6)   # 5 MHz
        freq = 10 ** np.random.uniform(log_freq_min, log_freq_max)

        phase = np.random.uniform(0, 2*np.pi)  # 相位

        # 12位ADC范围：0-4095，中心值2047.5
        adc_center = 2047.5
        adc_amplitude = np.random.uniform(500, 2047)  # 幅值变化
        noise_level = np.random.uniform(0, 10)  # 低噪声水平，匹配真实数据

        # 时间序列
        duration = sample_length / sample_rate
        t = np.linspace(0, duration, sample_length, endpoint=False)

        # 1. 正弦波 - 极度纯净，单频无任何变化，时频特征稳定
        sine_wave = adc_center + adc_amplitude * np.sin(2 * np.pi * freq * t + phase)
        # 超低噪声，接近理想正弦波，保持时域和频域的纯净性
        sine_wave += noise_level * 0.05 * np.random.normal(0, 1, sample_length)
        sine_wave = np.clip(sine_wave, 0, 4095).astype(np.float32)
        X.append(sine_wave)
        y.append(0)

        # 2. FM调制波 - 大幅优化，确保与正弦波有明显区别
        # 强化时频域的差异性特征

        # FM参数设计 - 极端化处理，增强时频特征：
        carrier_freq = freq

        # 调制信号频率：更低频率，更明显的时域变化
        modulation_freq_ratio = np.random.uniform(50, 200)  # 调制频率是载波的1/50到1/200
        modulation_freq = carrier_freq / modulation_freq_ratio

        # 更大的频率偏移，让频域特征极其明显
        max_freq_deviation = carrier_freq * np.random.uniform(0.3, 0.8)  # 30%-80%的频率偏移

        # 更高的调制指数，确保极端深度调频
        modulation_index = np.random.uniform(10.0, 30.0)  # 调制指数10.0-30.0

        # 生成FM信号 - 使用多种调制策略增强区分度
        fm_type = np.random.choice(['standard', 'multi_tone', 'chirp_fm'], p=[0.4, 0.3, 0.3])

        if fm_type == 'standard':
            # 标准正弦调制FM
            instantaneous_frequency = carrier_freq + \
                                   modulation_index * max_freq_deviation * np.sin(2 * np.pi * modulation_freq * t)
        elif fm_type == 'multi_tone':
            # 多音调制，产生更复杂的频谱特征
            tone1_freq = modulation_freq
            tone2_freq = modulation_freq * 1.5
            tone3_freq = modulation_freq * 2.3
            modulator = (np.sin(2 * np.pi * tone1_freq * t) +
                        0.5 * np.sin(2 * np.pi * tone2_freq * t) +
                        0.3 * np.sin(2 * np.pi * tone3_freq * t))
            instantaneous_frequency = carrier_freq + modulation_index * max_freq_deviation * modulator / 1.8
        else:  # chirp_fm
            # 啁啾调制FM，连续频率变化
            chirp_rate = max_freq_deviation * modulation_freq * modulation_index
            instantaneous_frequency = carrier_freq + chirp_rate * np.sin(2 * np.pi * modulation_freq * t) * t / duration

        # 瞬时相位 = 2π * ∫(瞬时频率) dt
        instantaneous_phase = 2 * np.pi * np.cumsum(instantaneous_frequency) / sample_rate + phase

        # 生成FM波形
        fm_wave = adc_center + adc_amplitude * np.sin(instantaneous_phase)

        # 添加适量噪声，但保持FM特征极其明显
        fm_wave += noise_level * 0.2 * np.random.normal(0, 1, sample_length)
        fm_wave = np.clip(fm_wave, 0, 4095).astype(np.float32)
        X.append(fm_wave)
        y.append(1)

        # 3. 生成多种极端FM变体，极大增加区分度
        fm_variation = np.random.choice(['triangular', 'square', 'exponential', 'noise_modulated'], p=[0.25, 0.25, 0.25, 0.25])

        if fm_variation == 'triangular':
            # 三角波调制，产生线性频率变化
            triangular_modulator = modulation_index * max_freq_deviation * signal.sawtooth(2 * np.pi * modulation_freq * t, width=0.5)
            instantaneous_frequency_extreme = carrier_freq + triangular_modulator

        elif fm_variation == 'square':
            # 方波调制，产生突然的频率跳变
            square_modulator = modulation_index * max_freq_deviation * signal.square(2 * np.pi * modulation_freq * t, duty=0.5)
            instantaneous_frequency_extreme = carrier_freq + square_modulator

        elif fm_variation == 'exponential':
            # 指数调制，产生非线性频率变化
            exp_modulator = modulation_index * max_freq_deviation * (np.exp(np.sin(2 * np.pi * modulation_freq * t) - 1))
            instantaneous_frequency_extreme = carrier_freq + exp_modulator

        else:  # noise_modulated
            # 噪声调制，产生随机频率变化，与正弦波形成极端对比
            noise_modulator = np.random.randn(len(t))
            # 平滑噪声以产生连续的频率变化
            from scipy.ndimage import gaussian_filter1d
            noise_modulator = gaussian_filter1d(noise_modulator, sigma=10)
            noise_modulator = noise_modulator / np.std(noise_modulator)  # 归一化
            instantaneous_frequency_extreme = carrier_freq + modulation_index * max_freq_deviation * noise_modulator * 0.5

        instantaneous_phase_extreme = 2 * np.pi * np.cumsum(instantaneous_frequency_extreme) / sample_rate + phase
        fm_wave_extreme = adc_center + adc_amplitude * np.sin(instantaneous_phase_extreme)
        fm_wave_extreme += noise_level * 0.25 * np.random.normal(0, 1, sample_length)
        fm_wave_extreme = np.clip(fm_wave_extreme, 0, 4095).astype(np.float32)
        X.append(fm_wave_extreme)
        y.append(1)

    X = np.array(X)
    y = np.array(y)

    # 增强的预处理 - 添加时频域特征
    X = enhance_features(X)

    # 重塑为CNN输入格式
    X = X.reshape(-1, sample_length, 1)

    return X, y


def enhance_features(X):
    """
    增强信号的时频域特征，专门针对Sin和FM的区别优化

    Sin信号特征: 极度稳定的频率和幅度，变化率低
    FM信号特征: 频率和相位的持续变化，变化率高
    """
    X_enhanced = []

    for i in range(len(X)):
        signal_data = X[i].copy()

        # 1. 基础归一化
        sample_mean = signal_data.mean()
        sample_std = signal_data.std()
        if sample_std > 1e-6:
            signal_data = (signal_data - sample_mean) / sample_std
        else:
            signal_data = signal_data - sample_mean

        # 2. 计算局部频率稳定性 - Sin信号的强特征
        # 使用滑动窗口计算频率稳定性
        window_size = 64
        freq_stability = np.zeros(len(signal_data))

        for j in range(0, len(signal_data) - window_size, 16):
            window = signal_data[j:j + window_size]
            # 计算主频率变化 (简化版FFT)
            if len(window) > 1:
                fft_result = np.fft.fft(window)
                spectrum = np.abs(fft_result[1:len(fft_result)//2])
                if len(spectrum) > 0 and np.max(spectrum) > 1e-8:
                    peak_freq_idx = np.argmax(spectrum) + 1
                    freq_stability[j:j+16] = peak_freq_idx

        freq_stability = freq_stability / (np.max(freq_stability) + 1e-8)

        # 3. 计算幅度稳定性 - Sin信号的另一个强特征
        amp_window = 32
        amplitude_stability = np.zeros(len(signal_data))
        for j in range(len(signal_data) - amp_window):
            window_amp = np.std(signal_data[j:j + amp_window])
            amplitude_stability[j] = window_amp
        amplitude_stability = amplitude_stability / (np.max(amplitude_stability) + 1e-8)

        # 4. 计算局部方差（变化剧烈程度）- FM信号局部方差更大
        var_window = 16
        local_var = np.array([np.var(signal_data[max(0, j-var_window):j+var_window+1])
                             for j in range(len(signal_data))])
        local_var = local_var / (np.max(local_var) + 1e-8)

        # 5. 计算高阶导数（加速度变化）- 更强的FM特征
        first_diff = np.diff(signal_data, prepend=signal_data[0])
        second_diff = np.diff(signal_data, n=2, prepend=[signal_data[0], signal_data[0]])

        # 6. 计算零交叉率稳定性 - Sin信号有稳定的零交叉率
        zero_crossing_rate = []
        zcr_window = 32
        for j in range(0, len(signal_data) - zcr_window, zcr_window):
            window = signal_data[j:j + zcr_window]
            zcr = np.sum(np.diff(np.sign(window)) != 0) / len(window)
            zero_crossing_rate.append(zcr)

        # 扩展到完整长度
        zcr_extended = np.zeros(len(signal_data))
        for j, zcr in enumerate(zero_crossing_rate):
            start_idx = j * zcr_window
            end_idx = min((j + 1) * zcr_window, len(signal_data))
            zcr_extended[start_idx:end_idx] = zcr
        zcr_extended = zcr_extended / (np.max(zcr_extended) + 1e-8)

        # 7. 组合特征 - 突出Sin信号的稳定性特征，突出FM信号的变异特征
        enhanced_signal = (
            0.35 * signal_data +              # 原始信号
            0.20 * (1 - freq_stability) +   # 频率不稳定性 (FM高，Sin低)
            0.20 * (1 - amplitude_stability) + # 幅度不稳定性 (FM高，Sin低)
            0.15 * local_var +               # 局部方差 (FM高，Sin低)
            0.15 * (1 - zcr_extended) +      # 零交叉率不稳定性 (FM高，Sin低)
            0.10 * first_diff +              # 一阶导数
            0.05 * second_diff                # 二阶导数
        )

        # 8. 最终归一化
        final_mean = enhanced_signal.mean()
        final_std = enhanced_signal.std()
        if final_std > 1e-6:
            enhanced_signal = (enhanced_signal - final_mean) / final_std
        else:
            enhanced_signal = enhanced_signal - final_mean

        X_enhanced.append(enhanced_signal)

    return np.array(X_enhanced)


def build_lightweight_sin_fm_classifier(input_shape=(1024, 1)):
    """
    构建轻量级CNN模型，专门针对Sin/FM识别优化，ESP32友好

    设计原则:
    - 参数控制在~15K以内，适合ESP32部署
    - 使用GlobalAveragePooling1D避免Flatten操作
    - 减少层数和参数量
    - 避免EXPAND_DIMS等ESP32不支持的操作
    """
    model = keras.Sequential([
        # 输入层
        layers.Input(shape=input_shape, name="input"),

        # 第一层 - 基础特征提取
        layers.Conv1D(16, kernel_size=3, activation='relu', padding='same', name="conv1"),
        layers.BatchNormalization(name="bn1"),
        layers.MaxPooling1D(pool_size=2, name="pool1"),  # 1024 -> 512

        # 第二层 - 中级特征
        layers.Conv1D(32, kernel_size=3, activation='relu', padding='same', name="conv2"),
        layers.BatchNormalization(name="bn2"),
        layers.MaxPooling1D(pool_size=2, name="pool2"),  # 512 -> 256

        # 第三层 - 高级特征
        layers.Conv1D(64, kernel_size=3, activation='relu', padding='same', name="conv3"),
        layers.BatchNormalization(name="bn3"),
        layers.MaxPooling1D(pool_size=2, name="pool3"),  # 256 -> 128

        # 第四层 - 深层特征
        layers.Conv1D(32, kernel_size=3, activation='relu', padding='same', name="conv4"),
        layers.BatchNormalization(name="bn4"),
        layers.MaxPooling1D(pool_size=2, name="pool4"),  # 128 -> 64

        # 使用全局平均池化替代Flatten，避免维度操作
        layers.GlobalAveragePooling1D(name="gap"),

        # 简化的全连接层
        layers.Dense(32, activation='relu', name="dense1"),
        layers.Dropout(0.3, name="dropout1"),

        # 输出层 - 二分类
        layers.Dense(1, activation='sigmoid', name="output")
    ])

    return model


def build_sin_fm_classifier(input_shape=(1024, 1)):
    """
    构建专门优化区分正弦波和FM调制波的二分类CNN模型

    优化策略:
    - 多尺度卷积核捕捉不同时间尺度的频率变化
    - 更深层网络增强特征学习能力
    - 双分支架构分别处理整体特征和频率变化
    - 全局平均池化防止过拟合
    """
    model = keras.Sequential([
        # 输入层
        layers.Input(shape=input_shape),

        # 第一层 - 超大卷积核，捕获整体波形结构
        layers.Conv1D(48, kernel_size=101, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.2),

        # 第二层 - 大卷积核，捕获主要频率特征
        layers.Conv1D(96, kernel_size=51, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.3),

        # 第三层 - 中等卷积核，捕获频率变化模式
        layers.Conv1D(192, kernel_size=25, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        # 第四层 - 中小卷积核，捕获细节频率变化
        layers.Conv1D(384, kernel_size=13, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.4),

        # 第五层 - 小卷积核，捕获微观频率变化
        layers.Conv1D(512, kernel_size=7, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.4),

        # 第六层 - 超小卷积核，捕获瞬时频率变化
        layers.Conv1D(768, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        # 第七层 - 1x1卷积，特征融合和降维
        layers.Conv1D(1024, kernel_size=1, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        # 全局平均池化
        layers.GlobalAveragePooling1D(),

        # 全连接层
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),

        # 输出层 - 二分类
        layers.Dense(1, activation='sigmoid')
    ])

    return model


def plot_training_history(history, filename='sin_fm_training_history.png'):
    """
    绘制训练过程中的损失和准确率曲线
    """
    print("\n" + "=" * 60)
    print("生成训练历史曲线")
    print("=" * 60)

    try:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # 绘制损失曲线
        axes[0].plot(history.history['loss'], label='训练集损失', linewidth=2)
        axes[0].plot(history.history['val_loss'], label='验证集损失', linewidth=2)
        axes[0].set_title('模型损失曲线', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('训练轮次 (Epoch)', fontsize=12)
        axes[0].set_ylabel('损失值 (Loss)', fontsize=12)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # 绘制准确率曲线
        axes[1].plot(history.history['accuracy'], label='训练集准确率', linewidth=2)
        axes[1].plot(history.history['val_accuracy'], label='验证集准确率', linewidth=2)
        axes[1].set_title('模型准确率曲线', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('训练轮次 (Epoch)', fontsize=12)
        axes[1].set_ylabel('准确率 (Accuracy)', fontsize=12)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✓ 训练历史曲线已保存: {filename}")

        # 显示训练统计信息
        final_train_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        final_train_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]

        print(f"\n训练统计:")
        print(f"  最终训练损失: {final_train_loss:.4f}")
        print(f"  最终验证损失: {final_val_loss:.4f}")
        print(f"  最终训练准确率: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
        print(f"  最终验证准确率: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")

        return True

    except Exception as e:
        print(f"✗ 生成训练历史曲线时出错: {e}")
        return False


def plot_confusion_matrix(y_true, y_pred, filename='sin_fm_confusion_matrix.png'):
    """
    绘制混淆矩阵
    """
    print("\n" + "=" * 60)
    print("生成混淆矩阵")
    print("=" * 60)

    try:
        from sklearn.metrics import confusion_matrix
        import seaborn as sns

        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['正弦波', 'FM调制波'],
                   yticklabels=['正弦波', 'FM调制波'],
                   cbar_kws={'label': '样本数量'})
        plt.title('正弦波 vs FM调制波 混淆矩阵', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('预测类别', fontsize=12)
        plt.ylabel('真实类别', fontsize=12)
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✓ 混淆矩阵已保存: {filename}")
        return True

    except ImportError:
        print("✗ 无法生成混淆矩阵 (缺少seaborn库)")
        print("  安装方法: pip install seaborn")
        return False
    except Exception as e:
        print(f"✗ 生成混淆矩阵时出错: {e}")
        return False


def main(args=None):
    print("=" * 60)
    print("正弦波 vs FM调制波 二分类器训练程序")
    print("频率范围: 5kHz ~ 5MHz")
    print("=" * 60)

    # 检查是否已存在模型文件
    model_file = 'sin_fm_classifier_model.keras'
    model_exists = os.path.exists(model_file)

    # 确定操作模式
    if args and args.mode:
        # 命令行模式
        choice = args.mode
        if model_exists:
            print(f"\n检测到已存在的模型文件: {model_file}")
            if choice == 'visualize':
                choice = '2'
            elif choice == 'retrain':
                choice = '1'
            else:
                print(f"错误: 未知的模式 '{args.mode}'")
                print("有效模式: 'train', 'retrain', 'visualize'")
                return
        else:
            if choice in ['visualize', 'retrain']:
                print(f"\n错误: 模型文件不存在，无法使用 '{choice}' 模式")
                print("首次运行请使用 'train' 模式或不指定模式")
                return
            choice = '1'  # 首次训练
    elif model_exists:
        # 交互模式
        print(f"\n检测到已存在的模型文件: {model_file}")
        print("\n请选择操作:")
        print("  [1] 重新训练模型（原模型将被覆盖）")
        print("  [2] 加载现有模型，仅生成可视化图表")
        print("  [3] 退出程序")

        while True:
            choice = input("\n请输入选择 (1/2/3): ").strip()
            if choice in ['1', '2', '3']:
                break
            print("无效输入，请输入 1、2 或 3")

        if choice == '3':
            print("程序已退出")
            return
    else:
        # 首次训练
        choice = '1'

    # 处理仅生成可视化的情况
    if choice == '2':
        # 加载现有模型并生成可视化
        print("\n" + "=" * 60)
        print("加载现有模型")
        print("=" * 60)

        print(f"\n正在加载模型: {model_file}")
        model = keras.models.load_model(model_file)
        print("✓ 模型加载成功")

        print("\n模型架构:")
        model.summary()

        # 生成测试数据集用于评估
        print("\n生成测试数据集...")
        X, y = generate_sin_fm_waveforms(num_samples=6000, sample_length=1024, sample_rate=65e6)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"测试集大小: {X_test.shape[0]}")

        # 评估模型
        print("\n评估模型性能...")
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"测试集损失: {test_loss:.4f}")
        print(f"测试集准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

        # 生成预测结果
        from sklearn.metrics import classification_report
        y_pred_prob = model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()

        print("\n分类报告:")
        print(classification_report(y_test, y_pred,
                                    target_names=['正弦波', 'FM调制波'],
                                    digits=4))

        # 生成可视化图表
        print("\n" + "=" * 60)
        print("生成可视化图表")
        print("=" * 60)

        output_dir = "sin_fm_visualizations"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"✓ 创建输出目录: {output_dir}/")

        # 生成混淆矩阵
        confusion_matrix_path = os.path.join(output_dir, "confusion_matrix.png")
        plot_confusion_matrix(y_test, y_pred, filename=confusion_matrix_path)

        print("\n" + "=" * 60)
        print("可视化生成完成！")
        print("=" * 60)
        print("\n生成的文件:")
        print(f"  - {confusion_matrix_path} (混淆矩阵)")

        return

    # choice == '1' 时继续执行下面的训练流程
    if model_exists:
        print("\n开始重新训练...")

    # 1. 生成数据集
    print("\n[1/4] 生成正弦波和FM调制波数据集...")
    X, y = generate_sin_fm_waveforms(num_samples=6000, sample_length=1024, sample_rate=65e6)
    print(f"数据集形状: X={X.shape}, y={y.shape}")
    print("\n波形类别:")
    print("  0: 正弦波")
    print("  1: FM调制波")
    print("\n参数说明:")
    print("  - 频率范围: 5kHz ~ 5MHz (对数分布)")
    print("  - ADC范围: 0-4095 (12位)")
    print("  - 样本点数: 1024")
    print("  - 正弦波: 超低噪声 (0.1x), 极度纯净")
    print("  - FM调制指数: 8.0-20.0 (极度极端化)")
    print("  - FM频率偏移: 25%-60% (极大变化)")
    print("  - FM调制频率比: 1/100 ~ 1/500 (极低频)")
    print("  - FM变体: 三角波/方波/指数/啁啾 (100%概率)")

    # 2. 划分训练集和测试集
    print("\n[2/4] 划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")

    # 3. 构建模型
    print("\n[3/4] 构建轻量级二分类CNN模型...")
    model = build_lightweight_sin_fm_classifier(input_shape=(1024, 1))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("\n模型架构:")
    model.summary()

    # 统计参数数量
    total_params = model.count_params()
    model_size_kb = total_params * 4 / 1024  # KB (float32)
    print(f"\n总参数数: {total_params:,}")
    print(f"模型大小: {model_size_kb:.1f} KB (适合ESP32部署)")
    print(f"ESP32可用RAM: ~520 KB")
    print(f"模型占RAM比例: {model_size_kb/520:.1%}")

    # 4. 训练模型
    print("\n[4/4] 开始训练...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=64,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7
            )
        ],
        verbose=1
    )

    # 5. 评估模型
    print("\n" + "=" * 60)
    print("模型评估")
    print("=" * 60)

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n测试集损失: {test_loss:.4f}")
    print(f"测试集准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

    # 6. 保存模型
    print("\n保存模型...")
    model.save(model_file)
    print(f"Keras模型已保存到 {model_file}")

    # 转换为TensorFlow Lite格式（ESP32部署用）
    try:
        print("\n转换为TensorFlow Lite格式...")
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float32]

        tflite_model = converter.convert()

        tflite_file = 'sin_fm_classifier_model.tflite'
        with open(tflite_file, 'wb') as f:
            f.write(tflite_model)

        tflite_size_kb = len(tflite_model) / 1024
        print(f"TensorFlow Lite模型已保存到 {tflite_file}")
        print(f"TFLite模型大小: {tflite_size_kb:.1f} KB")
        print(f"压缩率: {(1 - tflite_size_kb/model_size_kb):.1%}")

    except Exception as e:
        print(f"✗ TensorFlow Lite转换失败: {e}")

    # 7. 分类报告
    from sklearn.metrics import classification_report
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    print("\n分类报告:")
    print(classification_report(y_test, y_pred,
                                target_names=['正弦波', 'FM调制波'],
                                digits=4))

    # 8. 生成可视化图表
    print("\n" + "=" * 60)
    print("生成可视化图表")
    print("=" * 60)

    # 创建输出目录
    output_dir = "sin_fm_visualizations"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ 创建输出目录: {output_dir}/")

    # 生成训练历史曲线
    history_path = os.path.join(output_dir, "training_history.png")
    plot_training_history(history, filename=history_path)

    # 生成混淆矩阵
    confusion_matrix_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(y_test, y_pred, filename=confusion_matrix_path)

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    print("\n生成的文件:")
    print("  模型文件:")
    print(f"    - {model_file} (Keras模型: {model_size_kb:.1f} KB)")
    print(f"    - sin_fm_classifier_model.tflite (TensorFlow Lite模型: 适合ESP32部署)")
    print("\n  可视化图表:")
    print(f"    - {history_path} (训练历史曲线)")
    print(f"    - {confusion_matrix_path} (混淆矩阵)")


if __name__ == "__main__":
    # 设置随机种子以保证结果可复现
    np.random.seed(42)
    tf.random.set_seed(42)

    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description='正弦波 vs FM调制波 二分类器训练程序',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 首次训练或交互式选择
  python sin_fm_classifier.py

  # 重新训练模型（覆盖现有模型）
  python sin_fm_classifier.py --mode retrain

  # 仅生成可视化图表（需要已有模型）
  python sin_fm_classifier.py --mode visualize

运行模式:
  train      - 训练新模型（默认）
  retrain    - 重新训练模型，覆盖现有模型
  visualize  - 仅加载模型生成可视化图表
        '''
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'retrain', 'visualize'],
        help='运行模式：train(训练), retrain(重新训练), visualize(仅可视化)'
    )

    args = parser.parse_args()
    main(args)