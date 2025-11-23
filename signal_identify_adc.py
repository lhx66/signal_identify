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


def generate_colored_noise(length, noise_type='white', sample_rate=65e6):
    """
    生成不同类型的噪声

    Args:
        length: 噪声长度
        noise_type: 'white'白噪声, 'pink'粉红噪声, 'brown'布朗噪声
        sample_rate: 采样率

    Returns:
        噪声数组
    """
    if noise_type == 'white':
        # 白噪声 - 平坦的频谱
        return np.random.normal(0, 1, length)

    elif noise_type == 'pink':
        # 粉红噪声 - 1/f频谱
        # 使用简单的FFT方法生成粉红噪声
        white_noise = np.random.normal(0, 1, length)
        fft_noise = np.fft.fft(white_noise)
        freqs = np.fft.fftfreq(length, 1/sample_rate)

        # 避免除零
        freqs[0] = 1e-10
        # 1/f滤波器
        pink_filter = np.sqrt(1 / np.abs(freqs))
        pink_filter[0] = 0  # 去除直流分量

        pink_noise = np.real(np.fft.ifft(fft_noise * pink_filter))
        return pink_noise / np.std(pink_noise)

    elif noise_type == 'brown':
        # 布朗噪声 - 1/f²频谱
        # 通过积分白噪声生成
        white_noise = np.random.normal(0, 1, length)
        brown_noise = np.cumsum(white_noise)
        return brown_noise / np.std(brown_noise)

    else:
        return np.random.normal(0, 1, length)


# 波形生成函数
def generate_waveforms(num_samples=6000, sample_length=1024, sample_rate=65e6):
    """
    生成多种波形的样本数据集（模拟12位ADC输出：0-4095）

    包含：基础波形 + 调制波形
    - 0: 正弦波
    - 1: 方波
    - 2: 三角波
    - 3: 锯齿波
    - 4: AM调制波（调幅）
    - 5: 脉冲波
    """
    X = []
    y = []

    for i in range(num_samples):
        # 使用对数分布生成频率，确保低频和高频样本均衡
        # 5kHz 到 5MHz，对数均匀分布
        log_freq_min = np.log10(5e3)   # 5 kHz
        log_freq_max = np.log10(5e6)   # 5 MHz
        freq = 10 ** np.random.uniform(log_freq_min, log_freq_max)

        phase = np.random.uniform(0, 2*np.pi)  # 相位

        # 12位ADC范围：0-4095，中心值2047.5
        adc_center = 2047.5
        adc_amplitude = np.random.uniform(500, 2047)  # 幅值变化

        # 为不同波形生成较低的噪声水平，匹配真实数据
        base_noise_level = np.random.uniform(0, 10)  # 大幅降低基础噪声水平：0-10
        noise_color = np.random.choice(['white', 'pink', 'brown'])  # 噪声颜色类型

        # 时间序列
        duration = sample_length / sample_rate
        t = np.linspace(0, duration, sample_length, endpoint=False)

        # 1. 正弦波 - 保持纯净，这是正弦波的核心特征
        # 偶尔添加极轻微的谐波失真，但大部分保持纯净
        if np.random.random() < 0.1:  # 只有10%的样本有轻微失真
            harmonic_ratio = np.random.uniform(0, 0.02)  # 0-2%的二次谐波
            final_sine = np.sin(2 * np.pi * freq * t + phase) + \
                        harmonic_ratio * np.sin(4 * np.pi * freq * t + phase * 2)
        else:
            # 90%的样本保持完全纯净的正弦波
            final_sine = np.sin(2 * np.pi * freq * t + phase)

        sine_wave = adc_center + adc_amplitude * final_sine
        # 极低噪声，匹配真实数据
        sine_noise_level = base_noise_level * 0.3  # 只有30%的基础噪声
        sine_wave += sine_noise_level * np.random.normal(0, 1, sample_length)
        sine_wave = np.clip(sine_wave, 0, 4095).astype(np.float32)
        X.append(sine_wave)
        y.append(0)

        # 2. 方波
        square_wave = adc_center + adc_amplitude * signal.square(2 * np.pi * freq * t + phase)
        # 方波添加少量噪声
        square_wave += base_noise_level * np.random.normal(0, 1, sample_length)
        square_wave = np.clip(square_wave, 0, 4095).astype(np.float32)
        X.append(square_wave)
        y.append(1)

        # 3. 三角波
        triangle_wave = adc_center + adc_amplitude * signal.sawtooth(2 * np.pi * freq * t + phase, width=0.5)
        # 三角波添加少量噪声
        triangle_wave += base_noise_level * np.random.normal(0, 1, sample_length)
        triangle_wave = np.clip(triangle_wave, 0, 4095).astype(np.float32)
        X.append(triangle_wave)
        y.append(2)

        # 4. 锯齿波
        sawtooth_wave = adc_center + adc_amplitude * signal.sawtooth(2 * np.pi * freq * t + phase)
        # 锯齿波添加少量噪声
        sawtooth_wave += base_noise_level * np.random.normal(0, 1, sample_length)
        sawtooth_wave = np.clip(sawtooth_wave, 0, 4095).astype(np.float32)
        X.append(sawtooth_wave)
        y.append(3)

        # 5. AM调制波（调幅）- 找到平衡点，既能区分又不过度复杂
        carrier_freq = freq
        # 适中的调制频率，确保包络可见但不会过于缓慢
        modulation_ratio = np.random.uniform(10, 25)  # 调制频率是载波的1/10到1/25
        modulation_freq = carrier_freq / modulation_ratio

        # 平衡的调制深度，有区分度但不过度
        modulation_index = np.random.uniform(0.7, 1.2)  # 调制深度70%-120%

        # 生成基础AM信号
        carrier = np.sin(2 * np.pi * carrier_freq * t + phase)
        modulator = 1 + modulation_index * np.sin(2 * np.pi * modulation_freq * t)

        # 适度添加变化，增强可识别性但保持特征稳定
        if np.random.random() < 0.3:  # 30%概率添加小幅变化
            # 轻微的调制频率变化，产生更丰富的AM特征
            freq_variation = np.random.uniform(0.8, 1.2)  # ±20%频率变化
            modulator += 0.1 * modulation_index * np.sin(2 * np.pi * modulation_freq * freq_variation * t + phase)

        am_wave = adc_center + adc_amplitude * carrier * modulator

        # 适度噪声，保持AM特征的同时增加一些真实感
        am_noise_level = base_noise_level * 0.7  # 适度噪声
        am_wave += am_noise_level * np.random.normal(0, 1, sample_length)
        am_wave = np.clip(am_wave, 0, 4095).astype(np.float32)
        X.append(am_wave)
        y.append(4)

  
        # 6. 脉冲波（窄占空比的方波）
        duty_cycle = np.random.uniform(0.05, 0.25)  # 5%-25%占空比
        pulse_wave = adc_center + adc_amplitude * signal.square(2 * np.pi * freq * t + phase, duty=duty_cycle)
        # 脉冲波添加少量噪声
        pulse_wave += base_noise_level * np.random.normal(0, 1, sample_length)
        pulse_wave = np.clip(pulse_wave, 0, 4095).astype(np.float32)
        X.append(pulse_wave)
        y.append(5)  # 类别5：脉冲波

    X = np.array(X)
    y = np.array(y)

    # 归一化 - 对每个样本单独归一化（per-sample normalization）
    # 这样可以消除振幅差异，只关注波形形状特征
    for i in range(len(X)):
        sample_mean = X[i].mean()
        sample_std = X[i].std()
        if sample_std > 1e-6:
            X[i] = (X[i] - sample_mean) / sample_std
        else:
            X[i] = X[i] - sample_mean

    # 重塑为CNN输入格式
    X = X.reshape(-1, sample_length, 1)

    return X, y


# 构建简化的CNN模型 - 专注于核心特征，避免过度拟合
def build_lite_cnn_model(input_shape=(1024, 1), num_classes=6):
    """
    构建简化的1D CNN模型，专注于核心特征提取

    设计原则:
    - 保持模型简洁，避免过度拟合
    - 专注于时域特征，不过度复杂化
    - 适合真实低噪声数据的识别
    """
    model = keras.Sequential([
        # 输入层
        layers.Input(shape=input_shape),

        # 第一层 - 捕捉基础波形特征
        layers.Conv1D(16, kernel_size=7, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.2),

        # 第二层 - 捕捉更详细的特征
        layers.Conv1D(32, kernel_size=5, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.3),

        # 第三层 - 高级特征抽象
        layers.Conv1D(64, kernel_size=3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),

        # 全局平均池化
        layers.GlobalAveragePooling1D(),

        # 简化的全连接层
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.4),

        # 输出层
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


# 可视化模型结构
def visualize_model_architecture(model, filename='model_architecture.png'):
    """
    使用matplotlib生成并保存模型结构图
    """
    print("\n" + "=" * 60)
    print("生成模型结构图")
    print("=" * 60)

    try:
        # 获取模型层信息
        layers_info = []
        for i, layer in enumerate(model.layers):
            layer_info = {
                'index': i,
                'name': layer.name,
                'type': layer.__class__.__name__,
                'output_shape': str(layer.output_shape),
                'params': layer.count_params()
            }
            layers_info.append(layer_info)

        # 创建图形
        fig, ax = plt.subplots(figsize=(12, max(8, len(layers_info) * 0.8)))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, len(layers_info) + 1)
        ax.axis('off')

        # 绘制标题
        ax.text(5, len(layers_info) + 0.5, '模型结构图',
                ha='center', va='center', fontsize=18, fontweight='bold')

        # 绘制每一层
        for i, layer_info in enumerate(layers_info):
            y_pos = len(layers_info) - i - 0.5

            # 层的背景框
            if 'conv' in layer_info['type'].lower():
                color = '#4CAF50'  # 绿色 - 卷积层
            elif 'dense' in layer_info['type'].lower() or 'flatten' in layer_info['type'].lower():
                color = '#2196F3'  # 蓝色 - 全连接层
            elif 'pool' in layer_info['type'].lower():
                color = '#FF9800'  # 橙色 - 池化层
            elif 'dropout' in layer_info['type'].lower():
                color = '#9C27B0'  # 紫色 - Dropout
            elif 'batch' in layer_info['type'].lower():
                color = '#00BCD4'  # 青色 - BatchNorm
            else:
                color = '#607D8B'  # 灰色 - 其他

            # 绘制层的矩形框
            rect = plt.Rectangle((1, y_pos - 0.35), 8, 0.7,
                                facecolor=color, edgecolor='black', linewidth=2, alpha=0.7)
            ax.add_patch(rect)

            # 层信息文本
            layer_text = f"{layer_info['index']}. {layer_info['type']}"
            ax.text(1.5, y_pos, layer_text,
                   va='center', fontsize=11, fontweight='bold', color='white')

            # 输出形状
            shape_text = f"输出: {layer_info['output_shape']}"
            ax.text(6, y_pos + 0.1, shape_text,
                   va='center', fontsize=9, color='white')

            # 参数数量
            if layer_info['params'] > 0:
                params_text = f"参数: {layer_info['params']:,}"
                ax.text(6, y_pos - 0.15, params_text,
                       va='center', fontsize=9, color='white')

            # 绘制连接箭头（除了最后一层）
            if i < len(layers_info) - 1:
                ax.arrow(5, y_pos - 0.35, 0, -0.3,
                        head_width=0.3, head_length=0.1, fc='black', ec='black')

        # 添加图例
        legend_y = 0.3
        legend_items = [
            ('卷积层', '#4CAF50'),
            ('池化层', '#FF9800'),
            ('BatchNorm', '#00BCD4'),
            ('Dropout', '#9C27B0'),
            ('全连接层', '#2196F3')
        ]

        for idx, (label, color) in enumerate(legend_items):
            x_pos = 1 + idx * 1.8
            rect = plt.Rectangle((x_pos, legend_y - 0.15), 0.4, 0.3,
                                facecolor=color, edgecolor='black', linewidth=1, alpha=0.7)
            ax.add_patch(rect)
            ax.text(x_pos + 0.6, legend_y, label, va='center', fontsize=9)

        # 添加总参数信息
        total_params = model.count_params()
        trainable_params = sum([layer.count_params() for layer in model.layers if layer.trainable])
        info_text = f"总参数: {total_params:,} | 可训练参数: {trainable_params:,}"
        ax.text(5, -0.3, info_text, ha='center', va='top', fontsize=10,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"✓ 模型结构图已保存: {filename}")
        print("  使用matplotlib绘制，无需graphviz")
        return True

    except Exception as e:
        print(f"✗ 生成模型结构图时出错: {e}")
        import traceback
        traceback.print_exc()
        return False


# 绘制训练历史
def plot_training_history(history, filename='training_history.png'):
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


# 绘制混淆矩阵
def plot_confusion_matrix(y_true, y_pred, class_names, filename='confusion_matrix.png'):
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

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   cbar_kws={'label': '样本数量'})
        plt.title('混淆矩阵', fontsize=16, fontweight='bold', pad=20)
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


# 主函数
def main(args=None):
    print("=" * 60)
    print("波形识别CNN网络训练程序 (12位ADC + 调制波形)")
    print("支持 5kHz ~ 5MHz 的广泛频率范围")
    print("=" * 60)

    # 检查是否已存在模型文件
    model_file = 'waveform_classifier_model_adc.keras'
    model_exists = os.path.exists(model_file)

    # 确定操作模式
    if args and args.mode:
        # 命令行模式
        choice = args.mode
        if model_exists:
            print(f"\n检测到已存在的模型文件: {model_file}")
            if choice == 'visualize':
                print("模式: 仅生成可视化图表")
                choice = '2'
            elif choice == 'retrain':
                print("模式: 重新训练模型")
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
        X, y = generate_waveforms(num_samples=6000, sample_length=1024, sample_rate=65e6)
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
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        wave_names = ['正弦波', '方波', '三角波', '锯齿波', 'AM调制', '脉冲波']
        print("\n分类报告:")
        print(classification_report(y_test, y_pred_classes, target_names=wave_names))

        # 生成可视化图表
        print("\n" + "=" * 60)
        print("生成可视化图表")
        print("=" * 60)

        output_dir = "model_visualizations"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"✓ 创建输出目录: {output_dir}/")

        # 生成模型结构图
        model_arch_path = os.path.join(output_dir, "model_architecture.png")
        visualize_model_architecture(model, filename=model_arch_path)

        # 注意：加载的模型没有训练历史，跳过训练历史曲线
        print("\n⚠ 跳过训练历史曲线生成（仅在训练时可用）")

        # 生成混淆矩阵
        confusion_matrix_path = os.path.join(output_dir, "confusion_matrix.png")
        plot_confusion_matrix(y_test, y_pred_classes, wave_names, filename=confusion_matrix_path)

        print("\n" + "=" * 60)
        print("可视化生成完成！")
        print("=" * 60)
        print("\n生成的文件:")
        print("  可视化图表:")
        print(f"    - {model_arch_path} (模型结构图)")
        print(f"    - {confusion_matrix_path} (混淆矩阵)")
        print("\n下一步:")
        print("  运行 convert_to_eloquent_adc.py 将模型转换为ESP32格式")

        return

    # choice == '1' 时继续执行下面的训练流程
    if model_exists:
        print("\n开始重新训练...")

    # 1. 生成数据集
    print("\n[1/5] 生成波形数据集...")
    X, y = generate_waveforms(num_samples=6000, sample_length=1024, sample_rate=65e6)
    print(f"数据集形状: X={X.shape}, y={y.shape}")
    print("\n波形类别:")
    print("  0: 正弦波")
    print("  1: 方波")
    print("  2: 三角波")
    print("  3: 锯齿波")
    print("  4: AM调制波（调幅）")
    print("  5: 脉冲波")
    print("\n频率分布说明:")
    print("  - 使用对数分布: 5kHz ~ 5MHz")
    print("  - ADC范围: 0-4095 (12位)")
    print("  - 样本点数: 1024")

    # 2. 划分训练集和测试集
    print("\n[2/5] 划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")

    # 3. 构建轻量级模型
    print("\n[3/5] 构建轻量级CNN模型...")
    model = build_lite_cnn_model(input_shape=(1024, 1), num_classes=6)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\n模型架构:")
    model.summary()

    # 统计参数数量
    total_params = model.count_params()
    print(f"\n总参数数: {total_params:,}")

    # 4. 训练模型
    print("\n[4/5] 开始训练...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=32,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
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
    model.save('waveform_classifier_model_adc.keras')
    print("Keras模型已保存到 waveform_classifier_model_adc.keras")

    # 7. 分类报告
    from sklearn.metrics import classification_report
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    wave_names = ['正弦波', '方波', '三角波', '锯齿波', 'AM调制', '脉冲波']
    print("\n分类报告:")
    print(classification_report(y_test, y_pred_classes, target_names=wave_names))

    # 8. 生成可视化图表
    print("\n" + "=" * 60)
    print("生成可视化图表")
    print("=" * 60)

    # 创建输出目录
    output_dir = "model_visualizations"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ 创建输出目录: {output_dir}/")

    # 8.1 生成模型结构图
    model_arch_path = os.path.join(output_dir, "model_architecture.png")
    visualize_model_architecture(model, filename=model_arch_path)

    # 8.2 生成训练历史曲线
    history_path = os.path.join(output_dir, "training_history.png")
    plot_training_history(history, filename=history_path)

    # 8.3 生成混淆矩阵
    confusion_matrix_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(y_test, y_pred_classes, wave_names, filename=confusion_matrix_path)

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    print("\n生成的文件:")
    print("  模型文件:")
    print("    - waveform_classifier_model_adc.keras (Keras模型)")
    print("\n  可视化图表:")
    print(f"    - {model_arch_path} (模型结构图)")
    print(f"    - {history_path} (训练历史曲线)")
    print(f"    - {confusion_matrix_path} (混淆矩阵)")
    print("\n下一步:")
    print("  运行 convert_to_eloquent_adc.py 将模型转换为ESP32格式")


if __name__ == "__main__":
    # 设置随机种子以保证结果可复现
    np.random.seed(42)
    tf.random.set_seed(42)

    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description='波形识别CNN网络训练程序',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 首次训练或交互式选择
  python signal_identify_adc.py

  # 重新训练模型（覆盖现有模型）
  python signal_identify_adc.py --mode retrain

  # 仅生成可视化图表（需要已有模型）
  python signal_identify_adc.py --mode visualize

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
