import numpy as np
import tensorflow as tf
from tensorflow import keras

# 加载现有轻量级模型
print("加载模型...")
model = keras.models.load_model('waveform_classifier_model_adc.keras')

print("模型架构:")
model.summary()

# 转换为 TFLite (不量化，EloquentTinyML 需要 FLOAT32)
print("\n转换为 FLOAT32 TFLite 模型（EloquentTinyML 兼容）...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 不使用量化
converter.optimizations = []

# 转换
tflite_model = converter.convert()

# 保存
tflite_path = 'waveform_model_eloquent_adc.tflite'
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"TFLite 模型已保存: {tflite_path}")
print(f"模型大小: {len(tflite_model) / 1024:.2f} KB")

# 生成 EloquentTinyML 格式的 C 数组
print("\n生成 EloquentTinyML 兼容的头文件...")

c_code = f"""// EloquentTinyML 模型数据
// 波形识别 CNN 模型 (12位ADC + 调制波形)
// 生成时间: 自动生成

#pragma once
#include <cstdarg>

namespace Eloquent {{
    namespace TinyML {{
        namespace Models {{
            const unsigned char waveform_model[] = {{"""

# 生成字节数组
hex_array = []
for i, byte in enumerate(tflite_model):
    if i % 12 == 0:
        hex_array.append("\n                ")
    hex_array.append(f"0x{byte:02x}, ")

hex_string = ''.join(hex_array).rstrip(', ')
c_code += hex_string

c_code += f"""
            }};
            const unsigned int waveform_model_len = {len(tflite_model)};
        }}
    }}
}}

// 模型配置
const int kModelInputSize = 1024;
const int kModelOutputSize = 7;
const char* kWaveformLabels[7] = {{
    "Sine Wave",        // 0 - 正弦波
    "Square Wave",      // 1 - 方波
    "Triangle Wave",    // 2 - 三角波
    "Sawtooth Wave",    // 3 - 锯齿波
    "AM Modulation",    // 4 - AM调制波
    "FM Modulation",    // 5 - FM调制波
    "Pulse Wave"        // 6 - 脉冲波
}};
"""

with open('waveform_model_eloquent.h', 'w', encoding='utf-8') as f:
    f.write(c_code)

print(f"EloquentTinyML 头文件已保存: waveform_model_eloquent.h")
print(f"模型大小: {len(tflite_model) / 1024:.2f} KB")
print("\n完成！现在可以在 ESP32 上使用 EloquentTinyML 库")
print("\n模型输入:")
print("  - 1024个两字节整数 (0-4095)")
print("  - 需要归一化处理（减均值除标准差）")
print("\n模型输出:")
print("  - 7个类别的概率值")
