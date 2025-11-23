#!/usr/bin/env python3
"""
ESP32 TensorFlow Lite 模型转换工具
专门用于将波形识别模型转换为ESP32兼容的TFLite格式

功能:
1. 模型量化 (INT8)
2. 模型优化
3. ESP32兼容性检查
4. 性能测试
5. C/C++数组生成
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import argparse
from pathlib import Path


def load_keras_model(model_path):
    """
    加载Keras模型
    """
    print(f"正在加载模型: {model_path}")

    if not os.path.exists(model_path):
        print(f"✗ 模型文件不存在: {model_path}")
        return None

    try:
        model = keras.models.load_model(model_path)
        print("✓ 模型加载成功")
        return model
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return None


def analyze_model(model):
    """
    分析模型信息
    """
    print("\n" + "="*50)
    print("模型分析")
    print("="*50)

    # 基本信息
    total_params = model.count_params()
    trainable_params = sum([layer.count_params() for layer in model.layers if layer.trainable])

    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"输入形状: {model.input_shape}")
    print(f"输出形状: {model.output_shape}")

    # 层信息
    print(f"\n模型层级 (共{len(model.layers)}层):")
    for i, layer in enumerate(model.layers):
        layer_type = layer.__class__.__name__
        params = layer.count_params()
        output_shape = str(layer.output_shape)
        print(f"  {i+1:2d}. {layer_type:20s} | 参数: {params:6d} | 输出: {output_shape}")

    # 内存占用估算
    model_size_mb = total_params * 4 / (1024 * 1024)  # float32
    print(f"\n内存占用估算:")
    print(f"  FP32模型大小: {model_size_mb:.3f} MB")
    print(f"  量化后估算: {model_size_mb * 0.25:.3f} MB")

    return {
        'total_params': total_params,
        'input_shape': model.input_shape,
        'output_shape': model.output_shape,
        'model_size_mb': model_size_mb
    }


def prepare_representative_dataset(X_data, num_samples=100):
    """
    准备代表性数据集用于量化校准
    """
    print(f"\n准备代表性数据集 (使用{num_samples}个样本)...")

    if X_data is None:
        print("✗ 无法准备代表性数据集")
        return None

    # 随机选择样本
    if len(X_data) > num_samples:
        indices = np.random.choice(len(X_data), num_samples, replace=False)
        X_sample = X_data[indices]
    else:
        X_sample = X_data

    def representative_dataset():
        for i in range(len(X_sample)):
            yield [X_sample[i].astype(np.float32)]

    print("✓ 代表性数据集准备完成")
    return representative_dataset


def convert_to_tflite_quantized(model, representative_dataset=None):
    """
    将模型转换为量化的TFLite格式
    """
    print("\n正在转换为INT8量化TFLite模型...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # 设置优化
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # 设置代表性数据集
    if representative_dataset:
        converter.representative_dataset = representative_dataset
        print("✓ 使用代表性数据集进行量化校准")

    # 设置支持的运算类型
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8  # 纯INT8运算
    ]

    # 设置输入输出类型
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    try:
        # 转换模型
        quantized_tflite_model = converter.convert()
        print("✓ INT8量化转换成功")
        return quantized_tflite_model
    except Exception as e:
        print(f"✗ INT8量化转换失败: {e}")

        # 回退到动态范围量化
        print("\n尝试动态范围量化...")
        try:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            quantized_tflite_model = converter.convert()
            print("✓ 动态范围量化转换成功")
            return quantized_tflite_model
        except Exception as e2:
            print(f"✗ 动态范围量化也失败: {e2}")
            return None


def convert_to_tflite_float(model):
    """
    将模型转换为浮点TFLite格式 (作为对比)
    """
    print("\n正在转换为浮点TFLite模型...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    try:
        tflite_model = converter.convert()
        print("✓ 浮点模型转换成功")
        return tflite_model
    except Exception as e:
        print(f"✗ 浮点模型转换失败: {e}")
        return None


def test_tflite_model(tflite_model, test_data, input_shape, model_type="INT8"):
    """
    测试TFLite模型的性能和准确性
    """
    print(f"\n测试{model_type} TFLite模型...")

    if test_data is None:
        print("✗ 无测试数据，跳过性能测试")
        return None, None

    # 解析测试数据
    if isinstance(test_data, tuple) and len(test_data) == 2:
        X_test, y_test = test_data
    else:
        X_test = test_data
        y_test = None

    # 初始化解释器
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()

    # 获取输入输出详情
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"输入详情: {input_details[0]['shape']}, 类型: {input_details[0]['dtype']}")
    print(f"输出详情: {output_details[0]['shape']}, 类型: {output_details[0]['dtype']}")

    # 测试预测时间
    test_samples = min(100, len(X_test))
    predictions = []

    print(f"\n预测性能测试 (测试{test_samples}个样本)...")

    import time
    start_time = time.time()

    for i in range(test_samples):
        # 准备输入数据
        input_data = X_test[i].astype(np.float32)

        # 如果是INT8模型，需要量化输入
        if model_type == "INT8" and input_details[0]['dtype'] == np.int8:
            # 计算量化参数 (简化版本，实际应用中应使用校准数据)
            input_scale = input_details[0]['quantization'][0]
            input_zero_point = input_details[0]['quantization'][1]
            input_data = input_data / input_scale + input_zero_point
            input_data = np.clip(input_data, -128, 127).astype(np.int8)

        # 重置张量
        interpreter.set_tensor(input_details[0]['index'], input_data.reshape(input_details[0]['shape']))
        interpreter.invoke()

        # 获取输出
        output_data = interpreter.get_tensor(output_details[0]['index'])
        predictions.append(output_data.flatten())

    end_time = time.time()
    total_time = end_time - start_time
    avg_time_per_sample = total_time / test_samples * 1000  # 毫秒

    print(f"总预测时间: {total_time:.3f}秒")
    print(f"平均单样本预测时间: {avg_time_per_sample:.3f}毫秒")
    print(f"预测吞吐量: {test_samples / total_time:.1f} 样本/秒")

    # 如果有真实标签，计算准确率
    if y_test is not None:
        y_pred = np.argmax(predictions, axis=1)
        accuracy = np.mean(y_pred == y_test[:test_samples])
        print(f"测试准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        return avg_time_per_sample, accuracy

    return avg_time_per_sample, None


def save_tflite_model(tflite_model, output_path):
    """
    保存TFLite模型
    """
    try:
        with open(output_path, 'wb') as f:
            f.write(tflite_model)

        file_size = os.path.getsize(output_path)
        print(f"✓ TFLite模型已保存: {output_path}")
        print(f"文件大小: {file_size / 1024:.2f} KB ({file_size / (1024*1024):.3f} MB)")
        return True
    except Exception as e:
        print(f"✗ 保存模型失败: {e}")
        return False


def generate_c_array(tflite_model, array_name, output_path):
    """
    生成C/C++数组格式的模型文件
    """
    print(f"\n生成C数组文件: {output_path}")

    try:
        # 读取模型文件的字节
        if isinstance(tflite_model, str):
            with open(tflite_model, 'rb') as f:
                model_data = f.read()
        else:
            model_data = tflite_model

        # 生成C数组内容
        with open(output_path, 'w') as f:
            f.write(f"/*\n")
            f.write(f" * TensorFlow Lite Model - C Array\n")
            f.write(f" * Array Name: {array_name}\n")
            f.write(f" * Model Size: {len(model_data)} bytes\n")
            f.write(f" * Generated by ESP32 TFLite Converter\n")
            f.write(f" */\n\n")

            f.write(f"#include <stdint.h>\n\n")
            f.write(f"alignas(8) const unsigned char {array_name}[] = {{\n")

            # 每16个字节一行
            for i in range(0, len(model_data), 16):
                chunk = model_data[i:i+16]
                hex_bytes = ', '.join([f'0x{byte:02x}' for byte in chunk])
                f.write(f"    {hex_bytes}")
                if i + 16 < len(model_data):
                    f.write(',')
                f.write('\n')

            f.write(f"}};\n\n")
            f.write(f"const unsigned int {array_name}_len = {len(model_data)};\n")

        print(f"✓ C数组文件已生成: {output_path}")
        return True

    except Exception as e:
        print(f"✗ 生成C数组文件失败: {e}")
        return False


def generate_esp32_example(model_path, array_name, output_path):
    """
    生成ESP32使用示例代码
    """
    example_code = f'''/*
 * ESP32 TensorFlow Lite 推理示例
 * 使用模型: {array_name}
 */

#include <Arduino.h>
#include "TensorFlowLite_ESP32.h"
#include "model_data.h"  // 包含模型数组

// 全局变量
tflite::MicroInterpreter* interpreter = nullptr;
tflite::MicroErrorReporter* error_reporter = nullptr;
constexpr int kTensorPoolSize = 16 * 1024;  // 根据模型大小调整

// 模型输入输出缓冲区
float input_buffer[{model_path.input_shape[1]}];
float output_buffer[6];  // 6个类别

void setup() {{
    Serial.begin(115200);
    Serial.println("ESP32 波形识别系统启动...");

    // 初始化TensorFlow Lite
    error_reporter = new tflite::MicroErrorReporter();

    // 获取模型
    const tflite::Model* model = tflite::GetModel({array_name});
    if (model->version() != TFLITE_SCHEMA_VERSION) {{
        TF_LITE_REPORT_ERROR(error_reporter,
            "模型版本不匹配: provided=%d, expected=%d",
            model->version(), TFLITE_SCHEMA_VERSION);
        return;
    }}

    // 设置操作
    static tflite::AllOpsResolver resolver;

    // 创建解释器
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_pool, kTensorPoolSize, error_reporter);
    interpreter = &static_interpreter;

    // 分配张量
    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {{
        TF_LITE_REPORT_ERROR(error_reporter, "张量分配失败");
        return;
    }}

    // 获取输入输出张量
    TfLiteTensor* input = interpreter->input(0);
    TfLiteTensor* output = interpreter->output(0);

    Serial.println("模型初始化完成");
    Serial.print("输入大小: ");
    Serial.println(input->bytes);
    Serial.print("输出大小: ");
    Serial.println(output->bytes);
}}

void loop() {{
    // 模拟ADC数据采集 (这里用随机数据代替)
    for (int i = 0; i < {model_path.input_shape[1]}; i++) {{
        input_buffer[i] = (float)random(-1000, 1000) / 1000.0;  // 归一化数据
    }}

    // 设置输入数据
    TfLiteTensor* input = interpreter->input(0);
    memcpy(input->data.f, input_buffer, sizeof(input_buffer));

    // 运行推理
    TfLiteStatus invoke_status = interpreter->Invoke();
    if (invoke_status != kTfLiteOk) {{
        TF_LITE_REPORT_ERROR(error_reporter, "推理失败");
        return;
    }}

    // 获取输出结果
    TfLiteTensor* output = interpreter->output(0);
    memcpy(output_buffer, output->data.f, sizeof(output_buffer));

    // 找到最大概率的类别
    int predicted_class = 0;
    float max_probability = output_buffer[0];

    for (int i = 1; i < 6; i++) {{
        if (output_buffer[i] > max_probability) {{
            max_probability = output_buffer[i];
            predicted_class = i;
        }}
    }}

    // 输出结果
    const char* class_names[] = {{
        "正弦波", "方波", "三角波", "锯齿波", "AM调制", "脉冲波"
    }};

    Serial.print("识别结果: ");
    Serial.print(class_names[predicted_class]);
    Serial.print(" (概率: ");
    Serial.print(max_probability * 100, 1);
    Serial.println("%)");

    delay(1000);  // 每秒检测一次
}}
'''

    try:
        with open(output_path, 'w') as f:
            f.write(example_code)
        print(f"✓ ESP32示例代码已生成: {output_path}")
        return True
    except Exception as e:
        print(f"✗ 生成示例代码失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='ESP32 TensorFlow Lite 模型转换工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  python convert_to_esp32_tflite.py --model esp32_optimized_model.keras
  python convert_to_esp32_tflite.py --model esp32_optimized_model.keras --test-data
        '''
    )

    parser.add_argument('--model', '-m', required=True,
                       help='输入的Keras模型文件路径')
    parser.add_argument('--output', '-o', default=None,
                       help='输出文件前缀 (默认: 模型文件名)')
    parser.add_argument('--test-data', '-t', default=None,
                       help='测试数据文件路径 (.npy格式)')
    parser.add_argument('--only-quantized', action='store_true',
                       help='仅生成量化模型')
    parser.add_argument('--generate-c-array', action='store_true',
                       help='生成C/C++数组文件')
    parser.add_argument '--generate-esp32-example', action='store_true',
                       help='生成ESP32使用示例代码')

    args = parser.parse_args()

    # 检查输入文件
    if not os.path.exists(args.model):
        print(f"✗ 模型文件不存在: {args.model}")
        return 1

    # 设置输出文件名
    if args.output is None:
        model_path = Path(args.model)
        output_prefix = model_path.stem
    else:
        output_prefix = args.output

    print("="*60)
    print("ESP32 TensorFlow Lite 模型转换工具")
    print("="*60)

    # 加载模型
    model = load_keras_model(args.model)
    if model is None:
        return 1

    # 分析模型
    model_info = analyze_model(model)

    # 加载测试数据 (如果提供)
    X_test = None
    if args.test_data and os.path.exists(args.test_data):
        try:
            X_test = np.load(args.test_data)
            print(f"✓ 测试数据加载成功: {X_test.shape}")
        except Exception as e:
            print(f"✗ 测试数据加载失败: {e}")

    # 准备代表性数据集
    representative_dataset = None
    if X_test is not None:
        representative_dataset = prepare_representative_dataset(X_test)

    # 创建输出目录
    output_dir = "esp32_tflite_models"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ 创建输出目录: {output_dir}")

    print(f"\n开始模型转换...")

    # 转换为量化模型
    quantized_model = convert_to_tflite_quantized(model, representative_dataset)
    if quantized_model is not None:
        quantized_path = os.path.join(output_dir, f"{output_prefix}_quant.tflite")
        save_tflite_model(quantized_model, quantized_path)

        # 测试量化模型
        test_tflite_model(quantized_model, X_test, model_info['input_shape'], "INT8")

        # 生成C数组
        if args.generate_c_array:
            c_array_path = os.path.join(output_dir, f"{output_prefix}_quant.c")
            generate_c_array(quantized_model, f"{output_prefix}_quant_model", c_array_path)

    # 转换为浮点模型 (如果不需要仅量化)
    if not args.only_quantized:
        float_model = convert_to_tflite_float(model)
        if float_model is not None:
            float_path = os.path.join(output_dir, f"{output_prefix}_float.tflite")
            save_tflite_model(float_model, float_path)

            # 测试浮点模型
            test_tflite_model(float_model, X_test, model_info['input_shape'], "FLOAT")

    # 生成ESP32示例代码
    if args.generate_esp32_example:
        example_path = os.path.join(output_dir, f"{output_prefix}_esp32_example.cpp")
        generate_esp32_example(model_info, f"{output_prefix}_quant_model", example_path)

    print("\n" + "="*60)
    print("转换完成!")
    print("="*60)

    print(f"\n生成的文件:")
    print(f"  输出目录: {output_dir}/")
    if quantized_model:
        print(f"    - {output_prefix}_quant.tflite (INT8量化模型)")
        if args.generate_c_array:
            print(f"    - {output_prefix}_quant.c (C数组文件)")
    if not args.only_quantized:
        print(f"    - {output_prefix}_float.tflite (浮点模型)")
    if args.generate_esp32_example:
        print(f"    - {output_prefix}_esp32_example.cpp (ESP32示例代码)")

    print(f"\nESP32部署建议:")
    print(f"  1. 优先使用INT8量化模型以减少内存占用")
    print(f"  2. 使用C数组格式可直接嵌入固件中")
    print(f"  3. 根据实际性能需求调整tensor_pool大小")
    print(f"  4. 参考示例代码进行集成开发")

    return 0


if __name__ == "__main__":
    sys.exit(main())