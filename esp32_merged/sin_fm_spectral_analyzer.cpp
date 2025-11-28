/**
 * ESP32 Sin/FM频谱分析器实现
 */

#include "sin_fm_spectral_analyzer.h"

SinFmSpectralAnalyzer::SinFmSpectralAnalyzer() : arduinoFFT(fft_real, fft_imag, SIGNAL_LENGTH, (double)SAMPLE_RATE, false) {
    // 构造函数 - 初始化ArduinoFFT对象
    // 使用默认参数：1024点FFT，65MHz采样率，不使用窗口函数

#if DEBUG_UART0
    Serial.println("[调试] ArduinoFFT频谱分析器初始化完成");
#endif
}

float SinFmSpectralAnalyzer::calculateMean(float* data, int length) {
    if (length <= 0) return 0.0f;

    float sum = 0.0f;
    for (int i = 0; i < length; i++) {
        sum += data[i];
    }
    return sum / length;
}

float SinFmSpectralAnalyzer::calculateStd(float* data, int length, float mean) {
    if (length <= 0) return 0.0f;

    float sum_sq = 0.0f;
    for (int i = 0; i < length; i++) {
        float diff = data[i] - mean;
        sum_sq += diff * diff;
    }
    return sqrtf(sum_sq / length);
}

void SinFmSpectralAnalyzer::preprocessSignal(float* signal, int length) {
    // 去直流分量
    float mean = calculateMean(signal, length);
    for (int i = 0; i < length; i++) {
        signal[i] -= mean;
    }

    // 归一化
    float max_abs = 0.0f;
    for (int i = 0; i < length; i++) {
        float abs_val = fabsf(signal[i]);
        if (abs_val > max_abs) max_abs = abs_val;
    }

    if (max_abs > 0.0f) {
        for (int i = 0; i < length; i++) {
            signal[i] /= max_abs;
        }
    }
}

void SinFmSpectralAnalyzer::computeFFT(float* signal) {
    // 使用ArduinoFFT库进行高性能FFT计算
    // 复制信号到FFT缓冲区
    for (int i = 0; i < SIGNAL_LENGTH; i++) {
        fft_real[i] = (double)signal[i];
        fft_imag[i] = 0.0;
    }

    // 应用汉明窗并计算FFT
    arduinoFFT.windowing(FFTWindow::Hamming, FFTDirection::Forward);
    arduinoFFT.compute(FFTDirection::Forward);

    // 计算幅度谱 (只取前半部分，实数信号的对称性)
    for (int i = 0; i < SIGNAL_LENGTH/2; i++) {
        magnitude[i] = (float)sqrt(fft_real[i] * fft_real[i] + fft_imag[i] * fft_imag[i]);
    }
}

float SinFmSpectralAnalyzer::findCarrierFrequency(float& carrier_magnitude) {
    // 跳过DC分量，找最大功率频率
    float max_magnitude = 0.0f;
    int peak_bin = 1;  // 跳过DC分量

    for (int i = 1; i < SIGNAL_LENGTH/2; i++) {
        if (magnitude[i] > max_magnitude) {
            max_magnitude = magnitude[i];
            peak_bin = i;
        }
    }

    carrier_magnitude = max_magnitude;
    return (float)peak_bin * FREQ_RESOLUTION;
}

float SinFmSpectralAnalyzer::calculateSpectralPurity(int peak_bin, float carrier_magnitude) {
    // 使用ArduinoFFT库的简化频谱纯度计算
    float carrier_power = carrier_magnitude * carrier_magnitude;

    // 计算整个频谱的总功率（不包括DC分量）
    float total_power = 0.0f;
    for (int i = 1; i < SIGNAL_LENGTH/2; i++) {
        total_power += magnitude[i] * magnitude[i];
    }

    if (total_power <= 0.0f) return 0.0f;

    // 频谱纯度 = 载波功率 / 总功率
    float spectral_purity = carrier_power / total_power;

#if DEBUG_UART0
    Serial.printf("    [调试] 频谱纯度: %.3f\n", spectral_purity);
#endif

    return min(1.0f, spectral_purity);
}

float SinFmSpectralAnalyzer::calculateModulationDepth(int peak_bin) {
    // 计算边带功率
    int window_size = 5;
    int start_bin = max(1, peak_bin - window_size);
    int end_bin = min(SIGNAL_LENGTH/2 - 1, peak_bin + window_size);

    float total_power = 0.0f;
    for (int i = start_bin; i <= end_bin; i++) {
        total_power += magnitude[i] * magnitude[i];
    }

    float carrier_power = magnitude[peak_bin] * magnitude[peak_bin];
    float sideband_power = total_power - carrier_power;

    // 调制深度估计
    if (total_power > 0.0f) {
        float modulation_depth = min(1.0f, sideband_power / total_power * 2.0f);
        return modulation_depth;
    }
    return 0.0f;
}

float SinFmSpectralAnalyzer::calculateTimeDomainStability(float* signal) {
    // 简化的过零点检测和频率稳定性计算
    int crossings = 0;
    for (int i = 1; i < SIGNAL_LENGTH; i++) {
        if ((signal[i] >= 0.0f && signal[i-1] < 0.0f) ||
            (signal[i] < 0.0f && signal[i-1] >= 0.0f)) {
            crossings++;
        }
    }

    if (crossings < 10) return 999.0f;  // 稳定性很差

    // 计算瞬时频率变化
    float* inst_freq = (float*)malloc((crossings - 1) * sizeof(float));
    if (!inst_freq) return 999.0f;

    for (int i = 0; i < crossings - 1; i++) {
        // 需要找到实际的过零点位置
        // 这里简化处理，假设过零点均匀分布
        float half_period_samples = (float)SIGNAL_LENGTH / crossings;
        float full_period_samples = half_period_samples * 2.0f;
        inst_freq[i] = SAMPLE_RATE / full_period_samples;
    }

    // 计算稳定性系数
    float mean_freq = calculateMean(inst_freq, crossings - 1);
    float std_freq = calculateStd(inst_freq, crossings - 1, mean_freq);
    float stability_coeff = std_freq / mean_freq;

    free(inst_freq);
    return stability_coeff;
}

SignalClassification SinFmSpectralAnalyzer::identifySignal(float* signal) {
    SignalClassification result = {SIGNAL_UNKNOWN, 0.0f, 0.0f, 0.0f, false};

    // 1. 预处理
    preprocessSignal(signal, SIGNAL_LENGTH);

    // 2. FFT分析
    computeFFT(signal);

    // 3. 找到载波频率
    float carrier_magnitude = 0.0f;
    result.carrier_frequency = findCarrierFrequency(carrier_magnitude);
    result.spectral_purity = calculateSpectralPurity(1, carrier_magnitude); // 重新计算

    // 4. 频率合理性检查
    if (result.carrier_frequency < 500000.0f || result.carrier_frequency > 50000000.0f) {
        return result;  // 频率超出合理范围
    }

    // 5. 重新计算准确的频谱纯度
    int peak_bin = (int)(result.carrier_frequency / FREQ_RESOLUTION);
    result.spectral_purity = calculateSpectralPurity(peak_bin, carrier_magnitude);

    // 6. 调制特征分析
    float modulation_depth = calculateModulationDepth(peak_bin);

    // 7. 时域稳定性验证
    float time_stability = calculateTimeDomainStability(signal);

    // 8. 分类决策 - 基于Python算法的逻辑
    // 根据载波频率自适应调整纯度阈值
    float purity_threshold = 0.50f;  // 修正：降低默认阈值，避免误判

    // 高频信号需要更高的纯度要求（阈值降低）
    if (result.carrier_frequency > 2000000.0f) {  // > 2MHz
        purity_threshold = 0.40f;
    } else if (result.carrier_frequency > 5000000.0f) {  // > 5MHz
        purity_threshold = 0.35f;  // 修正：高频降低阈值
    } else if (result.carrier_frequency > 8000000.0f) {  // > 8MHz
        purity_threshold = 0.30f;  // 修正：高频进一步降低
    }

    // 调试信息：输出频谱分析关键数据
    Serial.printf("  载波频率: %.2f MHz\n", result.carrier_frequency / 1000000.0f);
    Serial.printf("  频谱纯度: %.3f\n", result.spectral_purity);
    Serial.printf("  纯度阈值: %.3f\n", purity_threshold);

    // 主要基于频谱纯度判断
    if (result.spectral_purity > purity_threshold) {
        result.type = SIGNAL_SINE;
        result.confidence = min(0.95f, result.spectral_purity);

        // 时域稳定性验证
        float stability_threshold = 0.02f;
        if (result.carrier_frequency > 2000000.0f) {
            stability_threshold = 0.03f;
        } else if (result.carrier_frequency > 5000000.0f) {
            stability_threshold = 0.05f;
        }

        if (time_stability < stability_threshold) {
            result.confidence = min(0.98f, result.confidence + 0.05f);
        }
    }
    else if (result.spectral_purity < 0.40f) {
        result.type = SIGNAL_FM;
        result.confidence = min(0.95f, 1.0f - result.spectral_purity + 0.1f);

        if (modulation_depth > 0.1f) {
            result.confidence = min(0.95f, result.confidence + 0.05f);
        }
    }
    else {
        // 中间情况：综合评分
        int fm_score = 0;
        int sine_score = 0;

        // 调制深度评分
        if (modulation_depth > 0.3f) {
            fm_score += 2;
        } else if (modulation_depth > 0.2f) {
            fm_score += 1;
        }

        // 时域稳定性评分
        float stability_threshold_low = 0.02f;
        float stability_threshold_high = 0.08f;
        if (result.carrier_frequency > 2000000.0f) {
            stability_threshold_low = 0.03f;
            stability_threshold_high = 0.10f;
        } else if (result.carrier_frequency > 5000000.0f) {
            stability_threshold_low = 0.05f;
            stability_threshold_high = 0.12f;
        }

        if (time_stability < stability_threshold_low) {
            sine_score += 2;
        } else if (time_stability < stability_threshold_high) {
            sine_score += 1;
        } else if (time_stability > stability_threshold_high + 0.02f) {
            fm_score += 1;
        }

        // 频谱纯度倾向
        if (result.spectral_purity > 0.75f) {
            sine_score += 1;
        } else {
            fm_score += 1;
        }

        // 最终决策
        if (sine_score > fm_score) {
            result.type = SIGNAL_SINE;
            result.confidence = 0.65f;
        } else {
            result.type = SIGNAL_FM;
            result.confidence = 0.55f;
        }
    }

    // 9. 可靠性检查
    float samples_per_period = (float)SAMPLE_RATE / result.carrier_frequency;
    result.is_reliable = (samples_per_period >= 4.0f) &&
                        (result.carrier_frequency >= 100000.0f) &&
                        (result.carrier_frequency <= 20000000.0f) &&
                        (result.spectral_purity >= 0.1f);

    return result;
}

const char* SinFmSpectralAnalyzer::identifySimple(float* signal, float* confidence) {
    SignalClassification result = identifySignal(signal);

    if (confidence) {
        *confidence = result.confidence;
    }

    switch (result.type) {
        case SIGNAL_SINE:
            return "SINE";
        case SIGNAL_FM:
            return "FM";
        default:
            return "UNKNOWN";
    }
}

void SinFmSpectralAnalyzer::printAnalysisDetails(SignalClassification& result) {
    Serial.println("=== Sin/FM 频谱分析结果 ===");

    const char* type_str;
    switch (result.type) {
        case SIGNAL_SINE: type_str = "正弦波 (SINE)"; break;
        case SIGNAL_FM: type_str = "FM调制波 (FM)"; break;
        default: type_str = "未知 (UNKNOWN)"; break;
    }

    Serial.printf("信号类型: %s\n", type_str);
    Serial.printf("置信度: %.3f\n", result.confidence);
    Serial.printf("载波频率: %.2f MHz\n", result.carrier_frequency / 1000000.0f);
    Serial.printf("频谱纯度: %.3f\n", result.spectral_purity);
    Serial.printf("信号可靠性: %s\n", result.is_reliable ? "是" : "否");

    float samples_per_period = (float)SAMPLE_RATE / result.carrier_frequency;
    Serial.printf("每周期采样点: %.1f\n", samples_per_period);
    Serial.println("========================");
}