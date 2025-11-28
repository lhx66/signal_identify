/**
 * ESP32 Sin/FM频谱分析器
 * 基于65MHz采样率的频谱分析算法
 * 用于在主模型识别为正弦波后，进一步区分正弦波和FM调制波
 */

#ifndef SIN_FM_SPECTRAL_ANALYZER_H
#define SIN_FM_SPECTRAL_ANALYZER_H

#include <Arduino.h>
#include <math.h>
#include "arduinoFFT.h"

#ifndef max
#define max(a,b) ((a) > (b) ? (a) : (b))
#endif

#ifndef min
#define min(a,b) ((a) < (b) ? (a) : (b))
#endif

// 配置常量
#define SAMPLE_RATE 65000000UL     // 65MHz采样率
#define SIGNAL_LENGTH 1024          // 信号长度
#define FREQ_RESOLUTION 63477UL     // 频率分辨率 (65MHz/1024)

// 识别结果类型
enum SignalType {
    SIGNAL_UNKNOWN = 0,
    SIGNAL_SINE = 1,
    SIGNAL_FM = 2
};

// 识别结果结构
struct SignalClassification {
    SignalType type;
    float confidence;
    float carrier_frequency;
    float spectral_purity;
    bool is_reliable;
};

class SinFmSpectralAnalyzer {
private:
    // 内部缓冲区 - 使用double类型以匹配ArduinoFFT库要求
    double fft_real[SIGNAL_LENGTH];
    double fft_imag[SIGNAL_LENGTH];
    float fft_window[SIGNAL_LENGTH];  // 窗口函数
    float magnitude[SIGNAL_LENGTH];   // 幅度谱数组

    // ArduinoFFT对象声明 - 使用double类型
    ArduinoFFT<double> arduinoFFT;

    // 辅助函数
    float calculateMean(float* data, int length);
    float calculateStd(float* data, int length, float mean);
    void preprocessSignal(float* signal, int length);
    void computeFFT(float* signal);
    float findCarrierFrequency(float& carrier_magnitude);
    float calculateSpectralPurity(int peak_bin, float carrier_magnitude);
    float calculateModulationDepth(int peak_bin);
    float calculateTimeDomainStability(float* signal);

public:
    SinFmSpectralAnalyzer();

    // 主要识别函数
    SignalClassification identifySignal(float* signal);

    // 调试输出
    void printAnalysisDetails(SignalClassification& result);

    // 简化版本：直接返回字符串类型
    const char* identifySimple(float* signal, float* confidence = nullptr);

#if DEBUG_UART0
    void debugPrint(const char* message, float value = -1.0f);
#endif
};

#endif // SIN_FM_SPECTRAL_ANALYZER_H