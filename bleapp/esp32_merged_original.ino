/**
 * ESP32 FPGA示波器蓝牙透传 + 波形识别系统
 *
 * 功能1: BLE-UART透传 - FPGA示波器命令转发（纯转发，不处理协议）
 * 功能2: 波形识别 - 使用 EloquentTinyML 进行推理
 *
 * 系统特性：
 *   - 所有功能常驻运行，无需模式切换
 *   - FPGA命令透传: 上位机 <-> BLE <-> ESP32 <-> UART <-> FPGA（双向透传）
 *   - 波形识别: UART波形数据 -> ESP32 ML识别 -> BLE返回结果（常驻监控）
 *   - 智能调度: 波形识别自动避让BLE通信，确保不影响命令传输
 */

// ========================================
// 系统头文件 - 必须最先包含
// ========================================
#include <Arduino.h>
#include <cstring>

// ========================================
// 蓝牙通信相关头文件 - 在TensorFlow之前包含
// ========================================
#include <BLE2902.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>

// ========================================
// 波形识别相关头文件
// ========================================
#include "waveform_model_eloquent.h"
#include <tflm_esp32.h>
#include <eloquent_tinyml.h>

// Sin/FM模型数据 - 直接包含
#include "sin_fm_classifier_new.h"

// ========================================
// BLE配置
// ========================================
#define SERVICE_UUID        "f2e543ec-24cf-4cec-ab99-26a57f59966d"
#define CHARACTERISTIC_UUID "dbeea5eb-7770-4c67-8bb5-f8b4c0cf191a"
#define WAVEFORM_UUID       "a1b2c3d4-e5f6-7890-abcd-ef1234567890"  // 波形数据传输特征值UUID

// ========================================
// TensorFlow Lite 配置
// ========================================
#define ARENA_SIZE 60000   // 进一步减少主模型内存

// ========================================
// Sin/FM识别模型配置
// ========================================
#define ARENA_SIZE_SIN_FM 40000   // 大幅减少Sin/FM模型内存

// ========================================
// 系统状态定义（移除模式区分，所有功能常驻运行）
// ========================================

// ========================================
// 波形识别协议定义（参考FPGA指令格式）
// ========================================
#define WAVEFORM_RESULT_CMD 0x80  // 波形识别结果命令码

// 波形数据接收协议
#define WAVEFORM_FRAME_HEADER1 0xAA  // 帧头第一字节
#define WAVEFORM_FRAME_HEADER2 0x55  // 帧头第二字节
#define WAVEFORM_FRAME_TAIL    0x0D  // 帧尾
// 帧格式: AA 55 [DATA...2048字节] 0D
// 总长度: 2 + 2048 + 1 = 2051字节

// ========================================
// 波形数据BLE转发协议
// ========================================
#define WAVEFORM_BLE_HEADER 0xBB  // 波形数据转发帧头
#define WAVEFORM_BLE_DATA_SIZE 16   // 每个BLE包的数据大小（减小以适应BLE MTU限制）
#define WAVEFORM_BLE_TOTAL_PACKETS (kTotalInputBytes / WAVEFORM_BLE_DATA_SIZE)  // 总包数：2048/16=128包
// 协议格式: [0xBB] [包号] [16字节数据]

// 帧格式: AA 55 [LEN] [CMD] [CLASS] [CONF_H] [CONF_L] [CHECKSUM] 0D
// - LEN: 命令+数据长度 (0x04 = CMD + CLASS + CONF_H + CONF_L)
// - CMD: 0x80 (波形识别结果)
// - CLASS: 1/2/3/4 (正弦/方波/三角/锯齿)
// - CONF_H, CONF_L: 置信度 (0-10000, 如9987表示99.87%)
// - CHECKSUM: LEN ^ CMD ^ CLASS ^ CONF_H ^ CONF_L

// ========================================
// UART1引脚配置（与FPGA通信）
// ========================================
#define UART1_TX_PIN 15  // UART1 发送引脚
#define UART1_RX_PIN 14  // UART1 接收引脚

// ========================================
// UART2引脚配置（串口转发功能）
// ========================================
#define UART2_TX_PIN 11  // UART2 发送引脚
#define UART2_RX_PIN 12  // UART2 接收引脚

// ========================================
// 配置参数
// ========================================
// 所有功能常驻运行，无需模式切换

// ========================================
// 全局变量
// ========================================
// 系统状态标志
volatile bool systemInitialized = false;  // 系统初始化完成标志

// TensorFlow模型 - 移除操作符数量限制
Eloquent::TF::Sequential<50, ARENA_SIZE> tf;

// Sin/FM识别模型 - 移除操作符数量限制
Eloquent::TF::Sequential<50, ARENA_SIZE_SIN_FM> sinFmTf;

// 波形识别数据缓冲区
// 1024个样本，每个样本2字节（12位ADC，范围0-4095）
const int kBytesPerSample = 2;
const int kTotalInputBytes = kModelInputSize * kBytesPerSample;  // 2048字节
float sampleBuffer[kModelInputSize];
uint16_t adcBuffer[kModelInputSize];  // 存储ADC值（0-4095）
uint8_t byteBuffer[kTotalInputBytes];
int bytesReceived = 0;
bool dataReady = false;

// BLE相关
BLECharacteristic* pCharacteristic;
BLECharacteristic* pWaveformCharacteristic;  // 波形数据传输特征值
bool deviceConnected = false;
bool oldDeviceConnected = false;

// 波形数据BLE转发相关
volatile bool waveformDataReady = false;   // 波形数据准备转发标志
unsigned long lastWaveformTime = 0;         // 上次波形接收时间
const unsigned long WAVEFORM_MIN_INTERVAL = 1000; // 波形转发最小间隔1秒

// UART缓冲区（用于命令模式透传）
#define UART_BUFFER_SIZE 512
uint8_t uartBuffer[UART_BUFFER_SIZE];
int uartBufferIndex = 0;

// 波形数据接收状态机
enum WaveformRxState {
  WAIT_HEADER1,    // 等待帧头第一字节 0xAA
  WAIT_HEADER2,    // 等待帧头第二字节 0x55
  RECEIVING_DATA,  // 接收数据
  WAIT_TAIL        // 等待帧尾 0x0D
};
volatile WaveformRxState rxState = WAIT_HEADER1;
volatile int waveformBytesReceived = 0;

// BLE指令去重机制
#define DEDUP_BUFFER_SIZE 128
uint8_t lastBLECommand[DEDUP_BUFFER_SIZE];
size_t lastBLECommandLen = 0;
unsigned long lastBLECommandTime = 0;
#define DEDUP_TIME_WINDOW 300  // 300ms内的重复指令将被过滤

// FreeRTOS任务句柄
TaskHandle_t bleTaskHandle = NULL;
TaskHandle_t waveformTaskHandle = NULL;

// 互斥锁（保护UART1访问）
SemaphoreHandle_t serialMutex;

// ========================================
// 函数前向声明
// ========================================
void flushUARTBuffer();
void resetWaveformReceiver();
void forwardUART0toFPGA();
void forwardUART2toUART1();
void receiveWaveformData();
void processWaveform();

// 波形数据BLE转发相关函数
void forwardWaveformDataToBLE();

// 初始化函数
bool initTensorFlow();
void initBLE();

// Sin/FM模型初始化
bool initSinFmTensorFlow();

// Sin/FM二级识别函数
int classifySinFm(float* sampleBuffer, float* outConfidence);

// ========================================
// BLE回调类
// ========================================
class MyServerCallbacks: public BLEServerCallbacks {
    void onConnect(BLEServer* pServer) {
      deviceConnected = true;
    }

    void onDisconnect(BLEServer* pServer) {
      deviceConnected = false;
    }
};

class MyCallbacks: public BLECharacteristicCallbacks {
    void onWrite(BLECharacteristic *pCharacteristic) {
      uint8_t* pData = pCharacteristic->getData();
      size_t len = pCharacteristic->getValue().length();

      if (len > 0) {
        // 更新BLE活动时间戳，用于波形识别任务的智能调度
        lastBLECommandTime = millis();

        // 所有数据都转发到UART（FPGA），无需模式切换
        forwardToUART(pData, len);
      }
    }

    void forwardToUART(uint8_t* data, size_t len) {
      // BLE指令去重检查
      unsigned long currentTime = millis();
      bool isDuplicate = false;

      // 检查是否为重复指令（相同数据且在时间窗口内）
      if (len == lastBLECommandLen && len <= DEDUP_BUFFER_SIZE) {
        if ((currentTime - lastBLECommandTime) < DEDUP_TIME_WINDOW) {
          // 比较数据内容
          bool dataMatch = true;
          for (size_t i = 0; i < len; i++) {
            if (data[i] != lastBLECommand[i]) {
              dataMatch = false;
              break;
            }
          }
          if (dataMatch) {
            isDuplicate = true;
            // 减少调试信息：注释掉重复指令提示
            // Serial.print("[去重] 过滤重复指令, 长度: ");
            // Serial.print(len);
            // Serial.print(" bytes, 间隔: ");
            // Serial.print(currentTime - lastBLECommandTime);
            // Serial.println(" ms");
          }
        }
      }

      // 如果不是重复指令，则转发到UART
      if (!isDuplicate) {
        // 更新去重缓存
        if (len <= DEDUP_BUFFER_SIZE) {
          memcpy(lastBLECommand, data, len);
          lastBLECommandLen = len;
          lastBLECommandTime = currentTime;
        }

        // 转发到UART1（FPGA）
        if (xSemaphoreTake(serialMutex, 100 / portTICK_PERIOD_MS)) {
          Serial1.write(data, len);
          Serial1.flush();
          xSemaphoreGive(serialMutex);
        }
      }
    }
};

// ========================================
// BLE通信任务 - 处理蓝牙和UART透传
// ========================================
void bleTask(void *parameter) {
  while (true) {
    // 处理连接状态变化
    if (!deviceConnected && oldDeviceConnected) {
      delay(500);
      BLEDevice::startAdvertising();
      oldDeviceConnected = deviceConnected;
    }

    if (deviceConnected && !oldDeviceConnected) {
      oldDeviceConnected = deviceConnected;
    }

    // 所有功能常驻运行，无需模式切换

    // UART2到UART1转发（始终运行）
    forwardUART2toUART1();

    // UART0命令转发到FPGA
    forwardUART0toFPGA();

    // 常驻监控波形数据
    receiveWaveformData();

    vTaskDelay(10 / portTICK_PERIOD_MS);
  }
}

// ========================================
// 波形识别任务 - 常驻机器学习推理
// ========================================
void waveformTask(void *parameter) {
  unsigned long lastProcessTime = 0;
  const unsigned long PROCESS_INTERVAL = 50; // 50ms处理间隔，保证响应性

  while (true) {
    unsigned long currentTime = millis();

    // 常驻处理波形数据
    if (dataReady && (currentTime - lastProcessTime >= PROCESS_INTERVAL)) {
      // 智能调度：等待BLE空闲时处理，避免冲突
      if (!deviceConnected || (currentTime - lastBLECommandTime) > 100) {
          // 直接处理波形数据，不使用互斥锁
        // dataReady和byteBuffer只在这里被重置，不会有竞争条件
        processWaveform();

        // 转发波形数据到BLE
        if (waveformDataReady && deviceConnected) {
          Serial.println("[调试] 准备转发波形数据");
          forwardWaveformDataToBLE();
          waveformDataReady = false;
        } else if (waveformDataReady) {
          Serial.println("[调试] 波形数据准备就绪但BLE设备未连接");
          waveformDataReady = false;
        }

        resetWaveformReceiver();
        lastProcessTime = currentTime;
      }
    }

    // 适度的休眠时间，平衡响应性和资源占用
    vTaskDelay(10 / portTICK_PERIOD_MS);
  }
}

// ========================================
// 初始化函数
// ========================================
void setup() {
  // 初始化串口0（用于调试输出）
  Serial.begin(115200);
  delay(2000);

  Serial.println("ESP32波形识别系统启动...");

  // 初始化UART1（用于波形数据接收）
  Serial1.begin(115200, SERIAL_8N1, UART1_RX_PIN, UART1_TX_PIN);

  // 初始化UART2（串口转发功能）
  Serial2.begin(115200, SERIAL_8N1, UART2_RX_PIN, UART2_TX_PIN);

  // 创建互斥锁
  serialMutex = xSemaphoreCreateMutex();

  // 初始化TensorFlow模型
  bool tfInitialized = initTensorFlow();

  if (!tfInitialized) {
    Serial.println("[错误] TensorFlow初始化失败");
  }

  // 初始化Sin/FM识别模型
  bool sinFmTfInitialized = initSinFmTensorFlow();

  if (!sinFmTfInitialized) {
    Serial.println("[错误] Sin/FM TensorFlow初始化失败");
  }

  // 初始化BLE
  initBLE();

  // 创建FreeRTOS任务
  xTaskCreatePinnedToCore(
    bleTask,
    "BLE_Task",
    12288,
    NULL,
    3,
    &bleTaskHandle,
    0
  );

  xTaskCreatePinnedToCore(
    waveformTask,
    "Waveform_Task",
    12288,
    NULL,
    2,
    &waveformTaskHandle,
    1
  );

  Serial.println("系统就绪");

  // 标记系统初始化完成
  systemInitialized = true;
}

void loop() {
  // 主循环空闲，所有工作由FreeRTOS任务完成
  vTaskDelay(1000 / portTICK_PERIOD_MS);
}

// ========================================
// TensorFlow初始化
// ========================================
bool initTensorFlow() {
  
  tf.setNumInputs(kModelInputSize);
  tf.setNumOutputs(kModelOutputSize);

  // 不手动添加操作符，让系统自动检测模型需要的操作符
  // 注释：ESP32 TFLM会根据模型自动加载需要的操作符
  // tf.resolver.AddConv2D();
  // tf.resolver.AddMaxPool2D();
  // tf.resolver.AddReshape();
  // tf.resolver.AddFullyConnected();
  // tf.resolver.AddSoftmax();
  // tf.resolver.AddRelu();
  // tf.resolver.AddQuantize();
  // tf.resolver.AddDequantize();

  // 初始化模型
  if (!tf.begin(Eloquent::TinyML::Models::waveform_model).isOk()) {
    return false;
  }

  return true;
}

// ========================================
// BLE初始化
// ========================================
void initBLE() {
  
  BLEDevice::init("ESP32-智能示波器");

  BLEServer *pServer = BLEDevice::createServer();
  pServer->setCallbacks(new MyServerCallbacks());

  BLEService *pService = pServer->createService(SERVICE_UUID);

  pCharacteristic = pService->createCharacteristic(
                      CHARACTERISTIC_UUID,
                      BLECharacteristic::PROPERTY_READ |
                      BLECharacteristic::PROPERTY_WRITE |
                      BLECharacteristic::PROPERTY_NOTIFY
                    );

  pCharacteristic->setCallbacks(new MyCallbacks());

  // 创建波形数据传输特征值
  pWaveformCharacteristic = pService->createCharacteristic(
                      WAVEFORM_UUID,
                      BLECharacteristic::PROPERTY_READ |
                      BLECharacteristic::PROPERTY_NOTIFY
                    );

  // 启用通知
  BLE2902 *pWaveform2902 = new BLE2902();
  pWaveform2902->setNotifications(true);
  pWaveformCharacteristic->addDescriptor(pWaveform2902);

  pService->start();

  BLEAdvertising *pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(SERVICE_UUID);
  pAdvertising->setScanResponse(true);
  pAdvertising->setMinPreferred(0x06);
  pAdvertising->setMinPreferred(0x12);

  BLEDevice::startAdvertising();
}


// ========================================
// 命令模式：将UART0（调试串口）数据转发到FPGA
// ========================================
void forwardUART0toFPGA() {
  // 不需要互斥锁，因为只读取Serial，不访问Serial1
  if (Serial.available() > 0) {
    uint8_t buffer[64];  // 小缓冲区，用于手动命令
    int bytesRead = 0;

    // 读取可用数据（最多64字节）
    while (Serial.available() > 0 && bytesRead < 64) {
      buffer[bytesRead++] = Serial.read();
      delayMicroseconds(100);  // 等待更多数据
    }

    if (bytesRead > 0) {
      // 转发到UART1（FPGA）
      if (xSemaphoreTake(serialMutex, 100 / portTICK_PERIOD_MS)) {
        Serial1.write(buffer, bytesRead);
        Serial1.flush();
        xSemaphoreGive(serialMutex);

        // 减少调试信息：注释掉详细转发提示
        // Serial.print("[UART0->FPGA] 发送 ");
        // Serial.print(bytesRead);
        // Serial.println(" 字节");
      }
    }
  }
}

// ========================================
// UART2转发到UART1（串口透传功能）
// ========================================
void forwardUART2toUART1() {
  // 检查UART2是否有数据
  if (Serial2.available() > 0) {
    uint8_t buffer[256];  // 缓冲区
    int bytesRead = 0;

    // 读取所有可用数据（最多256字节）
    while (Serial2.available() > 0 && bytesRead < 256) {
      buffer[bytesRead++] = Serial2.read();
      delayMicroseconds(100);  // 等待更多数据
    }

    if (bytesRead > 0) {
      // 转发到UART1
      if (xSemaphoreTake(serialMutex, 100 / portTICK_PERIOD_MS)) {
        Serial1.write(buffer, bytesRead);
        Serial1.flush();
        xSemaphoreGive(serialMutex);

        // 调试输出（可选，可以注释掉以减少干扰）
        // Serial.print("[UART2->UART1] 转发 ");
        // Serial.print(bytesRead);
        // Serial.println(" 字节");
      }
    }
  }
}

// ========================================
// 波形识别模式：接收UART波形数据（带帧头帧尾）
// ========================================
void receiveWaveformData() {
  // 检查接收频率限制
  unsigned long currentTime = millis();
  if (currentTime - lastWaveformTime < WAVEFORM_MIN_INTERVAL) {
    // 频率过高，丢弃数据
    while (Serial1.available() > 0) {
      Serial1.read();
    }
    return;
  }

  // 不使用互斥锁，直接接收数据
  // dataReady标志只在波形任务中被重置，所以不会有竞争条件
  while (Serial1.available() > 0) {
    uint8_t inByte = Serial1.read();

    switch (rxState) {
      case WAIT_HEADER1:
        // 等待帧头第一字节 0xAA
        if (inByte == WAVEFORM_FRAME_HEADER1) {
          rxState = WAIT_HEADER2;
        }
        break;

      case WAIT_HEADER2:
        // 等待帧头第二字节 0x55
        if (inByte == WAVEFORM_FRAME_HEADER2) {
          rxState = RECEIVING_DATA;
          waveformBytesReceived = 0;
        } else {
          // 不是0x55，重新开始
          rxState = WAIT_HEADER1;
        }
        break;

      case RECEIVING_DATA:
        // 接收2048字节数据
        byteBuffer[waveformBytesReceived++] = inByte;

        if (waveformBytesReceived >= kTotalInputBytes) {
          rxState = WAIT_TAIL;
        }
        break;

      case WAIT_TAIL:
        // 验证帧尾 0x0D
        if (inByte == WAVEFORM_FRAME_TAIL) {
          // 完整帧接收成功
          dataReady = true;
          lastWaveformTime = millis();

          // 设置波形数据准备转发标志
          waveformDataReady = true;
        } else {
          // 帧尾错误，丢弃数据
          Serial.print("[错误] 帧尾错误，期望 0x0D，收到 0x");
          Serial.println(inByte, HEX);
        }

        // 重置状态，准备接收下一帧
        rxState = WAIT_HEADER1;
        waveformBytesReceived = 0;
        break;
    }
  }
}

// ========================================
// 发送波形识别结果（使用FPGA协议格式）
// ========================================
void sendWaveformResult(int predictedClass, float confidence) {
  // 安全检查：确保预测结果在有效范围内
  if (predictedClass < 0 || predictedClass >= 7) {
    Serial.print("[错误] sendWaveformResult: 无效预测结果: ");
    Serial.println(predictedClass);
    return;
  }

  // 将类别转换为1-7 (原来是0-6)
  uint8_t waveformClass = predictedClass + 1;  // 1=正弦, 2=方波, 3=三角, 4=锯齿, 5=AM调制, 6=FM调制, 7=脉冲波

  // 将置信度转换为0-10000 (如99.87% = 9987)
  uint16_t confidenceInt = (uint16_t)(confidence * 10000.0);
  uint8_t confH = (confidenceInt >> 8) & 0xFF;
  uint8_t confL = confidenceInt & 0xFF;

  // 构建帧: AA 55 [LEN] [CMD] [CLASS] [CONF_H] [CONF_L] [CHECKSUM] 0D
  uint8_t len = 0x04;  // CMD + CLASS + CONF_H + CONF_L
  uint8_t cmd = WAVEFORM_RESULT_CMD;

  // 计算校验和
  uint8_t checksum = len ^ cmd ^ waveformClass ^ confH ^ confL;

  // 波形类别名称（包含FM调制）
  const char* waveformNames[] = {"正弦波", "方波", "三角波", "锯齿波", "AM调制", "FM调制", "脉冲波"};

  // 安全获取波形名称，防止数组越界
  const char* waveformName;
  if (predictedClass >= 0 && predictedClass < 7) {
    waveformName = waveformNames[predictedClass];
  } else {
    waveformName = "未知波形";
  }

  // UART0输出识别结果
  Serial.print(waveformName);
  Serial.print(" ");
  Serial.print(confidence * 100.0, 1);
  Serial.println("%");

  // 发送到UART1（FPGA）
  if (xSemaphoreTake(serialMutex, 100 / portTICK_PERIOD_MS)) {
    Serial1.write(0xAA);
    Serial1.write(0x55);
    Serial1.write(len);
    Serial1.write(cmd);
    Serial1.write(waveformClass);
    Serial1.write(confH);
    Serial1.write(confL);
    Serial1.write(checksum);
    Serial1.write(0x0D);
    Serial1.flush();
    xSemaphoreGive(serialMutex);
  }

  // 如果BLE连接，发送识别结果
  if (deviceConnected) {
    // 方式1: 发送二进制协议格式（给FPGA协议兼容）
    uint8_t bleData[9] = {0xAA, 0x55, len, cmd, waveformClass, confH, confL, checksum, 0x0D};
    pCharacteristic->setValue(bleData, 9);
    pCharacteristic->notify();

    // 方式2: 发送文本格式识别信息（给上位机显示）
    // 延迟一下确保第一条消息发送完成
    delay(20);

    // 构建文本格式的识别结果
    String resultText = "[识别] ";
    resultText += waveformName;
    resultText += " | 置信度: ";
    resultText += String(confidence * 100.0, 2);
    resultText += "%";

    pCharacteristic->setValue(resultText.c_str());
    pCharacteristic->notify();
  }
}

// ========================================
// 处理波形识别
// ========================================
void processWaveform() {
  // 将字节数据转换为ADC值（小端格式：低字节在前）
  for (int i = 0; i < kModelInputSize; i++) {
    uint8_t lowByte = byteBuffer[i * 2];
    uint8_t highByte = byteBuffer[i * 2 + 1];
    adcBuffer[i] = (highByte << 8) | lowByte;  // 组合为16位值

    // 限制在0-4095范围内（12位ADC）
    if (adcBuffer[i] > 4095) {
      adcBuffer[i] = 4095;
    }

    sampleBuffer[i] = (float)adcBuffer[i];
  }

  // 归一化 - 与训练脚本相同的per-sample normalization
  float sampleMean = 0.0;
  float sampleStd = 0.0;

  // 计算均值
  for (int i = 0; i < kModelInputSize; i++) {
    sampleMean += sampleBuffer[i];
  }
  sampleMean /= kModelInputSize;

  // 计算标准差
  for (int i = 0; i < kModelInputSize; i++) {
    float diff = sampleBuffer[i] - sampleMean;
    sampleStd += diff * diff;
  }
  sampleStd = sqrt(sampleStd / kModelInputSize);
  if (sampleStd < 1e-6) sampleStd = 1.0;

  // 标准化
  for (int i = 0; i < kModelInputSize; i++) {
    sampleBuffer[i] = (sampleBuffer[i] - sampleMean) / sampleStd;
  }

  // 运行推理
  if (!tf.predict(sampleBuffer).isOk()) {
    // 推理失败，静默跳过
    return;
  }

  // 获取结果
  int predictedClass = tf.classification;
  float maxProb = tf.output(predictedClass);

  // 安全检查：确保预测结果在有效范围内
  if (predictedClass < 0 || predictedClass >= kModelOutputSize) {
    Serial.print("[错误] 无效预测结果: ");
    Serial.println(predictedClass);
    return;
  }

  // 二级识别：如果主模型识别为正弦波，使用Sin/FM模型进一步区分
  float finalConfidence = maxProb;
  int finalClass = predictedClass;

  if (predictedClass == 0) {  // 主模型识别为正弦波
    float sinFmConfidence;
    int sinFmResult = classifySinFm(sampleBuffer, &sinFmConfidence);

    Serial.print("[二级识别] Sin/FM模型结果: ");
    Serial.print(sinFmResult == 0 ? "正弦波" : "FM调制波");
    Serial.print(" 置信度: ");
    Serial.print(sinFmConfidence * 100.0, 1);
    Serial.println("%");

    // 如果Sin/FM模型置信度足够高，使用其结果
    if (sinFmConfidence > 0.7) {
      if (sinFmResult == 1) {  // FM调制波
        finalClass = 5;  // FM调制波编号为5（对应最终编号6）
        finalConfidence = sinFmConfidence;
        Serial.println("[二级识别] 最终识别为FM调制波");
      } else {
        // 保持为正弦波（编号0，对应最终编号1）
        finalClass = 0;
        finalConfidence = sinFmConfidence;
        Serial.println("[二级识别] 最终识别为正弦波");
      }
    } else {
      Serial.println("[二级识别] Sin/FM模型置信度不足，保持主模型结果");
    }
  }

  // 发送最终识别结果（使用FPGA协议格式）
  sendWaveformResult(finalClass, finalConfidence);
}

// ========================================
// 清空UART缓冲区
// ========================================
void flushUARTBuffer() {
  // 使用超时避免死锁
  if (xSemaphoreTake(serialMutex, 500 / portTICK_PERIOD_MS)) {
    int flushedCount = 0;
    unsigned long startTime = millis();
    const unsigned long MAX_FLUSH_TIME = 500; // 最多清空500ms

    // 限制清空时间，避免无限循环
    while (Serial1.available() > 0 && (millis() - startTime) < MAX_FLUSH_TIME) {
      Serial1.read();
      flushedCount++;

      // 每清空1000字节休息一下
      if (flushedCount % 1000 == 0) {
        vTaskDelay(1 / portTICK_PERIOD_MS);
      }
    }

    Serial1.flush();
    xSemaphoreGive(serialMutex);
  }
}

// ========================================
// 重置波形接收器
// ========================================
void resetWaveformReceiver() {
  bytesReceived = 0;
  waveformBytesReceived = 0;
  dataReady = false;
  rxState = WAIT_HEADER1;  // 重置状态机
  memset(byteBuffer, 0, kTotalInputBytes);
}

// ========================================
// 波形数据BLE转发功能实现
// ========================================

// 转发波形数据到BLE（分片传输）
void forwardWaveformDataToBLE() {
  Serial.println("[调试] 开始分片转发波形数据到BLE");
  Serial.print("[调试] deviceConnected: ");
  Serial.println(deviceConnected);
  Serial.print("[调试] pWaveformCharacteristic: ");
  Serial.println(pWaveformCharacteristic ? "有效" : "无效");

  if (!deviceConnected || !pWaveformCharacteristic) {
    Serial.println("[调试] BLE未连接或特征值无效，跳过发送");
    return;
  }

  Serial.print("[调试] 总包数: ");
  Serial.println(WAVEFORM_BLE_TOTAL_PACKETS);

  // 分片发送2048字节数据
  for (uint16_t packetNum = 0; packetNum < WAVEFORM_BLE_TOTAL_PACKETS; packetNum++) {
    // 构建数据包：[0xBB] [包号] [16字节数据]
    uint8_t bleData[18];  // 1字节帧头 + 1字节包号 + 16字节数据
    bleData[0] = WAVEFORM_BLE_HEADER;
    bleData[1] = (uint8_t)packetNum;  // 包号（0-127）

    // 复制16字节数据
    uint16_t dataOffset = packetNum * WAVEFORM_BLE_DATA_SIZE;
    memcpy(&bleData[2], &byteBuffer[dataOffset], WAVEFORM_BLE_DATA_SIZE);

    // 发送数据包
    pWaveformCharacteristic->setValue(bleData, sizeof(bleData));
    pWaveformCharacteristic->notify();

    Serial.print("[调试] 发送波形数据包 #");
    Serial.print(packetNum);
    Serial.println("完成");

    // 包间延迟，避免BLE拥塞
    vTaskDelay(10 / portTICK_PERIOD_MS);  // 10ms延迟
  }

  Serial.println("[调试] 波形数据分片转发完成");
}

// ========================================
// Sin/FM模型初始化
// ========================================
bool initSinFmTensorFlow() {

  sinFmTf.setNumInputs(kModelInputSize);
  sinFmTf.setNumOutputs(2); // Sin/FM二分类输出

  // 不手动添加操作符，让系统自动检测模型需要的操作符
  // 注释：ESP32 TFLM会根据模型自动加载需要的操作符
  // sinFmTf.resolver.AddConv2D();
  // sinFmTf.resolver.AddMaxPool2D();
  // sinFmTf.resolver.AddReshape();
  // sinFmTf.resolver.AddFullyConnected();
  // sinFmTf.resolver.AddSoftmax();
  // sinFmTf.resolver.AddRelu();
  // sinFmTf.resolver.AddQuantize();
  // sinFmTf.resolver.AddDequantize();

  // 初始化模型 - 直接使用Sin/FM模型数据
  if (!sinFmTf.begin(sin_fm_classifier_new_data).isOk()) {
    return false;
  }

  return true;
}

// ========================================
// Sin/FM二级识别函数
// ========================================
int classifySinFm(float* sampleBuffer, float* outConfidence) {
  // 运行Sin/FM识别推理
  if (!sinFmTf.predict(sampleBuffer).isOk()) {
    // 推理失败，返回默认正弦波
    *outConfidence = 0.5;
    return 0; // 正弦波
  }

  // 获取结果
  int predictedClass = sinFmTf.classification;
  float maxProb = sinFmTf.output(predictedClass);

  // 安全检查
  if (predictedClass < 0 || predictedClass > 1) {
    predictedClass = 0; // 默认为正弦波
    maxProb = 0.5;
  }

  *outConfidence = maxProb;
  return predictedClass; // 0=正弦波, 1=FM调制波
}

