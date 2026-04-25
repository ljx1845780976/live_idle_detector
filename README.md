
---

# Live Idle Detector (直播挂机检测服务)

`live_idle_detector` 是一个高性能、工业级的直播间挂机检测系统 。它通过实时拉取直播流音频，利用 **Silero VAD** 和 **Google YAMNet** 双模型 AI 算法，精准判定主播是否存在静音、播放录音或仅放音乐等挂机行为。

## 🌟 核心特性

* **极轻量化音频处理**：使用 FFmpeg 专门拉取音频流，丢弃视频帧，相比全流拉取节省约 80% 的带宽资源 。
* **双模型智能判定**：
    * **VAD (Voice Activity Detection)**：基于 Silero VAD 识别音频中是否存在人声活动 。
    * **YAMNet 音频分类**：精准区分“说话”、“唱歌”、“音乐”与“背景噪音”，有效识别纯背景乐挂机场景 。
* **工业级高并发架构**：
    * **模型对象池 (Model Pool)**：首创线程安全的模型实例池，彻底解决多线程并发推理时的内存冲突与崩溃问题 。
    * **分批次检测调度**：通过任务分批执行算法，打散 CPU 算力峰值，维持系统负载平稳 。
* **云原生与分布式支持**：
    * **状态持久化**：结合 Redis 实现监控状态的实时存储，支持服务重启后的任务自动恢复 。
    * **K8s 协同**：支持跨 Pod 停止信号广播，适配 K8s 滚动更新时的任务平滑迁移 。

## 🛠 技术栈

* **核心语言**：Python 3.12+
* **流媒体处理**：FFmpeg (通过 subprocess 异步管道流处理) 
* **AI 引擎**：PyTorch (VAD) , TensorFlow & TF Hub (YAMNet) 
* **中间件**：Redis (分布式状态管理与心跳检测) 
* **核心组件**：Numpy (音频向量处理), ThreadPoolExecutor (异步任务调度) 

## 📂 项目结构

```text
live_idle_detector/
├── core/
│   ├── stream_reader.py    # 基于 FFmpeg 的音频流拉取与重采样 
│   ├── ring_buffer.py      # 高性能音频环形缓冲区 
│   └── audio_processor.py  # 音频预处理逻辑
├── detectors/
│   ├── vad_detector.py     # VAD 人声活动检测模型池实现 
│   ├── yamnet_classifier.py # YAMNet 音频分类模型池实现 
│   └── idle_detector.py    # 综合挂机逻辑判定器 
├── managers/
│   ├── state_manager.py    # 内存状态机管理 
│   ├── persistence_manager.py # Redis 状态持久化与分布式信号处理 
│   └── callback_manager.py # 挂机事件回调通知 
├── main.py                 # 服务入口：LiveAudioAuditService 核心编排 
└── config.py               # 阈值、池大小及并发参数配置 
```

## 🚀 关键工程实践

### 1. 解决深度学习模型并发冲突
项目通过 `VADModelPool`  和 `YAMNetModelPool`  管理模型实例。在 `initialize` 时预加载指定数量的模型 ，通过 `acquire/release` 模式确保每个推理任务独占模型实例，避开了 TensorFlow/PyTorch 在多线程环境下的全局锁或内存崩溃问题。

### 2. 跨 Pod 状态同步
在分布式环境下，系统通过 Redis 发布/订阅机制处理停止信号 。当一个 Pod 接收到停止请求但 session 不在其本地时，会通过 `publish_stop_signal` 发送广播，由持有该任务的 Pod 消费并执行清理 。

### 3. 指数退避的断线重连
`StreamReader` 内置了重连逻辑，在流意外结束时会采用指数退避算法（Exponential Backoff）尝试重新连接 CDN，确保监控的鲁棒性 。

## 📝 配置说明

核心参数在 `config.py` 中定义：
* `DETECTION_INTERVAL_SECONDS`: 检测周期，默认为 30s。
* `IDLE_THRESHOLD_SECONDS`: 挂机判定的总计时阈值（如 10 分钟）。
* `VAD_POOL_SIZE` / `YAMNET_POOL_SIZE`: 根据服务器 CPU 核数配置模型实例数量。

---
