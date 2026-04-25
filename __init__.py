"""
直播挂机检测系统 (Live Audio Audit)

功能：
- 检测主播是否挂机（开着直播但无人说话）
- 判定规则：5分钟内无主播说话视为挂机
- 支持 300+ 路直播流实时接入
- 挂机告警回调给业务系统

核心架构（三层漏斗检测）：
1. 静音检测（RMS 能量）- 快速过滤
2. VAD 检测（Silero VAD）- 人声活动检测
3. YAMNet 分类 - 区分说话 vs 唱歌/音乐

目录结构：
    live_idle_detector/
    ├── config/          # 配置
    ├── models/          # 数据模型和异常
    ├── core/            # 核心组件（缓冲区、音频处理、流读取）
    ├── detectors/       # 检测器（VAD、YAMNet、挂机检测）
    ├── managers/        # 管理器（状态、回调）
    ├── service/         # 服务层
    └── api/             # API 接口

使用方式：
    from app.services.live_idle_detector import (
        LiveAudioAuditService,
        MonitorRequest,
        start_service,
        stop_service
    )
    
    # 启动服务
    service = start_service()
    
    # 启动监控
    request = MonitorRequest(
        session_id="room_123",
        stream_url="rtmp://live.example.com/stream/abc123",
        callback_url="https://business.example.com/api/idle-alert"
    )
    response = service.start_monitor(request)
    
    # 停止监控
    service.stop_monitor("room_123")
    
    # 停止服务
    stop_service()

FastAPI 集成：
    from fastapi import FastAPI
    from app.services.live_idle_detector import router, startup_service, shutdown_service
    
    app = FastAPI()
    app.include_router(router)
    
    @app.on_event("startup")
    async def startup():
        startup_service()
    
    @app.on_event("shutdown")
    async def shutdown():
        shutdown_service()
"""

# 配置
from .config import (
    LiveAudioAuditConfig,
    BufferConfig,
    DetectionConfig,
    ThresholdConfig,
    ModelPoolConfig,
    CallbackConfig,
    get_live_idle_detector_config,
)

# 数据模型
from .models import (
    StreamStatus,
    MonitorStatus,
    EventType,
    AudioClassification,
    MonitorRequest,
    MonitorState,
    VADResult,
    YAMNetResult,
    DetectionResult,
    CallbackEvent,
    ApiResponse,
)

# 异常
from .models import (
    LiveAudioAuditException,
    StreamException,
    StreamConnectionError,
    StreamReadError,
    StreamEndedError,
    StreamTimeoutError,
    ModelException,
    ModelLoadError,
    ModelInferenceError,
    ModelPoolExhaustedError,
    MonitorException,
    RoomAlreadyMonitoredException,
    RoomNotMonitoredException,
    ServiceCapacityExceededError,
    InvalidParameterError,
    CallbackException,
    CallbackFailedError,
)

# 核心组件
from .core import RingBuffer, AudioProcessor, StreamReader

# 检测器
from .detectors import (
    VADModelPool,
    VADDetector,
    get_vad_pool,
    shutdown_vad_pool,
    YAMNetModelPool,
    get_yamnet_pool,
    shutdown_yamnet_pool,
    IdleDetector,
)

# 管理器
from .managers import StateManager, CallbackManager

# 服务
from .main import (
    LiveAudioAuditService,
    MonitorTask,
    get_service,
    start_service,
    stop_service,
)

# API 路由

__all__ = [
    # 配置
    "LiveAudioAuditConfig",
    "BufferConfig",
    "DetectionConfig",
    "ThresholdConfig",
    "ModelPoolConfig",
    "CallbackConfig",
    "get_live_idle_detector_config",
    
    # 数据模型
    "StreamStatus",
    "MonitorStatus",
    "EventType",
    "AudioClassification",
    "MonitorRequest",
    "MonitorState",
    "VADResult",
    "YAMNetResult",
    "DetectionResult",
    "CallbackEvent",
    "ApiResponse",
    
    # 异常
    "LiveAudioAuditException",
    "StreamException",
    "StreamConnectionError",
    "StreamReadError",
    "StreamEndedError",
    "StreamTimeoutError",
    "ModelException",
    "ModelLoadError",
    "ModelInferenceError",
    "ModelPoolExhaustedError",
    "MonitorException",
    "RoomAlreadyMonitoredException",
    "RoomNotMonitoredException",
    "ServiceCapacityExceededError",
    "InvalidParameterError",
    "CallbackException",
    "CallbackFailedError",
    
    # 核心组件
    "RingBuffer",
    "AudioProcessor",
    "StreamReader",
    
    # 检测器
    "VADModelPool",
    "VADDetector",
    "get_vad_pool",
    "shutdown_vad_pool",
    "YAMNetModelPool",
    "get_yamnet_pool",
    "shutdown_yamnet_pool",
    "IdleDetector",

    # 管理器
    "StateManager",
    "CallbackManager",
    
    # 服务
    "LiveAudioAuditService",
    "MonitorTask",
    "get_service",
    "start_service",
    "stop_service",
    
    # API 路由
]
