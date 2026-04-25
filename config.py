"""
直播挂机检测系统配置文件

从 Nacos 获取 live_idle_detector 配置并转换为配置类
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, Any

from app.infra.nacos_config import get_config

logger = logging.getLogger(__name__)


def _get_default_yamnet_path() -> str:
    """
    自动检测 YAMNet 模型路径
    
    优先级：
    1. Docker 容器路径 /app/models/yamnet/model（如果存在）
    2. 本地开发路径 ./models/yamnet/model（如果存在）
    3. 空字符串（从网络下载）
    """
    # Docker 容器路径
    docker_path = "/app/models/yamnet/model"
    if os.path.exists(docker_path):
        return docker_path
    
    # 本地开发路径（相对于项目根目录）
    local_path = "./models/yamnet/model"
    if os.path.exists(local_path):
        return local_path
    
    # 都不存在，返回空（将从网络下载）
    return ""


@dataclass
class BufferConfig:
    """
    缓冲区参数配置

    内存计算：
    - 每秒 = 16000 samples × 4 bytes = 64KB
    - capacity_seconds × 64KB × 并发流数 = 总内存
    - 例如：60秒 × 64KB × 100流 ≈ 380MB
    """
    capacity_seconds: int = 60  # 缓冲区容量 60 秒（检测窗口的2倍即可）
    chunk_seconds: int = 1  # 每个片段 1 秒


@dataclass
class DetectionConfig:
    """
    检测参数配置

    分批检测说明：
    - num_batches: 将所有直播流分成多个批次检测，避免负载峰值
    - 实际每批间隔 = interval_seconds / num_batches
    - 例如：interval=30s, batches=2 → 每15秒检测一半直播流
    """
    window_seconds: int = 30  # 检测窗口 30 秒
    interval_seconds: int = 30  # 检测间隔 30 秒
    idle_threshold_seconds: int = 600  # 挂机阈值10 分钟
    num_batches: int = 2  # 分批数量（将直播流分散到多个时间点检测）


@dataclass
class ThresholdConfig:
    """阈值参数配置"""
    silence_threshold_db: float = -40.0  # 静音阈值 -40 dB
    vad_threshold: float = 0.5  # VAD 人声检测置信度阈值
    speech_threshold: float = 0.15  # YAMNet Speech 判定阈值
    sing_threshold: float = 0.3  # YAMNet Speech 判定阈值
    speech_sing_threshold: float = 0.2  # YAMNet Speech+sing 判定阈值



@dataclass
class ModelPoolConfig:
    """
    模型池配置

    并发计算说明：
    - 单次检测耗时约 300ms（VAD 100ms + YAMNet 200ms）
    - 模型池大小决定真正的并发度（而非线程数）
    - 要在 30 秒内处理 N 个直播间，需要模型池大小 >= N * 0.3 / 30 = N / 100
    - 例如：300 个直播间需要 pool_size >= 3，建议 4-6 留余量

    内存占用（参考）：
    - Silero VAD: 约 50MB/实例
    - YAMNet: 约 150MB/实例
    """
    vad_pool_size: int = 3  # VAD 模型池大小（支持约300个直播间）
    yamnet_pool_size: int = 3  # YAMNet 模型池大小（支持约300个直播间）
    model_acquire_timeout: float = 30.0  # 获取模型超时时间(秒)
    # 本地模型路径（如果设置，优先从本地加载，避免网络下载）
    yamnet_model_path: str = "/app/models/yamnet/model"  # 例如：/app/models/yamnet/model


@dataclass
class CallbackConfig:
    """回调配置"""
    callback_url: str = ""  # 回调地址（从配置获取）
    max_retries: int = 3  # 最大重试次数
    retry_interval: int = 5  # 重试间隔（秒）
    request_timeout: int = 5  # 请求超时 5 秒



@dataclass
class LiveAudioAuditConfig:
    max_streams: int = 400  # 最大监控流数量
    detection_threads: int = 3  # 检测线程数（应与模型池大小匹配）
    buffer: BufferConfig = field(default_factory=BufferConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    model_pool: ModelPoolConfig = field(default_factory=ModelPoolConfig)
    callback: CallbackConfig = field(default_factory=CallbackConfig)


    # ==================== Buffer Properties ====================
    @property
    def BUFFER_CAPACITY_SECONDS(self) -> int:
        return self.buffer.capacity_seconds

    @property
    def CHUNK_SECONDS(self) -> int:
        return self.buffer.chunk_seconds

    # ==================== Detection Properties ====================
    @property
    def DETECTION_WINDOW_SECONDS(self) -> int:
        return self.detection.window_seconds

    @property
    def DETECTION_INTERVAL_SECONDS(self) -> int:
        return self.detection.interval_seconds

    @property
    def IDLE_THRESHOLD_SECONDS(self) -> int:
        return self.detection.idle_threshold_seconds

    @property
    def NUM_BATCHES(self) -> int:
        return self.detection.num_batches

    # ==================== Threshold Properties ====================
    @property
    def SILENCE_THRESHOLD_DB(self) -> float:
        return self.threshold.silence_threshold_db

    @property
    def VAD_THRESHOLD(self) -> float:
        return self.threshold.vad_threshold

    @property
    def SPEECH_THRESHOLD(self) -> float:
        return self.threshold.speech_threshold
    @property
    def SING_THRESHOLD(self) -> float:
        return self.threshold.sing_threshold

    @property
    def SPEECH_SING_THRESHOLD(self) -> float:
        return self.threshold.speech_sing_threshold

    # ==================== Model Pool Properties ====================
    @property
    def VAD_POOL_SIZE(self) -> int:
        return self.model_pool.vad_pool_size

    @property
    def YAMNET_POOL_SIZE(self) -> int:
        return self.model_pool.yamnet_pool_size

    @property
    def MODEL_ACQUIRE_TIMEOUT(self) -> float:
        return self.model_pool.model_acquire_timeout

    @property
    def YAMNET_MODEL_PATH(self) -> str:
        return self.model_pool.yamnet_model_path

    # ==================== Callback Properties ====================
    @property
    def CALLBACK_URL(self) -> str:
        return self.callback.callback_url

    @property
    def CALLBACK_MAX_RETRIES(self) -> int:
        return self.callback.max_retries

    @property
    def CALLBACK_RETRY_INTERVAL(self) -> int:
        return self.callback.retry_interval

    @property
    def CALLBACK_REQUEST_TIMEOUT(self) -> int:
        return self.callback.request_timeout

    # ==================== Service Properties ====================
    @property
    def MAX_STREAMS(self) -> int:
        return self.max_streams

    @property
    def DETECTION_THREADS(self) -> int:
        return self.detection_threads


    @classmethod
    def from_nacos(cls) -> "LiveAudioAuditConfig":
        """从 Nacos 加载配置"""
        nacos_cfg = get_config("live_idle_detector", {})

        if not nacos_cfg or not isinstance(nacos_cfg, dict):
            logger.warning("未从 Nacos 获取到 live_idle_detector 配置，使用默认值")
            return cls()

        logger.info(f"从 Nacos 加载配置: {list(nacos_cfg.keys())}")

        def get_sub(key: str) -> Dict[str, Any]:
            return nacos_cfg.get(key, {})

        # 解析各子配置
        buffer_cfg = get_sub("buffer")
        detection_cfg = get_sub("detection")
        threshold_cfg = get_sub("threshold")
        model_pool_cfg = get_sub("model_pool")
        callback_cfg = get_sub("callback")

        return cls(
            max_streams=int(nacos_cfg.get("max_streams", LiveAudioAuditConfig.max_streams)),
            detection_threads=int(nacos_cfg.get("detection_threads", LiveAudioAuditConfig.detection_threads)),
            buffer=BufferConfig(
                capacity_seconds=int(buffer_cfg.get("capacity_seconds", BufferConfig.capacity_seconds)),
                chunk_seconds=int(buffer_cfg.get("chunk_seconds", BufferConfig.chunk_seconds)),
            ),
            detection=DetectionConfig(
                window_seconds=int(detection_cfg.get("window_seconds", DetectionConfig.window_seconds)),
                interval_seconds=int(detection_cfg.get("interval_seconds", DetectionConfig.interval_seconds)),
                idle_threshold_seconds=int(
                    detection_cfg.get("idle_threshold_seconds", DetectionConfig.idle_threshold_seconds)),
                num_batches=int(detection_cfg.get("num_batches", DetectionConfig.num_batches)),
            ),
            threshold=ThresholdConfig(
                silence_threshold_db=float(
                    threshold_cfg.get("silence_threshold_db", ThresholdConfig.silence_threshold_db)),
                vad_threshold=float(threshold_cfg.get("vad_threshold", ThresholdConfig.vad_threshold)),
                speech_threshold=float(threshold_cfg.get("speech_threshold", ThresholdConfig.speech_threshold)),
                sing_threshold=float(threshold_cfg.get("sing_threshold", ThresholdConfig.sing_threshold)),
                speech_sing_threshold=float(
                    threshold_cfg.get("speech_sing_threshold", ThresholdConfig.speech_sing_threshold)),
            ),
            model_pool=ModelPoolConfig(
                vad_pool_size=int(model_pool_cfg.get("vad_pool_size", ModelPoolConfig.vad_pool_size)),
                yamnet_pool_size=int(model_pool_cfg.get("yamnet_pool_size", ModelPoolConfig.yamnet_pool_size)),
                model_acquire_timeout=float(
                    model_pool_cfg.get("model_acquire_timeout", ModelPoolConfig.model_acquire_timeout)),
                # 优先级: Nacos 配置 > 环境变量 > 自动检测
                yamnet_model_path=str(model_pool_cfg.get(
                    "yamnet_model_path", 
                    os.environ.get("YAMNET_MODEL_PATH", _get_default_yamnet_path())
                )),
            ),
            callback=CallbackConfig(
                callback_url=str(callback_cfg.get("callback_url", CallbackConfig.callback_url)),
                max_retries=int(callback_cfg.get("max_retries", CallbackConfig.max_retries)),
                retry_interval=int(callback_cfg.get("retry_interval", CallbackConfig.retry_interval)),
                request_timeout=int(callback_cfg.get("request_timeout", CallbackConfig.request_timeout)),
            ),
        )


# 配置单例
_config_instance = None


def get_live_idle_detector_config() -> LiveAudioAuditConfig:
    """获取配置单例"""
    global _config_instance
    if _config_instance is None:
        _config_instance = LiveAudioAuditConfig.from_nacos()
    return _config_instance


