"""
直播挂机检测系统数据模型
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class StreamStatus(Enum):
    """直播流状态"""
    PENDING = "pending"  # 等待连接
    CONNECTED = "connected"  # 正常连接中
    RECONNECTING = "reconnecting"  # 重连中
    ENDED = "ended"  # 直播已结束
    ERROR = "error"  # 异常状态


class MonitorStatus(Enum):
    """监控状态"""
    MONITORING = "monitoring"  # 监控中
    IDLE = "idle"  # 挂机状态
    STOPPED = "stopped"  # 已停止


class EventType(Enum):
    """事件类型"""
    ANCHOR_IDLE = "anchor_idle"  # 主播挂机（首次触发，5分钟无人声）
    ANCHOR_NO_IDLE = "anchor_no_idle"  # 主播非挂机
    ANCHOR_ACTIVE = "anchor_active"  # 主播恢复（从挂机状态恢复说话）
    STREAM_DISCONNECTED = "stream_disconnected"  # 直播流断开
    STREAM_ENDED = "stream_ended"  # 直播结束（流正常关闭）


class AudioClassification(Enum):
    """音频分类结果"""
    SPEECH = "speech"  # 说话
    SINGING = "singing"  # 唱歌
    SPEECH_SINGING= "speech+singing" # 说话+唱歌
    OTHER = "other"  # 其他


@dataclass
class MonitorRequest:
    """启动监控请求"""
    session_id: str  # 直播间 ID（唯一标识）
    stream_url: str  # 直播流地址（RTMP/HLS/FLV）
    anchor_id: Optional[str] = None  # 主播 ID
    anchor_name: Optional[str] = None  # 主播名称


@dataclass
class MonitorState:
    """监控状态"""
    session_id: str
    stream_url: str
    anchor_id: Optional[str] = None
    anchor_name: Optional[str] = None
    idle_threshold: int = 300
    
    # 状态信息
    status: MonitorStatus = MonitorStatus.MONITORING
    stream_status: StreamStatus = StreamStatus.PENDING
    is_idle: bool = False
    
    # 时间信息
    start_time: datetime = field(default_factory=datetime.now)
    last_speech_time: Optional[datetime] = None
    last_check_time: Optional[datetime] = None
    idle_start_time: Optional[datetime] = None
    last_no_idle_callback_time: Optional[datetime] = None  # 上次发送不挂机回调的时间
    
    @property
    def idle_duration_seconds(self) -> float:
        """获取当前挂机时长(秒)"""
        if self.last_speech_time is None:
            return (datetime.now() - self.start_time).total_seconds()
        return (datetime.now() - self.last_speech_time).total_seconds()


@dataclass
class VADResult:
    """VAD 检测结果"""
    has_voice: bool  # 是否有人声
    speech_timestamps: list = field(default_factory=list)  # 人声时间段列表
    last_speech_end_time: Optional[float] = None  # 最后人声结束时间(相对于音频片段的秒数)
    confidence: float = 0.0  # 置信度


@dataclass
class YAMNetResult:
    """YAMNet 分类结果"""
    classification: AudioClassification  # 分类结果
    is_speech: bool  # 是否为说话
    speech_score: float = 0.0  # 说话分数
    singing_score: float = 0.0  # 唱歌分数
    music_score: float = 0.0  # 音乐分数
    top_class_id: int = -1  # 最高分类别 ID


@dataclass
class DetectionResult:
    """检测结果（三层漏斗）"""
    session_id: str
    timestamp: datetime
    
    # 第一层：静音检测
    is_silent: bool = True
    rms_energy: float = 0.0
    
    # 第二层：VAD 检测
    vad_result: Optional[VADResult] = None
    
    # 第三层：YAMNet 分类
    yamnet_result: Optional[YAMNetResult] = None
    
    # 最终结果
    is_speaking: bool = False  # 是否在说话
    last_speech_time: Optional[float] = None  # 最后说话时间(音频片段内的秒数)


@dataclass
class CallbackEvent:
    """回调事件"""
    event_type: EventType
    session_id: str
    anchor_id: Optional[str] = None
    anchor_name: Optional[str] = None
    stream_url: Optional[str] = None
    
    # 挂机相关
    idle_start_time: Optional[int] = None
    idle_duration_seconds: Optional[int] = None

    # 流结束相关
    reason: Optional[str] = None  # normal / reconnect_failed / error
    start_time: Optional[int] = None
    total_duration_seconds: Optional[int] = None
    

@dataclass
class ApiResponse:
    """API 响应"""
    code: int
    message: str
    data: Optional[dict] = None
