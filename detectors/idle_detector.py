"""
挂机检测器 - 三层漏斗检测架构

第一层：静音检测（RMS 能量）
第二层：VAD 人声检测（Silero VAD）
第三层：YAMNet 音频分类（区分说话 vs 唱歌/音乐）
"""
import logging
from datetime import datetime
from typing import Optional

import numpy as np

from ..config import get_live_idle_detector_config
from ..models import (
    DetectionResult,
    MonitorState,
    MonitorStatus
)
from ..core import AudioProcessor
from .vad_detector import VADModelPool
from .yamnet_classifier import YAMNetModelPool

logger = logging.getLogger(__name__)


class IdleDetector:
    """
    挂机检测器
    
    实现三层漏斗检测架构：
    1. 静音检测：快速过滤完全静音的音频
    2. VAD 检测：检测是否有人声活动
    3. YAMNet 分类：区分说话和唱歌/音乐
    
    使用方式：
        detector = IdleDetector(vad_pool, yamnet_pool)
        result = detector.detect(session_id, audio_data, audio_start_time)
    """

    def __init__(
            self,
            vad_pool: VADModelPool,
            yamnet_pool: YAMNetModelPool,
    ):
        """
        初始化挂机检测器
        
        Args:
            vad_pool: VAD 模型池
            yamnet_pool: YAMNet 模型池
        """
        self.vad_pool = vad_pool
        self.yamnet_pool = yamnet_pool

        self.config = get_live_idle_detector_config()

        # 音频处理器
        self.audio_processor = AudioProcessor()

        # 统计信息
        self._total_detections = 0
        self._silent_count = 0
        self._no_voice_count = 0
        self._singing_music_count = 0
        self._speech_count = 0

    def detect(
            self,
            session_id: str,
            audio: np.ndarray,
            audio_end_time: Optional[datetime] = None
    ) -> DetectionResult:
        """
        执行三层漏斗检测
        
        Args:
            session_id: 房间 ID
            audio: 音频数据 (numpy array, float32, 范围 [-1, 1])
            audio_end_time: 音频最终时间
            
        Returns:
            DetectionResult
        """
        self._total_detections += 1
        audio_end_time = audio_end_time or datetime.now()

        result = DetectionResult(
            session_id=session_id,
            timestamp=audio_end_time
        )

        # 预处理音频
        audio = self.audio_processor.preprocess_audio(audio)

        # ========== 第一层：静音检测 ==========
        is_silent, rms, rms_db = self.audio_processor.detect_silence(audio)
        result.is_silent = is_silent
        result.rms_energy = rms

        if is_silent:
            self._silent_count += 1
            logger.info(f"[{session_id}] 静音检测: 无声音 (RMS={rms_db:.2f}dB)")
            return result

        logger.info(f"[{session_id}] 静音检测: 有声音 (RMS={rms_db:.2f}dB)")

        # ========== 第二层：VAD 检测 ==========
        vad_result = self.vad_pool.detect(
            audio,
            threshold=self.config.VAD_THRESHOLD
        )
        result.vad_result = vad_result

        if not vad_result.has_voice:
            self._no_voice_count += 1
            logger.info(f"[{session_id}] VAD 检测: 无人声")
            return result

        logger.info(
            f"[{session_id}] VAD 检测: 有人声, "
            f"segments={len(vad_result.speech_timestamps)}, "
            f"last_end={vad_result.last_speech_end_time}"
        )

        # ========== 第三层：YAMNet 分类 ==========
        yamnet_result = self.yamnet_pool.classify(audio)
        result.yamnet_result = yamnet_result

        logger.info(
            f"[{session_id}] YAMNet 分类: {yamnet_result.classification.value} "
            f"(speech={yamnet_result.speech_score:.3f}, "
            f"singing={yamnet_result.singing_score:.3f}, "
            f"top_class_id={yamnet_result.top_class_id})"
        )

        if not yamnet_result.is_speech:
            self._singing_music_count += 1
            return result

        # ========== 最终判定：主播在说话 ==========
        self._speech_count += 1
        result.is_speaking = True

        # 计算最后说话时间
        result.last_speech_time = audio_end_time

        logger.info(
            f"[{session_id}] 最后说话时间: {result.last_speech_time} "
        )

        return result

    def check_idle_status(
            self,
            state: MonitorState,
            detection_result: DetectionResult,
    ) -> tuple[bool, Optional[datetime]]:
        """
        检查挂机状态
        
        Args:
            state: 监控状态
            detection_result: 检测结果
            
        Returns:
            (is_idle, new_last_speech_time)
            - is_idle: 是否挂机
            - new_last_speech_time: 新的最后说话时间（如果有）
        """
        now = datetime.now()
        new_last_speech_time = None

        # 如果检测到说话，直接使用检测结果中的最后说话时间（已经是 datetime）
        if detection_result.is_speaking and detection_result.last_speech_time is not None:
            new_last_speech_time = detection_result.last_speech_time

        # 计算挂机判定的基准时间
        last_speech = new_last_speech_time or state.last_speech_time or state.start_time

        # 判断是否挂机
        idle_duration = (now - last_speech).total_seconds()
        is_idle = idle_duration >= state.idle_threshold

        return is_idle, new_last_speech_time

    def update_state(
            self,
            state: MonitorState,
            detection_result: DetectionResult,
    ) -> bool:
        """
        更新监控状态
        
        Args:
            state: 监控状态
            detection_result: 检测结果

        Returns:
            became_idle: 是否刚变成挂机状态（检测到挂机后会断开连接）
        """
        was_idle = state.is_idle
        is_idle, new_last_speech_time = self.check_idle_status(
            state, detection_result
        )

        # 更新最后说话时间
        if new_last_speech_time:
            state.last_speech_time = new_last_speech_time

        # 更新检查时间
        state.last_check_time = datetime.now()

        # 更新挂机状态
        state.is_idle = is_idle

        if is_idle:
            state.status = MonitorStatus.IDLE
            if state.idle_start_time is None:
                state.idle_start_time = state.last_speech_time or state.start_time

        # 判断是否刚变成挂机状态
        became_idle = is_idle and not was_idle

        return became_idle

    def get_stats(self) -> dict:
        """获取统计信息"""
        total = self._total_detections or 1  # 避免除零

        return {
            "total_detections": self._total_detections,
            "silent_count": self._silent_count,
            "silent_ratio": self._silent_count / total,
            "no_voice_count": self._no_voice_count,
            "no_voice_ratio": self._no_voice_count / total,
            "singing_music_count": self._singing_music_count,
            "singing_music_ratio": self._singing_music_count / total,
            "speech_count": self._speech_count,
            "speech_ratio": self._speech_count / total,
        }

